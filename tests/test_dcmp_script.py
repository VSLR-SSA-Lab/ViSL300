"""Round-trip test of scripts/dcmp.py (encode, decode, header sha1). Needs no dataset."""
import hashlib
import importlib.util
import json
import pathlib

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "dcmp_script", pathlib.Path(__file__).resolve().parent.parent / "scripts" / "dcmp.py")
dcmp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dcmp)


def _random_clip(seed=0, shape=(5, 24, 32)):
    return np.random.default_rng(seed).integers(0, 65536, size=shape, dtype=np.uint16)


def test_roundtrip_and_header_sha1(tmp_path):
    arr = _random_clip()
    p = tmp_path / "a.dcmp"
    sha1 = dcmp.encode(arr, p)
    out, meta = dcmp.decode(p)
    assert out.dtype == np.uint16 and np.array_equal(out, arr)
    assert meta["sha1"] == sha1 == hashlib.sha1(arr.astype("<u2").tobytes()).hexdigest()
    assert meta["shape"] == list(arr.shape) and meta["codec"] == "planar-zlib"
    assert p.read_bytes()[:5] == b"DCMP\x02"


def test_header_only_read(tmp_path):
    arr = _random_clip(1)
    p = tmp_path / "b.dcmp"
    dcmp.encode(arr, p)
    meta = dcmp.read_header(p)
    assert meta["_fmt"] == "v1/DCMP2" and meta["shape"] == list(arr.shape)


def test_corrupt_sha1_is_rejected(tmp_path):
    arr = _random_clip(2)
    p = tmp_path / "c.dcmp"
    dcmp.encode(arr, p)
    raw = p.read_bytes()
    n = int.from_bytes(raw[5:9], "little")
    meta = json.loads(raw[9:9 + n])
    meta["sha1"] = "0" * 40
    new = json.dumps(meta).encode()
    p.write_bytes(raw[:5] + len(new).to_bytes(4, "little") + new + raw[9 + n:])
    with pytest.raises(ValueError, match="sha1 mismatch"):
        dcmp.decode(p)
    assert np.array_equal(dcmp.decode(p, verify=False)[0], arr)


def test_non_dcmp2_rejected(tmp_path):
    p = tmp_path / "bad.dcmp"
    p.write_bytes(b"NOPE" + b"\x00" * 16)
    with pytest.raises(ValueError, match="not a DCMP2 file"):
        dcmp.read_header(p)
