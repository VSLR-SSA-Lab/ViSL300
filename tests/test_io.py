import numpy as np
import pytest

from conftest import write_dcmp
from visl300 import read_dcmp, read_skeleton, read_video


def test_dcmp_roundtrip(tmp_path):
    arr = np.random.default_rng(1).integers(0, 65535, (3, 8, 10), dtype=np.uint16)
    write_dcmp(tmp_path / "a.dcmp", arr)
    out, meta = read_dcmp(tmp_path / "a.dcmp")
    assert out.dtype == np.uint16 and np.array_equal(out, arr)
    assert meta["shape"] == [3, 8, 10]


def test_dcmp_detects_corruption(tmp_path):
    p = tmp_path / "a.dcmp"
    write_dcmp(p, np.ones((2, 4, 4), np.uint16))
    data = bytearray(p.read_bytes())
    p.write_bytes(bytes(data[:-3]))
    with pytest.raises(Exception):
        read_dcmp(p)


def test_dcmp_rejects_non_dcmp2(tmp_path):
    p = tmp_path / "bad.dcmp"
    p.write_bytes(b"NOPE" + b"\x00" * 16)
    with pytest.raises(ValueError, match="not a DCMP2 file"):
        read_dcmp(p)


def test_skeleton_schema(release):
    s = read_skeleton(release / "official/skeleton/G001/S0001/001.npz")
    assert s["pose"].shape == (4, 33, 4) and s["left_hand"].shape == (4, 21, 3)
    assert all(a.dtype == np.float16 for a in s.values())


def test_video_frames(release):
    v = read_video(release / "official/rgb/G001/S0001/001.avi")
    assert v.dtype == np.uint8 and v.shape == (4, 32, 48, 3)
