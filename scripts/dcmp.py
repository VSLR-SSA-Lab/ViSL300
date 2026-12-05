#!/usr/bin/env python3
"""dcmp.py: reader and writer for the ViSL300 DCMP2 depth container.

Format (DCMP2):
  b'DCMP' <u8 version=2> <u32 LE json_len> <json{shape,dtype,codec,sha1}> <payload>
  codec "planar-zlib": zlib over [all low bytes | all high bytes] of the uint16 array (global,
  not per-frame). json.sha1 = SHA-1 of the decoded little-endian uint16 bytes.
"""
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path
import numpy as np


def read_header(path):
    with open(path, "rb") as f:
        head = f.read(9)
        if len(head) < 9 or head[:4] != b"DCMP" or head[4] != 2:
            raise ValueError(f"not a DCMP2 file: {path}")
        n = struct.unpack("<I", head[5:9])[0]
        meta = json.loads(f.read(n).decode("utf-8"))
        meta["_fmt"] = "v1/DCMP2"
        meta["_off"] = 9 + n
    return meta


def decode(path, verify=True):
    meta = read_header(path)
    with open(path, "rb") as f:
        f.seek(meta["_off"])
        payload = f.read()
    if meta.get("codec") != "planar-zlib":
        raise ValueError(f"unknown codec {meta.get('codec')}")
    shape = tuple(meta["shape"])
    n = int(np.prod(shape))
    raw = zlib.decompress(payload)
    if len(raw) != 2 * n:
        raise ValueError(f"payload {len(raw)} != {2 * n}")
    u8 = np.frombuffer(raw, dtype=np.uint8)
    arr = (u8[:n].astype(np.uint16) | (u8[n:].astype(np.uint16) << 8)).reshape(shape)
    if verify and meta.get("sha1"):
        got = hashlib.sha1(arr.astype("<u2").tobytes()).hexdigest()
        if got != meta["sha1"]:
            raise ValueError(f"sha1 mismatch {got} != {meta['sha1']}")
    return arr, meta


def encode(arr, path, level=4):
    """Write a DCMP2 depth container (planar-zlib uint16)."""
    a = np.ascontiguousarray(arr.astype("<u2"))
    sha1 = hashlib.sha1(a.tobytes()).hexdigest()
    lo = (a & 0xFF).astype(np.uint8).ravel()
    hi = (a >> 8).astype(np.uint8).ravel()
    payload = zlib.compress(np.concatenate([lo, hi]).tobytes(), level)
    meta = json.dumps(dict(shape=list(a.shape), dtype="uint16", codec="planar-zlib", sha1=sha1)).encode("utf-8")
    with open(path, "wb") as f:
        f.write(b"DCMP")
        f.write(bytes([2]))
        f.write(struct.pack("<I", len(meta)))
        f.write(meta)
        f.write(payload)
    return sha1


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            a, m = decode(Path(p))
            print(f"OK  {m['_fmt']:9s} {a.shape} {a.dtype} min={int(a.min())} max={int(a.max())} nonzero={float((a > 0).mean()):.3f}  {p}")
        except Exception as e:
            print(f"ERR {type(e).__name__}: {e}  {p}")
