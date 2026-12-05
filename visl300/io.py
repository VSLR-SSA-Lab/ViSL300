"""Readers for the three ViSL300 file formats: .avi, .dcmp and .npz."""
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def read_video(path) -> np.ndarray:
    """Return all frames of an .avi as a uint8 array (T, H, W, 3) in RGB order."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video file: {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    return np.stack(frames)


def read_dcmp_header(path) -> dict:
    """Parse the JSON header of a DCMP2 .dcmp file, adding '_off' (payload offset)."""
    with open(path, "rb") as f:
        head = f.read(9)
        if len(head) < 9 or head[:4] != b"DCMP" or head[4] != 2:
            raise ValueError(f"not a DCMP2 file: {path}")
        n = struct.unpack("<I", head[5:9])[0]
        meta = json.loads(f.read(n).decode("utf-8"))
        meta["_off"] = 9 + n
    return meta


def read_dcmp(path, verify: bool = True) -> Tuple[np.ndarray, dict]:
    """Decode a DCMP2 .dcmp depth file. Returns the depth array (uint16, shape (T, H, W)) and the header."""
    meta = read_dcmp_header(path)
    with open(path, "rb") as f:
        f.seek(meta["_off"])
        payload = f.read()
    shape = tuple(meta["shape"])
    n = int(np.prod(shape))
    if meta.get("codec") != "planar-zlib":
        raise ValueError(f"unsupported codec {meta.get('codec')!r} in {path}")
    raw = zlib.decompress(payload)
    if len(raw) != 2 * n:
        raise ValueError(f"unexpected payload size in {path}: {len(raw)} bytes, expected {2 * n}")
    u8 = np.frombuffer(raw, dtype=np.uint8)
    arr = (u8[:n].astype(np.uint16) | (u8[n:].astype(np.uint16) << 8)).reshape(shape)
    if verify and meta.get("sha1"):
        got = hashlib.sha1(arr.astype("<u2").tobytes()).hexdigest()
        if got != meta["sha1"]:
            raise ValueError(f"sha1 mismatch in {path}: got {got}, expected {meta['sha1']}")
    return arr, meta


def read_skeleton(path) -> Dict[str, np.ndarray]:
    """Load a skeleton .npz file as a dict with pose (T, 33, 4), left_hand (T, 21, 3) and right_hand (T, 21, 3), all float16."""
    with np.load(Path(path)) as z:
        return {k: z[k] for k in ("pose", "left_hand", "right_hand")}
