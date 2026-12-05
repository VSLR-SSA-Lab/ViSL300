import csv
import hashlib
import json
import struct
import zlib

import numpy as np
import pytest


def write_dcmp(path, arr):
    a = np.ascontiguousarray(arr.astype("<u2"))
    payload = zlib.compress(np.concatenate([(a & 0xFF).astype(np.uint8).ravel(), (a >> 8).astype(np.uint8).ravel()]).tobytes())
    meta = json.dumps(dict(shape=list(a.shape), dtype="uint16", codec="planar-zlib", sha1=hashlib.sha1(a.tobytes()).hexdigest())).encode()
    path.write_bytes(b"DCMP" + bytes([2]) + struct.pack("<I", len(meta)) + meta + payload)


def write_avi(path, frames):
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (frames.shape[2], frames.shape[1]))
    for f in frames:
        w.write(f)
    w.release()


@pytest.fixture
def release(tmp_path):
    """A tiny release tree: 4 clips (3 signs; depth present on disk for all 4, valid on 3)."""
    root = tmp_path / "ViSL300_v1"
    (root / "metadata").mkdir(parents=True)
    rows = [
        ("G001_S0001_001", 1, "P0001", "train", True, 4),
        ("G001_S0002_001", 1, "P0002", "val", True, 4),
        ("G002_S0001_001", 2, "P0001", "train", True, 5),
        ("G003_S0003_001", 3, "P0003", "test", False, 4),
    ]
    cols = [
        "clip_id", "gloss_id", "person_id", "split",
        "rgb_path", "depth_path", "skeleton_path",
        "rgb_frames", "depth_valid",
    ]
    rng = np.random.default_rng(0)
    with open(root / "metadata" / "clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for cid, g, p, sp, depth_valid, d_frames in rows:
            s = cid.split("_")[1]
            stem = f"official/%s/G{g:03d}/{s}/001.%s"
            w.writerow([
                cid, g, p, sp,
                stem % ("rgb", "avi"), stem % ("depth", "dcmp"), stem % ("skeleton", "npz"),
                4, str(depth_valid),
            ])
            for kind in ("rgb", "depth", "skeleton"):
                (root / (stem % (kind, "x")).rsplit("/", 1)[0]).mkdir(parents=True, exist_ok=True)
            write_avi(root / (stem % ("rgb", "avi")), rng.integers(0, 255, (4, 32, 48, 3), dtype=np.uint8))
            depth_arr = np.zeros((d_frames, 32, 48), dtype=np.uint16)
            depth_arr[:4] = rng.integers(1, 4000, (4, 32, 48), dtype=np.uint16)
            write_dcmp(root / (stem % ("depth", "dcmp")), depth_arr)
            np.savez(root / (stem % ("skeleton", "npz")), pose=rng.random((4, 33, 4)).astype(np.float16),
                     left_hand=np.zeros((4, 21, 3), np.float16), right_hand=rng.random((4, 21, 3)).astype(np.float16))
    with open(root / "metadata" / "glosses.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gloss_id", "vietnamese", "label_index"])
        for g in (1, 2, 3):
            w.writerow([g, "x", g - 1])
    return root
