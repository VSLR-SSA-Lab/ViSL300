#!/usr/bin/env python3
"""Extract MediaPipe Holistic skeletons from ViSL300 RGB clips.

Requires mediapipe==0.10.14 (it provides the legacy `mp.solutions.holistic`), opencv-python and numpy<2.
Each <name>.avi under --input is written as <name>.npz under --output, with the same relative path. The arrays are:
    pose        (T, 33, 4) float16  x, y, z, visibility
    left_hand   (T, 21, 3) float16  x, y, z
    right_hand  (T, 21, 3) float16  x, y, z
A body part that is not detected in a frame is stored as zeros. The face mesh is not saved.
Clips whose .npz already exists are skipped, so an interrupted run can be restarted with the same command.

    python scripts/extract_skeleton.py --input ViSL300_v1/official/rgb --output skeleton --workers 4
"""
import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HOLISTIC_KWARGS = dict(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    refine_face_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

def _init_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2

    cv2.setNumThreads(1)


def _landmarks(lms, n: int, width: int, visibility: bool) -> np.ndarray:
    if lms is None:
        return np.zeros((n, width), dtype=np.float32)
    rows = [[p.x, p.y, p.z, p.visibility] if visibility else [p.x, p.y, p.z] for p in lms.landmark]
    return np.array(rows, dtype=np.float32)


def extract(path: str):
    """Run Holistic on every frame of a video, reading the frames in order at full resolution.

    A new tracker is created for each video, so the result does not depend on the order in which videos are processed.
    """
    import cv2
    import mediapipe as mp_

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video file: {path}")
    pose, lh, rh = [], [], []
    holistic = mp_.solutions.holistic.Holistic(**HOLISTIC_KWARGS)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pose.append(_landmarks(res.pose_landmarks, 33, 4, True))
            lh.append(_landmarks(res.left_hand_landmarks, 21, 3, False))
            rh.append(_landmarks(res.right_hand_landmarks, 21, 3, False))
    finally:
        cap.release()
        holistic.close()
    if not pose:
        raise ValueError(f"no frames could be decoded from {path}")
    return tuple(np.stack(a).astype(np.float16) for a in (pose, lh, rh))


def _process(job):
    src, dst = job
    dst = Path(dst)
    if dst.exists():
        return src, "exists"
    try:
        pose, lh, rh = extract(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.stem}.tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, pose=pose, left_hand=lh, right_hand=rh)
        os.replace(tmp, dst)
        return src, "ok"
    except Exception as e:
        return src, f"error: {type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder searched recursively for .avi files")
    ap.add_argument("--output", required=True, help="folder where the .npz files are written (created if missing)")
    ap.add_argument("--workers", type=int, default=4, help="number of worker processes")
    args = ap.parse_args()

    src_root, dst_root = Path(args.input), Path(args.output)
    videos = sorted(src_root.rglob("*.avi"))
    jobs = [(str(v), str(dst_root / v.relative_to(src_root).with_suffix(".npz"))) for v in videos]
    print(f"{len(jobs)} clips, {args.workers} workers", flush=True)

    counts = {"ok": 0, "exists": 0, "error": 0}
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, _init_worker) as pool:
        for i, (src, status) in enumerate(pool.imap_unordered(_process, jobs), 1):
            counts[status.split(":")[0]] += 1
            if status.startswith("error"):
                print(f"{src}: {status}", flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {counts}", flush=True)
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
