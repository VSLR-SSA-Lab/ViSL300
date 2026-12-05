"""Write the 224x224 signer-crop caches used by the video models.

For every clip it finds the signer box from the clip's skeleton, then writes every RGB frame cropped and resized
(rgb_g3). For clips with valid depth it also writes every valid depth frame, cropped and resized without averaging in missing
pixels, plus per-clip depth statistics (depth_g3).

    python prepare_video.py --root /path/to/ViSL300_v1 --out cache --workers 16
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from visl300 import read_dcmp, read_skeleton, read_video
from vislbench import release
from vislbench import video as V

os.environ.setdefault("OMP_NUM_THREADS", "1")


def boxes_of(row):
    try:
        pose = read_skeleton(row["skeleton_path"])["pose"].astype(np.float32)
        x0, y0, side, fallback = V.signer_box(pose)
        tb = V.torso_box(pose)
    except Exception:
        (x0, y0, side), fallback, tb = V.FALLBACK_BOX, True, None
    return (x0, y0, side), fallback, tb


def work(job):
    row, out = job
    box, fallback, tb = boxes_of(row)
    rec = dict(clip_id=row["clip_id"], x0=box[0], y0=box[1], side=box[2], fallback=fallback)
    rgb = out / "rgb_g3" / row["split"] / (row["clip_id"] + ".npy")
    if not rgb.exists():
        frames = read_video(row["rgb_path"])
        np.save(rgb, np.stack([V.crop_rgb(V.to_640x480(f), box) for f in frames]))
    rec["T_rgb"] = int(np.load(rgb, mmap_mode="r").shape[0])
    if row["depth_valid"]:
        dep = out / "depth_g3" / row["split"] / (row["clip_id"] + ".npy")
        meta = dep.with_suffix(".json")
        if not (dep.exists() and meta.exists()):
            d, _ = read_dcmp(row["depth_path"], verify=True)
            d = d[: int(row["rgb_frames"])]
            st = V.depth_stats(d, tb)
            np.save(dep, np.stack([V.crop_depth(f, box) for f in d]))
            meta.write_text(json.dumps(st))
        rec.update(T_depth=int(np.load(dep, mmap_mode="r").shape[0]), **json.loads(meta.read_text()))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="release folder holding metadata/ and official/")
    ap.add_argument("--out", required=True, help="folder for the caches (created if missing)")
    ap.add_argument("--splits", default="train,val,test", help="comma-separated splits to process")
    ap.add_argument("--workers", type=int, default=8, help="number of worker processes")
    a = ap.parse_args()
    out = Path(a.out)
    df = release.load_clips(a.root, "rgb")
    for split in a.splits.split(","):
        part = release.split(df, split)
        for kind in ("rgb_g3", "depth_g3"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        jobs = [(r, out) for r in part.to_dict("records")]
        with Pool(a.workers) as pool:
            recs = pool.map(work, jobs, chunksize=4)
        r = pd.DataFrame(recs)
        r.to_csv(out / ("boxes_%s.csv" % split), index=False, columns=["clip_id", "x0", "y0", "side", "fallback"])
        rgb = r.assign(path=[str((out / "rgb_g3" / split / (c + ".npy")).resolve()) for c in r.clip_id], T=r.T_rgb)
        rgb[["clip_id", "path", "T", "side"]].to_csv(out / "rgb_g3" / split / "index.csv", index=False)
        dep = r[part.depth_valid.values].copy()
        dep["path"] = [str((out / "depth_g3" / split / (c + ".npy")).resolve()) for c in dep.clip_id]
        dep["T"] = dep.T_depth.astype(int)
        dep[["clip_id", "path", "T", "side"] + V.STAT_NAMES].to_csv(out / "depth_g3" / split / "index.csv", index=False)
        bad = int((rgb["T"].values != part.rgb_frames.values).sum())
        print("%s: %d clips (%d with depth), %d with the default signer box (no usable skeleton), %d with a frame count different from rgb_frames in clips.csv"
              % (split, len(r), len(dep), int(r.fallback.sum()), bad), flush=True)


if __name__ == "__main__":
    main()
