"""Score prediction files written by train_video.py, train_skeleton.py or fuse.py.

    python evaluate.py runs/i3d_rgb_l64_s1/test_logits.npz runs/hstgcn_s1/test_logits.npz
    python evaluate.py runs/i3d_rgb_l64_s1/test_logits.npz --clips $ROOT/metadata/clips.csv --depth-valid
    python evaluate.py runs/i3d_rgb_l64_s1/test_logits.npz --subset-from runs/i3d_depth_l64_s1/test_logits.npz
    python evaluate.py --kfold runs/hstgcn_f{0,1,2,3,4,5,6,7,8,9}/val_logits.npz

For a single split it reports top-1 and top-5 accuracy over clips, mean per-class top-1, macro F1, and a 95 % interval for top-1
from resampling whole persons (10,000 draws). With --kfold it reports the top-1 of each fold, its mean and standard
deviation, the naive and the corrected (Nadeau and Bengio) t intervals, and the pooled out-of-fold top-1 with its person-level
interval. Optional --clips/--depth-valid and --subset-from flags filter predictions onto a matched clip_id subset before scoring.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vislbench.metrics import group_bootstrap, kfold_summary, scores


def allowed_clip_ids(clips_arg, depth_valid, subset_from):
    allowed = None
    if clips_arg:
        p = Path(clips_arg)
        if p.is_dir():
            p = p / "metadata" / "clips.csv"
        with open(p, newline="", encoding="utf-8") as f:
            ids = {
                r["clip_id"]
                for r in csv.DictReader(f)
                if not depth_valid or r["depth_valid"].strip().lower() == "true"
            }
        allowed = ids
    if subset_from:
        with np.load(subset_from) as z:
            sub = set(z["clip_id"].astype(str).tolist())
        allowed = sub if allowed is None else (allowed & sub)
    return allowed


def load(path, allowed=None):
    with np.load(path) as z:
        logits, y, groups = z["logits"], z["label"].astype(int), z["person_id"].astype(str)
        if allowed is not None:
            cids = z["clip_id"].astype(str)
            mask = np.array([c in allowed for c in cids], dtype=bool)
            if not mask.any():
                raise ValueError(f"no clips remain in {path} after subset filtering")
            logits, y, groups = logits[mask], y[mask], groups[mask]
    return logits, y, groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--kfold", action="store_true", help="treat the files as the held-out predictions of the K folds, one file per fold")
    ap.add_argument("--clips", default=None, help="path to metadata/clips.csv (or release root) to filter predictions by clip_id")
    ap.add_argument("--depth-valid", action="store_true", help="keep only clips with depth_valid == True in --clips")
    ap.add_argument("--subset-from", default=None, help="reference predictions .npz whose clip_id set defines the evaluation subset")
    a = ap.parse_args()
    if a.depth_valid and not a.clips:
        ap.error("--depth-valid requires --clips")
    allowed = allowed_clip_ids(a.clips, a.depth_valid, a.subset_from)
    if not a.kfold:
        for f in a.files:
            logits, y, groups = load(f, allowed)
            s = scores(logits, y)
            s["top1_ci95"] = group_bootstrap(logits.argmax(1) == y, groups)
            print(json.dumps(dict(file=f, **s)))
        return
    folds = [load(f, allowed) for f in a.files]
    n = np.array([len(y) for _, y, _ in folds])
    acc = [float(np.mean(l.argmax(1) == y)) for l, y, _ in folds]
    r = float(np.mean(n / (n.sum() - n)))
    correct = np.concatenate([l.argmax(1) == y for l, y, _ in folds])
    groups = np.concatenate([g for _, _, g in folds])
    out = dict(fold_top1=acc, **kfold_summary(acc, r), pooled_top1=float(correct.mean()), pooled_ci95=group_bootstrap(correct, groups))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
