"""Read the official ViSL300 split from a release folder, using metadata/clips.csv and metadata/glosses.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

N_CLASSES = 300
FOLDS_CSV = Path(__file__).resolve().parents[1] / "splits" / "kfold_v1.csv"


def _resolve_root(root: Path) -> Path:
    if (root / "metadata").is_dir():
        return root
    sub = root / "ViSL300_v1_subset"
    if (sub / "metadata").is_dir():
        return sub
    return root


def load_clips(root, modality="rgb"):
    """Dataset samples with integer labels, sorted by clip_id.

    modality "rgb" keeps all samples, "depth" and "rgbd" keep samples with valid depth, and "skeleton" keeps all samples, as every released sample includes landmarks.
    """
    root = _resolve_root(Path(root))
    meta = root / "metadata"
    full_csv = meta / "clips.csv"
    sub_csv = meta / "clips_subset.csv"
    if full_csv.is_file():
        clips_csv = full_csv
    elif sub_csv.is_file():
        clips_csv = sub_csv
    else:
        raise FileNotFoundError(f"neither {full_csv} nor {sub_csv} exists")
    df = pd.read_csv(clips_csv, dtype=str, keep_default_na=False)
    glosses = pd.read_csv(meta / "glosses.csv")
    gids = glosses["gloss_id"].astype(int).tolist()
    lidxs = glosses["label_index"].astype(int).tolist()
    if not gids or set(gids) != set(range(1, len(gids) + 1)) or any(li != gi - 1 for gi, li in zip(gids, lidxs)):
        raise ValueError(f"metadata/glosses.csv must use contiguous gloss_id 1..{len(gids)} with label_index == gloss_id - 1")
    label = df.gloss_id.astype(int).map(glosses.set_index("gloss_id").label_index)
    if label.isna().any():
        raise ValueError("clips.csv contains a gloss_id missing from metadata/glosses.csv")
    df["label"] = label.astype(int)
    df["rgb_frames"] = df.rgb_frames.astype(float).astype(int)
    df["depth_valid"] = df.depth_valid.str.lower().eq("true")
    for m in ("rgb", "depth", "skeleton"):
        df[m + "_path"] = [str(root / p) for p in df[m + "_path"]]
    if modality in ("depth", "rgbd"):
        df = df[df.depth_valid]
    elif modality not in ("rgb", "skeleton"):
        raise ValueError("unknown modality %r: use 'rgb', 'depth', 'rgbd' or 'skeleton'" % modality)
    return df.sort_values("clip_id").reset_index(drop=True)


def split(df, name):
    return df[df.split == name].reset_index(drop=True)


def train_eval_sets(df, fold=None):
    """Return (train, val) of the official split, or of k-fold cross-validation over the train and val signers.

    With fold k, the persons of fold k form the held-out set and the other folds the training set.
    """
    if fold is None:
        return split(df, "train"), split(df, "val")
    folds = pd.read_csv(FOLDS_CSV).set_index("person_id").fold
    pool = df[df.split.isin(["train", "val"])].copy()
    pool["fold"] = pool.person_id.map(folds)
    if pool.fold.isna().any():
        raise ValueError("train/val person_id missing from %s" % FOLDS_CSV)
    held = pool.fold.astype(int) == int(fold)
    return pool[~held].reset_index(drop=True), pool[held].reset_index(drop=True)


def check_disjoint(tr, va):
    assert not set(tr.person_id) & set(va.person_id), "training and evaluation sets share a person_id"
    assert np.all(np.isin(np.arange(N_CLASSES), tr.label)), "at least one class is missing from the training set"
