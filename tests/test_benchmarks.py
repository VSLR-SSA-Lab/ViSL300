import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))


def _write_preds(path, clip_ids, labels, persons, logits):
    np.savez_compressed(
        path,
        clip_id=np.asarray(clip_ids, dtype=str),
        label=np.asarray(labels, dtype=np.int64),
        person_id=np.asarray(persons, dtype=str),
        logits=np.asarray(logits, dtype=np.float32),
    )


def test_release_load_clips(release):
    pytest.importorskip("pandas")
    from vislbench import release as rel

    df_rgb = rel.load_clips(release, "rgb")
    df_skel = rel.load_clips(release, "skeleton")
    df_depth = rel.load_clips(release, "depth")
    df_rgbd = rel.load_clips(release, "rgbd")
    assert len(df_rgb) == 4
    assert len(df_skel) == 4
    assert len(df_depth) == 3
    assert len(df_rgbd) == 3
    assert "G003_S0003_001" not in set(df_depth.clip_id)


def test_evaluate_subset_filtering(release, tmp_path):
    pytest.importorskip("sklearn")

    all_ids = ["G001_S0001_001", "G001_S0002_001", "G002_S0001_001", "G003_S0003_001"]
    labels = [0, 0, 1, 2]
    persons = ["P0001", "P0002", "P0001", "P0003"]
    logits = np.zeros((4, 300), dtype=np.float32)
    # First 3 correct, 4th (depth-invalid) wrong -> 3/4 = 0.75 overall, 3/3 = 1.0 on depth-valid subset
    logits[0, 0] = 5.0
    logits[1, 0] = 5.0
    logits[2, 1] = 5.0
    logits[3, 0] = 5.0

    pred_all = tmp_path / "all_logits.npz"
    pred_depth = tmp_path / "depth_logits.npz"
    _write_preds(pred_all, all_ids, labels, persons, logits)
    _write_preds(pred_depth, all_ids[:3], labels[:3], persons[:3], logits[:3])

    eval_py = BENCH_DIR / "evaluate.py"

    r_all = subprocess.run([sys.executable, str(eval_py), str(pred_all)], capture_output=True, text=True)
    assert r_all.returncode == 0, r_all.stderr
    d_all = json.loads(r_all.stdout)
    assert d_all["n"] == 4 and d_all["top1"] == pytest.approx(0.75)

    r_clips = subprocess.run(
        [sys.executable, str(eval_py), str(pred_all), "--clips", str(release / "metadata" / "clips.csv"), "--depth-valid"],
        capture_output=True,
        text=True,
    )
    assert r_clips.returncode == 0, r_clips.stderr
    d_clips = json.loads(r_clips.stdout)
    assert d_clips["n"] == 3 and d_clips["top1"] == pytest.approx(1.0)

    r_sub = subprocess.run(
        [sys.executable, str(eval_py), str(pred_all), "--subset-from", str(pred_depth)],
        capture_output=True,
        text=True,
    )
    assert r_sub.returncode == 0, r_sub.stderr
    d_sub = json.loads(r_sub.stdout)
    assert d_sub["n"] == 3 and d_sub["top1"] == pytest.approx(1.0)

    r_err = subprocess.run([sys.executable, str(eval_py), str(pred_all), "--depth-valid"], capture_output=True, text=True)
    assert r_err.returncode != 0


def test_release_subset_and_contiguous_glosses(release, tmp_path):
    pytest.importorskip("pandas")
    import csv
    import shutil
    from vislbench import release as rel

    outer = tmp_path / "unpacked_subset"
    sub_root = outer / "ViSL300_v1_subset"
    shutil.copytree(release, sub_root)
    (sub_root / "metadata" / "clips.csv").rename(sub_root / "metadata" / "clips_subset.csv")
    df = rel.load_clips(outer, "rgb")
    assert len(df) == 4

    with open(sub_root / "metadata" / "glosses.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gloss_id", "vietnamese", "label_index"])
        for gid, lidx in ((1, 0), (2, 1), (4, 2)):
            w.writerow([gid, "x", lidx])
    with pytest.raises(ValueError, match="contiguous gloss_id"):
        rel.load_clips(outer, "rgb")


def test_depth_65535_outlier_exclusion():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    import torch
    from vislbench import video

    # Frame with valid depth 1500 mm, missing 0, and 65535 sensor outliers
    frame = np.full((224, 224), 1500, dtype=np.uint16)
    frame[0:10, 0:10] = 0
    frame[10:20, 10:20] = 65535

    cropped = video.crop_depth(frame, (0, 0, 224))
    assert cropped.dtype == np.uint16
    assert int(cropped.max()) == 1500
    assert int(cropped[15, 15]) == 0
    assert int(cropped[100, 100]) == 1500

    clip = np.stack([frame, frame, frame], axis=0)
    st = video.depth_stats(clip, tb=(0, 0, 50, 50))
    assert st["min"] == 0.0
    assert st["max"] == 1500.0
    assert st["vmin"] == 1500.0
    assert st["vmax"] == 1500.0
    assert st["z0"] == 1500.0
    expected_inv = (100 + 100) / float(224 * 224)
    assert st["inv_frac"] == pytest.approx(expected_inv)

    stats_t = torch.tensor([[st[k] for k in video.STAT_NAMES]], dtype=torch.float32)
    d_t = torch.tensor([[[[0.0, 1500.0, 65535.0]]]], dtype=torch.float32)
    d0 = video.depth_map("D0", d_t, stats_t)
    assert d0[0, 0, 0, 0, 0].item() == pytest.approx(0.0)
    assert d0[0, 0, 0, 0, 1].item() == pytest.approx(1.0)
    assert d0[0, 0, 0, 0, 2].item() == pytest.approx(0.0)

    d1 = video.depth_map("D1", d_t, stats_t, W=1000.0)
    assert d1[0, 0, 0, 0, 0].item() == pytest.approx(1.0)
    assert d1[0, 0, 0, 0, 1].item() == pytest.approx(0.5)
    assert d1[0, 0, 0, 0, 2].item() == pytest.approx(1.0)

    dq = video.depth_map("DQ", d_t, stats_t, W=1000.0)
    assert dq[0, 0, 0, 0, 2].item() == pytest.approx(1.0)


def test_skeleton_coord_clip_config(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pandas")
    import pandas as pd
    from vislbench import skeleton as sk

    p = tmp_path / "outlier.npz"
    pose = np.zeros((4, 33, 4), dtype=np.float16)
    pose[:, 0, 0] = 5.5
    pose[:, 0, 1] = -3.2
    lh = np.zeros((4, 21, 3), dtype=np.float16)
    rh = np.zeros((4, 21, 3), dtype=np.float16)
    rh[:, 0, 0] = 4.0
    np.savez(p, pose=pose, left_hand=lh, right_hand=rh)

    arr_default = sk.load_skeleton(p)
    assert float(arr_default.max()) == pytest.approx(2.0)
    assert float(arr_default.min()) == pytest.approx(-2.0)

    arr_unclipped = sk.load_skeleton(p, coord_clip=None)
    assert float(arr_unclipped[:, 0, 0].max()) == pytest.approx(5.5, rel=1e-2)

    df = pd.DataFrame([{"clip_id": "G001_S0001_001", "skeleton_path": str(p), "label": 0}])
    ds_custom = sk.SkeletonClips(
        df,
        {"stream": "joint", "layout": "mp75", "L": 4, "aug": False, "centre_nose": False, "coord_clip": [-1.5, 1.5]},
        train=False,
        seed=1,
    )
    x_custom, y = ds_custom[0]
    assert y == 0
    assert float(x_custom.max()) == pytest.approx(1.5)
    assert float(x_custom.min()) == pytest.approx(-1.5)

