import pytest

from visl300 import ClipIndex, read_dcmp
from visl300.dataset import _load, make_dataset


def test_filters(release):
    idx = ClipIndex(release)
    assert len(idx) == 4
    assert [c.clip_id for c in idx.filter(split="val")] == ["G001_S0002_001"]
    assert len(idx.filter(modality=["rgb", "skeleton"])) == 4
    assert len(idx.filter(modality="depth")) == 3
    assert len(idx.filter(modality="depth", require_valid_depth=False)) == 4
    assert [c.clip_id for c in idx.filter(modality="depth")] == [
        "G001_S0001_001",
        "G001_S0002_001",
        "G002_S0001_001",
    ]


def test_labels(release):
    idx = ClipIndex(release)
    assert {c.gloss_id: c.label_index for c in idx} == {1: 0, 2: 1, 3: 2}
    c2 = idx[2]
    assert (c2.rgb_frames, c2.depth_valid) == (4, True)
    c3 = idx[3]
    assert (c3.rgb_frames, c3.depth_valid) == (4, False)


def test_depth_slicing(release):
    idx = ClipIndex(release)
    c2 = idx[2]
    raw_depth, _ = read_dcmp(idx.path(c2, "depth"))
    assert raw_depth.shape == (5, 32, 48)
    assert not raw_depth[4].any()
    trimmed = _load(idx, c2, "depth")
    assert trimmed.shape == (4, 32, 48)
    assert trimmed[-1].any()


def test_dataset(release):
    pytest.importorskip("torch")

    idx = ClipIndex(release)
    ds = make_dataset(idx, ["skeleton"])
    sample, label = ds[0]
    assert sample["skeleton"]["pose"].shape == (4, 33, 4) and label == 0

    ds_depth = make_dataset(idx.filter(modality="depth"), ["depth"])
    assert len(ds_depth) == 3
    sample_d, label_d = ds_depth[2]
    assert sample_d["depth"].shape == (4, 32, 48) and label_d == 1
    assert sample_d["depth"][-1].any()


def test_non_contiguous_gloss_ids_rejected(release, tmp_path):
    import csv
    import shutil

    bad_root = tmp_path / "bad_release"
    shutil.copytree(release, bad_root)
    with open(bad_root / "metadata" / "glosses.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gloss_id", "vietnamese", "label_index"])
        for gid, lidx in ((1, 0), (2, 1), (4, 2)):
            w.writerow([gid, "x", lidx])

    with pytest.raises(ValueError, match="contiguous gloss_id"):
        ClipIndex(bad_root)


def test_subset_package_resolution(release, tmp_path):
    import shutil

    outer = tmp_path / "unpacked_zip"
    sub_root = outer / "ViSL300_v1_subset"
    shutil.copytree(release, sub_root)
    (sub_root / "metadata" / "clips.csv").rename(sub_root / "metadata" / "clips_subset.csv")

    idx_direct = ClipIndex(sub_root)
    idx_outer = ClipIndex(outer)
    assert len(idx_direct) == 4
    assert len(idx_outer) == 4
    assert idx_outer.root == sub_root
    assert all(idx_outer.path(c, "rgb").is_file() for c in idx_outer)

