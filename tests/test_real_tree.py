"""Runs only when VISL300_ROOT points at an unpacked release (RGB and skeleton are enough)."""
import os

import pytest

from visl300 import ClipIndex, read_skeleton, read_video

ROOT = os.environ.get("VISL300_ROOT")
pytestmark = pytest.mark.skipif(not ROOT, reason="VISL300_ROOT not set")


def test_real_clips():
    idx = ClipIndex(ROOT).filter(modality=["rgb", "skeleton"])
    assert len(idx) > 0
    c = idx[0]
    video = read_video(idx.path(c, "rgb"))
    skel = read_skeleton(idx.path(c, "skeleton"))
    assert video.shape[0] == skel["pose"].shape[0]
    assert c.label_index is not None
