"""Index of the samples in a release, built from metadata/clips.csv (or clips_subset.csv) and metadata/glosses.csv."""
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

MODALITIES = ("rgb", "depth", "skeleton")


@dataclass(frozen=True)
class Clip:
    clip_id: str
    gloss_id: int
    label_index: int
    person_id: str
    split: str
    paths: Dict[str, str]
    rgb_frames: int = 0
    depth_valid: bool = False


def _read(path: Path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _resolve_root(root: Path) -> Path:
    if (root / "metadata").is_dir():
        return root
    sub = root / "ViSL300_v1_subset"
    if (sub / "metadata").is_dir():
        return sub
    return root


def _load_contiguous_labels(meta: Path) -> Dict[int, int]:
    rows = _read(meta / "glosses.csv")
    if not rows:
        raise ValueError("metadata/glosses.csv is empty")
    labels: Dict[int, int] = {}
    for r in rows:
        gid = int(r["gloss_id"])
        lidx = int(r["label_index"])
        if gid in labels:
            raise ValueError(f"duplicate gloss_id {gid} in metadata/glosses.csv")
        labels[gid] = lidx
    expected_ids = set(range(1, len(rows) + 1))
    if set(labels.keys()) != expected_ids or any(lidx != gid - 1 for gid, lidx in labels.items()):
        raise ValueError(
            f"metadata/glosses.csv must use contiguous gloss_id 1..{len(rows)} with label_index == gloss_id - 1"
        )
    return labels


def _resolve_clips_csv(meta: Path) -> Path:
    full_csv = meta / "clips.csv"
    if full_csv.is_file():
        return full_csv
    sub_csv = meta / "clips_subset.csv"
    if sub_csv.is_file():
        return sub_csv
    raise FileNotFoundError(f"neither {full_csv} nor {sub_csv} exists")


class ClipIndex:
    """All samples of a release (or unpacked ViSL300_v1_subset package), with filters by split and modality."""

    def __init__(self, root, clips: Optional[List[Clip]] = None):
        self.root = _resolve_root(Path(root))
        if clips is None:
            meta = self.root / "metadata"
            labels = _load_contiguous_labels(meta)
            clips_csv = _resolve_clips_csv(meta)
            clips = [
                Clip(
                    clip_id=r["clip_id"],
                    gloss_id=int(r["gloss_id"]),
                    label_index=labels[int(r["gloss_id"])],
                    person_id=r["person_id"],
                    split=r["split"],
                    paths={m: r[f"{m}_path"] for m in MODALITIES},
                    rgb_frames=int(r["rgb_frames"]),
                    depth_valid=r["depth_valid"].strip().lower() == "true",
                )
                for r in _read(clips_csv)
            ]
        self.clips = clips

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> Clip:
        return self.clips[i]

    def __iter__(self):
        return iter(self.clips)

    def path(self, clip: Clip, modality: str) -> Path:
        return self.root / clip.paths[modality]

    def filter(
        self,
        split: Optional[str] = None,
        modality: Optional[Iterable[str]] = None,
        require_valid_depth: bool = True,
    ) -> "ClipIndex":
        """Return a new ClipIndex with the samples that match split.

        If modality is given, only samples whose files exist on disk are kept.
        When 'depth' is in modality and require_valid_depth is True, only samples
        with depth_valid == True are kept.
        """
        mods = [modality] if isinstance(modality, str) else list(modality or [])
        need_valid_depth = require_valid_depth and ("depth" in mods)
        out = [
            c
            for c in self.clips
            if (split is None or c.split == split)
            and (not need_valid_depth or c.depth_valid)
            and all(self.path(c, m).is_file() for m in mods)
        ]
        return ClipIndex(self.root, out)
