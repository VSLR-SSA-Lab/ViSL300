"""An optional PyTorch Dataset built on a ClipIndex."""
from typing import Sequence

from .index import ClipIndex
from .io import read_dcmp, read_skeleton, read_video


def _load(index: ClipIndex, clip, modality: str):
    p = index.path(clip, modality)
    if modality == "rgb":
        return read_video(p)
    if modality == "depth":
        return read_dcmp(p)[0][: clip.rgb_frames]
    return read_skeleton(p)


def make_dataset(index: ClipIndex, modalities: Sequence[str] = ("skeleton",), transform=None):
    """Return a torch.utils.data.Dataset yielding ({modality: data}, label_index).

    torch is imported only when this function is called, so it is required only if you use it.
    """
    from torch.utils.data import Dataset

    clips = list(index)

    class ViSL300(Dataset):
        def __len__(self) -> int:
            return len(clips)

        def __getitem__(self, i: int):
            c = clips[i]
            sample = {m: _load(index, c, m) for m in modalities}
            if transform is not None:
                sample = transform(sample)
            return sample, c.label_index

    return ViSL300()
