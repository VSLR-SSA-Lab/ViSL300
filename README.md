# ViSL300 toolkit

Code for ViSL300 v1, a 300-class multimodal dataset of isolated signs in Vietnamese Sign Language. It contains readers for the
dataset files, a clip index with labels and signer-independent splits, the skeleton extraction script, a download
checker, and the code for the baseline models.

| Folder | Contents |
|---|---|
| `visl300/` | File readers, the clip index and an optional PyTorch `Dataset` |
| `scripts/` | Skeleton extraction, DCMP2 reader (`dcmp.py`) and download checker (`verify_download.py`) |
| `docs/` | DCMP2 format specification (`DCMP2.md`) |
| `benchmarks/` | Training and evaluation of the baseline models, described in [benchmarks/README.md](benchmarks/README.md) |
| `tests/` | Unit tests |

The RGB-D capture program used to record the dataset with Intel RealSense cameras is available at [dtungpka/ViSLCapture](https://github.com/dtungpka/ViSLCapture).

## Install

```
pip install .            # numpy only
pip install ".[video]"   # adds OpenCV, needed to read .avi files
pip install ".[torch]"   # adds PyTorch, needed for visl300.dataset
pip install ".[extract]" # OpenCV, mediapipe 0.10.14 and numpy<2, needed for scripts/extract_skeleton.py
```

## Data

ViSL300 v1 contains 59,563 clips across 300 signs and 352 participants. The dataset is distributed as 291 uncompressed `.tar` archives (481.36 GB total across colour, depth and skeleton modalities) together with `metadata/`, `benchmark/`, `documentation/` and `checksums/`. Depth archives are included in the release and remain optional if you work only with colour and skeleton inputs.

Unpack all downloaded `.tar` archives into one `ViSL300_v1/` folder alongside `metadata/`, `benchmark/`, `documentation/` and `checksums/`:

```bash
mkdir -p ViSL300_v1
for f in data/official/*/*.tar; do tar -xf "$f" -C ViSL300_v1; done
```

Extracted layout:

```
ViSL300_v1/
  metadata/                 clips.csv (9 columns), glosses.csv
  benchmark/                kfold_v1.csv
  documentation/            README.md, DCMP2.md, scripts/dcmp.py
  official/rgb/G001/S0001/001.avi
  official/depth/G001/S0001/001.dcmp
  official/skeleton/G001/S0001/001.npz
  checksums/                SHA256SUMS_archives.txt, SHA256SUMS_files_rgb.txt,
                            SHA256SUMS_files_depth_skeleton.txt, SHA256SUMS_metadata.txt
```

| Modality | File | Array |
|---|---|---|
| Colour | `.avi` | `(T, 480, 640, 3)` uint8, RGB |
| Depth | `.dcmp` | `(>= T, 480, 640)` uint16 (head region masked to `0`; slice to `rgb_frames`) |
| Skeleton | `.npz` | `pose` `(T, 33, 4)`: x, y, z, visibility; `left_hand`, `right_hand` `(T, 21, 3)`: x, y, z; float16 |

Skeleton parts that are not detected in a frame are stored as zeros. A depth file stores at least `rgb_frames` frames (occasionally with one trailing all-zero frame), and `visl300.dataset` slices depth arrays to `rgb_frames`. See [docs/DCMP2.md](docs/DCMP2.md) for the `.dcmp` format specification.

To check a download, run the checker either on the deposit folder containing the `.tar` archives or on the extracted `ViSL300_v1/` tree (missing depth archives or depth files are skipped automatically if you omitted the depth stream):

```bash
python scripts/verify_download.py DEPOSIT_DIR --archives   # verify .tar archives & metadata against checksums/
python scripts/verify_download.py ViSL300_v1               # verify extracted files against checksums/SHA256SUMS_*.txt
```

## Quick start

```python
from visl300 import ClipIndex, read_dcmp, read_skeleton, read_video

index = ClipIndex("ViSL300_v1")
train = index.filter(split="train", modality=["rgb", "skeleton"])
clip = train[0]
print(clip.clip_id, clip.label_index, clip.person_id)

frames = read_video(train.path(clip, "rgb"))
skeleton = read_skeleton(train.path(clip, "skeleton"))
depth, header = read_dcmp("ViSL300_v1/official/depth/G001/S0001/001.dcmp")
```

With PyTorch:

```python
from visl300.dataset import make_dataset

dataset = make_dataset(train, modalities=["skeleton"])
sample, label = dataset[0]       # sample["skeleton"]["pose"], label = label_index
```

`ClipIndex` works on both the full release (`metadata/clips.csv`) and an unpacked `ViSL300_v1_subset.zip` preview package (`metadata/clips_subset.csv`).
`ClipIndex.filter(..., require_valid_depth=True)` selects samples by `split` (`train`, `val` or `test`) and `modality` (samples whose files for the given
modalities exist on disk; when `"depth"` is requested and `require_valid_depth=True`, it also enforces `depth_valid == True`).
`Clip.label_index` is the class index from 0 to 299. All samples of a given `person_id` belong to a single split.

## Skeleton extraction

```bash
python scripts/extract_skeleton.py --input ViSL300_v1/official/rgb --output skeleton --workers 4
```

The script runs MediaPipe Holistic 0.10.14 in video mode (`mp.solutions.holistic`, `static_image_mode=False`,
`model_complexity=1`, `smooth_landmarks=True`, `refine_face_landmarks=False`, `min_detection_confidence=0.5`,
`min_tracking_confidence=0.5`) on every frame at the full 640 x 480 resolution, and writes one `.npz` per video in the format above. Each video gets a new
tracker, so the output is deterministic and does not depend on processing order.

Note: Released `.npz` landmark files were extracted from the original colour frames prior to face blurring (whereas released `.avi` files are face-blurred) using the same MediaPipe Holistic 0.10.14 video-mode settings above. Re-extracting landmarks from the blurred `.avi` files therefore yields small differences, especially in `z`, visibility, and hand landmarks. For comparison with published results, use the released skeleton files.

## Tests

```bash
pip install ".[test]"
pytest
```

Tests on real data run when the environment variable `VISL300_ROOT` points to an unpacked release.

## Citation

If you use ViSL300 v1 in your research, please cite the ViSL300 dataset record (https://doi.org/10.7910/DVN/UHIDHC) and the initial collection paper:

- ViSL300 v1 Dataset, Harvard Dataverse, https://doi.org/10.7910/DVN/UHIDHC.
- T.-H. Nguyen, D.-T. Duong, X.-P. Nguyen, V.-T. Nguyen, A RGB-D Dataset of Isolated Vietnamese Sign Language, in: W. Buntine et al. (Eds.), *Information and Communication Technology (SOICT 2025)*, Communications in Computer and Information Science, vol. 2916, Springer, Singapore, 2027, pp. 284-294. https://doi.org/10.1007/978-981-92-2600-9_22

## Licence

The code is released under the [MIT licence](LICENSE). The dataset is distributed under its own Data Use Agreement.
Third-party model code fetched by `benchmarks/third_party/setup.sh` remains under its original licence, listed
in [benchmarks/README.md](benchmarks/README.md).
