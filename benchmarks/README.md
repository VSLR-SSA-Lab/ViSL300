# ViSL300 benchmarks

Code and configurations for the baseline models on the official ViSL300 split (300 signs, person-disjoint train / val / test).
Every model is trained on `train`, its last-epoch weights are kept, and it is scored once on `val` and `test`.
Validation accuracy is logged during training but never used to pick a checkpoint.

## Setup

```bash
pip install -r requirements.txt
pip install -e ..                 # the visl300 data toolkit, which reads the .avi, .dcmp and .npz files
bash third_party/setup.sh         # downloads the published model code at fixed commits and applies the patches in third_party/patches/
```

`third_party/setup.sh` needs `git`, `patch` and internet access. The patches only make the upstream code importable as packages
and let it run on any device and on PyTorch 2.x. Two of them change behaviour, and both match how the models were trained:
SL-GCN passes `block_size` to its temporal DropBlock (upstream ignores it and uses 41), and SPOTER is batched with
`hidden_dim=162` and a learned positional vector of shape (1, 1, 162).

| Upstream | Commit | Licence (as stated by the repository) |
|---|---|---|
| [piergiaj/pytorch-i3d](https://github.com/piergiaj/pytorch-i3d) | 05783d11f9632b25fe3d50395a9c9bb51f848d6d | Apache-2.0 |
| [0aqz0/SLR](https://github.com/0aqz0/SLR) | afc630cdaac7e80421f469eb013f3999fb088a3c | none stated |
| [lshiwjx/2s-AGCN](https://github.com/lshiwjx/2s-AGCN) | 953c14fc10883cd869646328f5d522e9e9282063 | CC BY-NC 4.0 |
| [Uason-Chen/CTR-GCN](https://github.com/Uason-Chen/CTR-GCN) | e13d7582e281d06711eeecb380a472b278ae1663 | CC BY-NC 4.0 |
| [kenziyuliu/MS-G3D](https://github.com/kenziyuliu/MS-G3D) | 2f927f47143c7242e4875ddb08727bf5396aab46 | MIT |
| [jackyjsy/CVPR21Chal-SLR](https://github.com/jackyjsy/CVPR21Chal-SLR) (SL-GCN) | de6c53a6fbbc08a5d9a728e33614a4541836714c | CC0-1.0 |
| [matyasbohacek/spoter](https://github.com/matyasbohacek/spoter) | 0f909bf92690772f43f0062be41860ed85b461ad | Apache-2.0 |

The upstream code is not part of this repository; `setup.sh` fetches it, and its use is governed by each upstream licence.
The files in `third_party/patches/` modify those sources and carry the same terms.

Pretrained weights: ImageNet ResNet-18 (torchvision, fetched on first use), Kinetics-400 I3D (`rgb_imagenet.pt` from pytorch-i3d,
copied by `setup.sh`), and the torchvision Kinetics-400 checkpoints of Video Swin-T and MViTv2-S, which must be in the torch hub cache. This command downloads them:

```bash
python -c "from torchvision.models.video import swin3d_t, mvit_v2_s; swin3d_t(weights='KINETICS400_V1'); mvit_v2_s(weights='KINETICS400_V1')"
```

## Data

`--root` is the release folder that holds `metadata/` and `official/`. Labels are the `label_index` column of
`metadata/glosses.csv` and the split is the `split` column of `metadata/clips.csv`. Depth models
use the clips whose `depth_valid` column is true, and the RGB-D fusion models use the same clips.

Most video models read a cache of 224x224 signer crops that keeps every frame. Build it once before training:

```bash
python prepare_video.py --root $ROOT --out cache --workers 16
```

The signer box is a square around pose landmarks 0 to 22 of the clip's skeleton, with a 15 % margin. Depth is cropped with
the same box. The `g0` and `g1` CNN-LSTM variants decode the videos directly, so they need no cache.

## Training and evaluation

Each run writes `final.pt`, `history.csv`, `val_logits.npz` and `test_logits.npz` to `--out`.

```bash
python train_video.py    --config configs/video/<name>.yaml    --root $ROOT --cache cache --out runs/<name>_s<seed> --seed <seed>
python train_skeleton.py --config configs/skeleton/<name>.yaml --root $ROOT --out runs/<name>_s<seed> --seed <seed>
python evaluate.py runs/<name>_s<seed>/test_logits.npz
```

`evaluate.py` reports top-1 and top-5 accuracy over clips, mean per-class top-1, macro F1, and a 95 % interval for top-1 from
resampling whole persons (10,000 draws, seed 0).

### Evaluation population

RGB, skeleton, and `rgb+skel` models evaluate on all `7,639` test clips, whereas depth, RGB-D, and trimodal models evaluate on the `7,608` depth-valid test clips (`depth_valid == True`). Direct cross-modal comparisons (for example, comparing RGB or `rgb+skel` against depth or trimodal fusion on the same clips) should evaluate all models on the matched `7,608` depth-valid subset, either by passing `--clips $ROOT/metadata/clips.csv --depth-valid` or `--subset-from <depth_test_logits.npz>` to `evaluate.py`:

```bash
python evaluate.py runs/i3d_rgb_l64_s1/test_logits.npz --clips $ROOT/metadata/clips.csv --depth-valid
python evaluate.py runs/i3d_rgb_l64_s1/test_logits.npz --subset-from runs/i3d_depth_l64_s1/test_logits.npz
```

### Video models

| Model | Config | Seeds |
|---|---|---|
| CNN-LSTM, RGB, signer crop | `configs/video/cnnlstm_rgb_g3.yaml` | 1, 2, 3 |
| CNN-LSTM, RGB, full frame resized | `configs/video/cnnlstm_rgb_g1.yaml` | 1, 2, 3 |
| CNN-LSTM, RGB, native 224 window | `configs/video/cnnlstm_rgb_g0.yaml` | 1, 2 |
| CNN-LSTM, depth | `configs/video/cnnlstm_depth.yaml` | 1, 2, 3 |
| I3D, RGB, 16 / 32 / 64 frames | `configs/video/i3d_rgb_l16.yaml`, `i3d_rgb_l32.yaml`, `i3d_rgb_l64.yaml` | 1, 2 / 1, 2, 3 / 1, 2, 3 |
| I3D, depth maps D0 / D1 / DQ, 32 frames | `configs/video/i3d_depth_d0.yaml`, `i3d_depth_d1.yaml`, `i3d_depth_dq.yaml` | 1, 2 / 1, 2, 3 / 1, 2 |
| I3D, depth (D1), 64 frames | `configs/video/i3d_depth_l64.yaml` | 1 |
| Video Swin-T, RGB | `configs/video/swin3d_t.yaml` | 1 |
| MViTv2-S, RGB | `configs/video/mvit_v2_s.yaml` | 1 |
| I3D early fusion, RGB-D | `configs/video/i3d_rgbd_early.yaml` | 1 |
| I3D mid fusion, RGB-D | `configs/video/i3d_rgbd_mid.yaml` | 1 |

Depth maps: D0 scales each sample by its minimum and maximum depth, zeros included and `65535` sensor outliers excluded. D1 maps a window of 1000 depth units on each side of
the signer's median torso depth to [0, 1] and sets missing (`0`), sensor-outlier (`65535`), and out-of-window pixels to 1. DQ is D1 rounded to 8 bits.

### Skeleton models

| Model | Config | Seeds |
|---|---|---|
| H-STGCN | `configs/skeleton/hstgcn.yaml` | 1, 2, 3 |
| CTR-GCN | `configs/skeleton/ctrgcn.yaml` | 1 |
| MS-G3D | `configs/skeleton/msg3d.yaml` | 1 |
| 2s-AGCN, joint and bone | `configs/skeleton/agcn_joint.yaml`, `agcn_bone.yaml` | 1 |
| SL-GCN, four streams | `configs/skeleton/slgcn_joint.yaml`, `slgcn_bone.yaml`, `slgcn_joint_motion.yaml`, `slgcn_bone_motion.yaml` | 1 |
| SPOTER | `configs/skeleton/spoter.yaml` | 1 |

All skeleton configs set `data.coord_clip: [-2.0, 2.0]` so extrapolated out-of-frame MediaPipe coordinates are bounded consistently before graph convolutions.

The multi-stream models are trained one stream at a time and fused with fixed weights, for example:

```bash
python fuse.py streams --rule agcn --inputs joint=runs/agcn_joint_s1/test_logits.npz bone=runs/agcn_bone_s1/test_logits.npz --out runs/agcn_test.npz
python fuse.py streams --rule slgcn --inputs joint=runs/slgcn_joint_s1/test_logits.npz bone=runs/slgcn_bone_s1/test_logits.npz \
    joint_motion=runs/slgcn_joint_motion_s1/test_logits.npz bone_motion=runs/slgcn_bone_motion_s1/test_logits.npz --out runs/slgcn_test.npz
python evaluate.py runs/agcn_test.npz runs/slgcn_test.npz
```

`agcn` adds the two softmax outputs (`agcn_raw` adds the raw logits); `slgcn` adds the raw logits of the four streams (joint, bone, joint motion, bone motion) with weights 1.0, 0.9, 0.5 and 0.5.

### Fusion of modalities

Late fusion fits its parameters on the validation predictions of the members and applies them to their test predictions,
for every subset of two or more members. The rules are `sum`, `product` (sum of log-probabilities), `max`, `borda` (Borda count),
`acc_weighted` (weights proportional to validation accuracy), `temperature` (per-member temperature scaling), `logreg` (logistic
regression on the stacked probabilities), `dempster_shafer` and `grid_weighted` (weights searched on a 0.05 grid). Each rule writes
`<members>_<rule>_test.npz` to `--out`:

```bash
python fuse.py late --member rgb=runs/i3d_rgb_l64_s1 depth=runs/i3d_depth_l64_s1 skel=runs/hstgcn_s1 --out runs/late_i3d
python fuse.py late --member rgb=runs/swin3d_t_s1 depth=runs/i3d_depth_l64_s1 skel=runs/hstgcn_s1 --out runs/late_swin
python evaluate.py runs/late_i3d/*_test.npz
```

RMA-MoE returns the skeleton prediction when its softmax confidence reaches a threshold and a weighted sum of the three
models' logits otherwise. The threshold and weights are chosen on the validation split from a fixed grid:

```bash
python fuse.py rmamoe --member skel=runs/hstgcn_s1 rgb=runs/swin3d_t_s1 depth=runs/i3d_depth_l64_s1 --out runs/rmamoe
python evaluate.py runs/rmamoe/rmamoe_test.npz
```

Fusion uses the clips that all members have predictions for; with a depth member, these are the clips with valid depth.

### K-fold cross-validation

`splits/kfold_v1.csv` is the person-level fold table matching the deposit's `benchmark/kfold_v1.csv`; it assigns the 302 persons of the train and val splits to 10 folds. With `--fold k` the persons of
fold k are held out, the model trains on the rest, and the test split is not used.

```bash
for k in 0 1 2 3 4 5 6 7 8 9; do
  python train_skeleton.py --config configs/skeleton/hstgcn.yaml --root $ROOT --out runs/hstgcn_f$k --fold $k
  python train_video.py --config configs/video/cnnlstm_rgb_g3.yaml --root $ROOT --cache cache --out runs/cnnlstm_f$k --fold $k
done
python evaluate.py --kfold runs/hstgcn_f*/val_logits.npz
python evaluate.py --kfold runs/cnnlstm_f*/val_logits.npz
```

### Model size and speed

```bash
python profile_models.py --config configs/video/i3d_rgb_l64.yaml
```

prints the number of parameters, the GMACs at batch size 1 (fvcore) and the mean forward time in milliseconds at batch sizes 1 and 8 (the timing needs a CUDA GPU).

## Notes

- Training uses fp16 autocast for the video models and fp32 for the skeleton models.
- A run resumes from `last.pt` in `--out` when that file exists, so an interrupted run can be restarted with the same command.
- GPU kernels are not deterministic (`cudnn.benchmark` is on), so a rerun with the same seed gives close but not identical numbers.
