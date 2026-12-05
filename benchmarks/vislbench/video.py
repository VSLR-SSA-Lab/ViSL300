"""Video inputs: signer crop, depth statistics, clip datasets and the GPU-side transforms."""
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .common import EpochSampler, clip_rng, uniform_segments

SIZE = 224
W0, H0 = 640, 480
FALLBACK_BOX = (80, 0, 480)
STAT_NAMES = ["min", "max", "vmin", "vmax", "p2", "p98", "p5", "p95", "z0", "inv_frac", "p50"]
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NORMS = {"imagenet": IMAGENET, "swin3d_k400": IMAGENET, "mvit_k400": ((0.45, 0.45, 0.45), (0.225, 0.225, 0.225))}
cv2.setNumThreads(1)


def signer_box(pose, margin=0.15):
    """Square crop (x0, y0, side) around pose landmarks 0 to 22 over the whole clip, or the centre 480x480 square when no pose is usable."""
    up = slice(0, 23)
    vis = pose[:, up, 3] >= 0.5
    px, py = pose[:, up, 0] * W0, pose[:, up, 1] * H0
    ok = np.any(pose != 0, axis=(1, 2)) & (vis.sum(1) >= 6)
    if not ok.any():
        return FALLBACK_BOX + (True,)
    big = np.float32(1e9)
    m = vis[ok]
    ux0 = float(np.where(m, px[ok], big).min(1).min())
    ux1 = float(np.where(m, px[ok], -big).max(1).max())
    uy0 = float(np.where(m, py[ok], big).min(1).min())
    uy1 = float(np.where(m, py[ok], -big).max(1).max())
    side = min(max(ux1 - ux0, uy1 - uy0) * (1.0 + 2.0 * margin), float(H0))
    side = max(side, 32.0)
    cx = min(max((ux0 + ux1) / 2.0, side / 2.0), W0 - side / 2.0)
    cy = min(max((uy0 + uy1) / 2.0, side / 2.0), H0 - side / 2.0)
    s = int(round(side))
    x0 = int(min(max(round(cx - side / 2.0), 0), W0 - s))
    y0 = int(min(max(round(cy - side / 2.0), 0), H0 - s))
    return x0, y0, s, False


def torso_box(pose):
    """Torso box (x0, y0, x1, y1) in pixels, computed from the median shoulder positions, or None when it cannot be computed."""
    ok = (pose[:, [11, 12], 3] > 0.5).all(1)
    if ok.sum() < 3:
        return None
    sh = np.median(pose[ok][:, [11, 12], :2], axis=0)
    sw = abs(sh[1, 0] - sh[0, 0])
    if sw < 0.04:
        return None
    xl, xr = min(sh[:, 0]), max(sh[:, 0])
    xs0, xs1 = xl + 0.15 * sw, xr - 0.15 * sw
    sy = sh[:, 1].mean()
    y0, y1 = sy + 0.10 * sw, min(sy + 0.90 * sw, 0.98)
    if y1 - y0 < 0.03:
        return None
    return (int(max(0, np.floor(xs0 * W0))), int(max(0, np.floor(y0 * H0))),
            int(min(W0, np.ceil(xs1 * W0))), int(min(H0, np.ceil(y1 * H0))))


def crop_square_pad(img, x0, y0, side):
    H, W = img.shape[:2]
    x1, y1 = x0 + side, y0 + side
    if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H:
        return img[y0:y1, x0:x1]
    out = np.zeros((side, side) + img.shape[2:], img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def crop_rgb(frame, box):
    c = crop_square_pad(frame, *box)
    return cv2.resize(np.ascontiguousarray(c), (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crop_depth(frame, box):
    """Area resize that averages only valid (0 < pixel < 65535) pixels, excluding missing/masked 0 and 65535 sensor outliers.

    An output pixel with fewer than half of its input pixels valid becomes 0.
    """
    c = crop_square_pad(frame, *box)
    v = ((c > 0) & (c < 65535)).astype(np.float32)
    num = cv2.resize(c.astype(np.float32) * v, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    den = cv2.resize(v, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    out = np.where(den >= 0.5, num / np.maximum(den, 1e-6), 0.0)
    return np.rint(out).clip(0, 65534).astype(np.uint16)


def to_640x480(frame):
    if frame.shape[:2] != (H0, W0):
        frame = cv2.resize(frame, (W0, H0), interpolation=cv2.INTER_AREA)
    return frame


def depth_stats(a, tb):
    """Per-sample statistics of the raw depth (T, 480, 640), excluding 0 and 65535 sensor outliers. z0 is the median torso depth."""
    hist = np.zeros(65536, np.int64)
    meds = []
    for f in a:
        hist += np.bincount(f.ravel(), minlength=65536)
        if tb is not None:
            blk = f[tb[1]:tb[3], tb[0]:tb[2]]
            v = blk[(blk > 0) & (blk < 65535)]
            if v.size >= 20:
                meds.append(float(np.median(v)))
    tot = int(hist.sum())
    h = hist.copy()
    h[0] = 0
    h[65535] = 0
    nv = int(h.sum())
    h_d0 = hist.copy()
    h_d0[65535] = 0
    nz_d0 = np.flatnonzero(h_d0)
    st = dict(
        min=float(nz_d0[0]) if nz_d0.size else 0.0,
        max=float(nz_d0[-1]) if nz_d0.size else 0.0,
        inv_frac=float((hist[0] + hist[65535]) / max(tot, 1)),
    )
    if nv > 0:
        cum = np.cumsum(h)
        nzv = np.flatnonzero(h)
        st.update(vmin=float(nzv[0]), vmax=float(nzv[-1]))
        for q, name in ((2, "p2"), (98, "p98"), (5, "p5"), (95, "p95"), (50, "p50")):
            st[name] = float(np.searchsorted(cum, q / 100.0 * nv))
    else:
        st.update(vmin=0.0, vmax=1.0, p2=0.0, p98=1.0, p5=0.0, p95=1.0, p50=0.0)
    st["z0"] = float(np.median(meds)) if len(meds) >= 3 else (st["p50"] if nv > 0 else 2000.0)
    return st


def decode_frames(path, idx):
    """RGB 640x480 frames at the indices idx (which may repeat), decoding the video sequentially."""
    cap = cv2.VideoCapture(str(path))
    want = set(int(k) for k in idx)
    got, prev, k = {}, None, 0
    while k <= max(want):
        if k in want:
            ok, fr = cap.read()
            if not ok:
                break
            prev = got[k] = to_640x480(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        elif not cap.grab():
            break
        k += 1
    cap.release()
    if prev is None:
        raise RuntimeError("no frames decoded from %s" % path)
    return [got.get(int(j), prev) for j in idx]


def jitter_params(rng):
    s = rng.uniform(0.85, 1.0)
    m = 1.0 - s
    return np.array([s, rng.uniform(-m, m), rng.uniform(-m, m)], np.float32)


NO_JITTER = np.array([1.0, 0.0, 0.0], np.float32)


def load_cache_index(cache_root, splits):
    return pd.concat([pd.read_csv("%s/%s/index.csv" % (cache_root, s)) for s in splits], ignore_index=True).set_index("clip_id")


class ClipDataset(Dataset):
    """One clip per index: x uint8 (L, 224, 224, 3) for RGB or uint16 viewed as int16 (L, 224, 224) for depth.

    source "cache" reads the crops written by prepare_video.py, and source "avi" decodes the video directly (geometry g0 or g1).
    """

    def __init__(self, df, cfg, train, cache=None):
        self.ids = df.clip_id.tolist()
        self.labels = df.label.values.astype(np.int64)
        self.geometry, self.modality, self.source = cfg["geometry"], cfg["modality"], cfg["source"]
        self.L, self.train, self.seed = int(cfg["L"]), bool(train), int(cfg["seed"])
        self.stats = np.zeros((len(df), len(STAT_NAMES)), np.float32)
        if self.source == "cache":
            ci = cache.loc[self.ids]
            self.paths, self.T = ci["path"].tolist(), ci["T"].values.astype(int)
            if self.modality == "depth":
                self.stats = ci[STAT_NAMES].values.astype(np.float32)
        else:
            self.paths, self.T = df.rgb_path.tolist(), df.rgb_frames.values.astype(int)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        i, epoch = key
        rng = clip_rng(self.seed, epoch, i)
        idx = uniform_segments(self.T[i], self.L, self.train, rng)
        if self.source == "cache":
            x = np.ascontiguousarray(np.load(self.paths[i], mmap_mode="r")[idx])
            if self.modality == "depth":
                x = x.view(np.int16)
        elif self.geometry == "g0":
            if self.train:
                oy, ox = int(rng.integers(0, H0 - SIZE + 1)), int(rng.integers(0, W0 - SIZE + 1))
            else:
                oy, ox = (H0 - SIZE) // 2, (W0 - SIZE) // 2
            x = np.stack([np.ascontiguousarray(f[oy:oy + SIZE, ox:ox + SIZE]) for f in decode_frames(self.paths[i], idx)])
        else:
            x = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in decode_frames(self.paths[i], idx)])
        jit = jitter_params(rng) if (self.train and self.geometry != "g0") else NO_JITTER
        return dict(x=torch.from_numpy(x), y=int(self.labels[i]), i=int(i), stats=torch.from_numpy(self.stats[i].copy()),
                    jit=torch.from_numpy(jit.copy()))


class PairedClipDataset(Dataset):
    """RGB and depth crops of the same frames, using one frame sampling and one jitter draw per clip."""

    def __init__(self, df, cfg, train, rgb_cache, depth_cache):
        self.ids = df.clip_id.tolist()
        self.labels = df.label.values.astype(np.int64)
        self.L, self.train, self.seed = int(cfg["L"]), bool(train), int(cfg["seed"])
        ri, di = rgb_cache.loc[self.ids], depth_cache.loc[self.ids]
        self.rpath, self.dpath = ri["path"].tolist(), di["path"].tolist()
        self.T = np.minimum(ri["T"].values.astype(int), di["T"].values.astype(int))
        self.stats = di[STAT_NAMES].values.astype(np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        i, epoch = key
        rng = clip_rng(self.seed, epoch, i)
        idx = uniform_segments(self.T[i], self.L, self.train, rng)
        xr = np.ascontiguousarray(np.load(self.rpath[i], mmap_mode="r")[idx])
        xd = np.ascontiguousarray(np.load(self.dpath[i], mmap_mode="r")[idx]).view(np.int16)
        jit = jitter_params(rng) if self.train else NO_JITTER
        return dict(x=torch.from_numpy(xr), xd=torch.from_numpy(xd), y=int(self.labels[i]), i=int(i),
                    stats=torch.from_numpy(self.stats[i].copy()), jit=torch.from_numpy(jit.copy()))


def _worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make_loader(ds, batch, workers, seed, train):
    sampler = EpochSampler(len(ds), seed, shuffle=train)
    kw = dict(batch_size=batch, sampler=sampler, num_workers=workers, drop_last=train, pin_memory=torch.cuda.is_available(),
              worker_init_fn=_worker_init)
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(ds, **kw), sampler


def _stat(stats, name):
    return stats[:, STAT_NAMES.index(name)].view(-1, 1, 1, 1)


def depth_map(name, d, stats, W=1000.0):
    """Converts raw depth (B, L, H, W) to (B, 1, L, H, W) in [0, 1], excluding 0 and 65535 sensor outliers.

    D0: min-max scaling over the sample, zeros included and 65535 outliers excluded, with invalid pixels set to 0.
    D1: the window z0 +/- W, with invalid and out-of-window pixels set to 1.
    DQ: D1 rounded to 8 bits.
    """
    d = d.float()
    valid = (d > 0) & (d < 65535.0)
    if name == "D0":
        mn, mx = _stat(stats, "min"), _stat(stats, "max")
        out = ((d - mn) / (mx - mn + 1e-6)).clamp(0.0, 1.0)
        return torch.where(valid, out, torch.zeros_like(out)).unsqueeze(1)
    z0 = _stat(stats, "z0")
    lo, hi = z0 - W, z0 + W
    inside = valid & (d >= lo) & (d <= hi)
    out = torch.where(inside, ((d - lo) / (hi - lo)).clamp(0.0, 1.0), torch.ones_like(d))
    if name == "DQ":
        out = torch.round(out * 255.0) / 255.0
    elif name != "D1":
        raise ValueError("unknown depth map %r: use 'D0', 'D1' or 'DQ'" % name)
    return out.unsqueeze(1)


def apply_jitter(x, jit):
    """Apply the same random scale and shift to every frame of a clip. x has shape (B, C, L, H, W) and jit has shape (B, 3) = (scale, tx, ty)."""
    B, C, L, H, W = x.shape
    theta = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = jit[:, 0]
    theta[:, 1, 1] = jit[:, 0]
    theta[:, 0, 2] = jit[:, 1]
    theta[:, 1, 2] = jit[:, 2]
    grid = F.affine_grid(theta, (B, C * L, H, W), align_corners=False)
    y = F.grid_sample(x.reshape(B, C * L, H, W), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return y.reshape(B, C, L, H, W)


def normalise(x, norm):
    if norm == "pm1":
        return x * 2.0 - 1.0
    m, s = NORMS[norm]
    m = torch.tensor(m, device=x.device, dtype=x.dtype).view(1, 3, 1, 1, 1)
    s = torch.tensor(s, device=x.device, dtype=x.dtype).view(1, 3, 1, 1, 1)
    return (x - m) / s


def raw_depth(t, device):
    return (t.to(device, non_blocking=True).to(torch.int32) & 0xFFFF).float()


def prep_batch(batch, cfg, device, train):
    """Turn a batch into the normalised model input (B, C, L, H, W)."""
    jit = batch["jit"].to(device)
    if cfg["modality"] == "rgbd":
        xr = batch["x"].to(device, non_blocking=True).permute(0, 4, 1, 2, 3).float().div_(255.0)
        xd = depth_map(cfg["value_map"], raw_depth(batch["xd"], device), batch["stats"].to(device), float(cfg["depth_w"]))
        if train:
            xr, xd = apply_jitter(xr, jit), apply_jitter(xd, jit)
        return torch.cat([normalise(xr, "pm1"), normalise(xd, "pm1")], dim=1)
    if cfg["modality"] == "rgb":
        x = batch["x"].to(device, non_blocking=True).permute(0, 4, 1, 2, 3).float().div_(255.0)
    else:
        x = depth_map(cfg["value_map"], raw_depth(batch["x"], device), batch["stats"].to(device), float(cfg["depth_w"]))
    if train and cfg["geometry"] != "g0":
        x = apply_jitter(x, jit)
    if x.shape[1] == 1 and cfg["model"] == "rescrnn":
        x = x.expand(-1, 3, -1, -1, -1)
    return normalise(x, cfg["norm"])
