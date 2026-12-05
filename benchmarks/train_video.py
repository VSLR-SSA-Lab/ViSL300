"""Train one video model and write its validation and test predictions.

    python train_video.py --config configs/video/i3d_rgb_l64.yaml --root /path/to/ViSL300_v1 --cache cache --out runs/i3d_rgb_l64_s1 --seed 1
    python train_video.py --config configs/video/cnnlstm_rgb_g3.yaml ... --fold 3      (k-fold cross-validation over the train and val persons)

The last-epoch weights are the result (final.pt). Validation accuracy is logged every epoch but never used to select a checkpoint.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from vislbench import release
from vislbench import video as V
from vislbench.common import load_config, save_atomic, seed_all, warmup_cosine
from vislbench.video_models import build


def make_sets(cfg, a):
    df = release.load_clips(a.root, cfg["modality"])
    tr, va = release.train_eval_sets(df, a.fold)
    release.check_disjoint(tr, va)
    sets = {"train": tr, "val": va}
    if a.fold is None:
        sets["test"] = release.split(df, "test")
    splits = ["train", "val", "test"]

    def cache(kind):
        return V.load_cache_index(os.path.join(a.cache, kind), splits)

    out = {}
    if cfg["modality"] == "rgbd":
        rc, dc = cache("rgb_g3"), cache("depth_g3")
        for k, d in sets.items():
            out[k] = V.PairedClipDataset(d, cfg, k == "train", rc, dc)
    else:
        c = cache("depth_g3" if cfg["modality"] == "depth" else "rgb_g3") if cfg["source"] == "cache" else None
        for k, d in sets.items():
            out[k] = V.ClipDataset(d, cfg, k == "train", c)
    return sets, out


def param_groups(model, wd):
    """Weight decay is applied only to weights with two or more dimensions; BatchNorm parameters, biases and 1-D parameters get none."""
    bn, decay, zero = [], [], []
    for name, m in model.named_modules():
        is_bn = isinstance(m, nn.modules.batchnorm._NormBase)
        for p in m.parameters(recurse=False):
            if not p.requires_grad:
                continue
            if is_bn:
                bn.append(p)
            elif len(p.shape) == 1 or name.endswith(".bias"):
                zero.append(p)
            else:
                decay.append(p)
    groups = [{"params": bn, "weight_decay": 0.0}, {"params": decay, "weight_decay": wd}, {"params": zero, "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def make_optimizer(model, cfg):
    o, lr, wd = cfg["optimizer"], float(cfg["lr"]), float(cfg["weight_decay"])
    if o == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=float(cfg["momentum"]), weight_decay=wd)
        return opt, torch.optim.lr_scheduler.MultiStepLR(opt, milestones=cfg["milestones"], gamma=float(cfg["gamma"]))
    if o == "adamw":
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd, betas=(0.9, 0.999)), None
    if o == "adamw_no_decay_1d":
        return torch.optim.AdamW(param_groups(model, wd), lr=lr, eps=1e-8, betas=(0.9, 0.999), weight_decay=wd), None
    raise ValueError("unknown optimizer %r in the config: use 'sgd', 'adamw' or 'adamw_no_decay_1d'" % o)


def train_step(model, opt, scaler, x, y, cfg, amp, device):
    """One optimiser step on the batch, with gradients accumulated over micro-batches of cfg['micro_batch'] clips."""
    B = int(x.shape[0])
    micro = int(cfg.get("micro_batch") or B)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for s in range(0, B, micro):
        xs, ys = x[s:s + micro], y[s:s + micro]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(xs)
        loss = F.cross_entropy(out.float(), ys)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        w = len(ys) / float(B)
        scaler.scale(loss * w).backward()
        total += float(loss) * w
    if cfg.get("clip_norm"):
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), float(cfg["clip_norm"]))
    scaler.step(opt)
    scaler.update()
    return total


@torch.no_grad()
def predict(model, loader, cfg, device, amp):
    model.eval()
    logits, idx = [], []
    for batch in loader:
        x = V.prep_batch(batch, cfg, device, train=False)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits.append(model(x).float().cpu().numpy())
        idx.append(batch["i"].numpy())
    logits, idx = np.concatenate(logits), np.concatenate(idx)
    return logits[np.argsort(idx)]


def save_predictions(path, df, logits):
    np.savez_compressed(path, clip_id=df.clip_id.values.astype(str), label=df.label.values, person_id=df.person_id.values.astype(str),
                        logits=logits.astype(np.float32))


def rng_state():
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", required=True, help="release folder that contains metadata/ and official/")
    ap.add_argument("--cache", default="cache", help="cache folder written by prepare_video.py (not needed by the g0 and g1 variants)")
    ap.add_argument("--out", required=True, help="output folder (created if missing); an existing last.pt in it is resumed")
    ap.add_argument("--seed", type=int, default=None, help="random seed (overrides the config)")
    ap.add_argument("--fold", type=int, default=None, help="run k-fold cross-validation: hold out this fold of splits/kfold_v1.csv and leave the test split unused")
    ap.add_argument("--workers", type=int, default=None, help="number of data-loading workers (overrides the config)")
    ap.add_argument("--no-amp", action="store_true", help="turn off fp16 autocast (mixed precision)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.workers is not None:
        cfg["workers"] = a.workers
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, fold=a.fold), indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    seed, E = int(cfg["seed"]), int(cfg["epochs"])

    seed_all(seed)
    torch.backends.cudnn.benchmark = True
    sets, ds = make_sets(cfg, a)
    ld_tr, s_tr = V.make_loader(ds["train"], int(cfg["batch"]), int(cfg["workers"]), seed, train=True)
    ld_ev = {k: V.make_loader(ds[k], int(cfg["eval_batch"]), int(cfg["workers"]), seed, train=False)[0] for k in ds if k != "train"}
    spe = len(ld_tr)
    print("train: %d clips, val: %d clips, %d steps per epoch" % (len(ds["train"]), len(ds["val"]), spe), flush=True)

    seed_all(seed)
    model = build(cfg).to(device)
    opt, sched = make_optimizer(model, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start, gstep, hist = 0, 0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None:
            sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        start, gstep, hist = ck["epoch"], ck["gstep"], ck["hist"]
        print("resumed from last.pt after epoch %d" % start, flush=True)

    for epoch in range(start, E):
        t0 = time.time()
        s_tr.set_epoch(epoch)
        model.train()
        losses = []
        for batch in ld_tr:
            if cfg["schedule"] == "warmup_cosine":
                lr = warmup_cosine(gstep, spe, E, int(cfg["warmup_epochs"]), float(cfg["lr"]), float(cfg["lr_warmup_start"]), float(cfg["lr_end"]))
                for g in opt.param_groups:
                    g["lr"] = lr
            x = V.prep_batch(batch, cfg, device, train=True)
            losses.append(train_step(model, opt, scaler, x, batch["y"].to(device), cfg, amp, device))
            gstep += 1
        if sched is not None:
            sched.step()
        lv = predict(model, ld_ev["val"], cfg, device, amp)
        yv = sets["val"].label.values
        row = dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), val_loss=float(F.cross_entropy(torch.from_numpy(lv), torch.from_numpy(yv))),
                   val_top1=float((lv.argmax(1) == yv).mean()), lr=opt.param_groups[0]["lr"], minutes=(time.time() - t0) / 60)
        hist.append(row)
        print(json.dumps(row), flush=True)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict() if sched else None,
                         scaler=scaler.state_dict(), epoch=epoch + 1, gstep=gstep, hist=hist, rng=rng_state()), out / "last.pt")

    save_atomic(model.state_dict(), out / "final.pt")
    for k, loader in ld_ev.items():
        save_predictions(out / ("%s_logits.npz" % k), sets[k], predict(model, loader, cfg, device, amp))
    print("finished: final.pt and the predictions are in %s" % out, flush=True)


if __name__ == "__main__":
    main()
