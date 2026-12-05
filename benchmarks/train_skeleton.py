"""Train one skeleton model and write its validation and test predictions.

    python train_skeleton.py --config configs/skeleton/hstgcn.yaml --root /path/to/ViSL300_v1 --out runs/hstgcn_s1 --seed 1
    python train_skeleton.py --config configs/skeleton/hstgcn.yaml ... --fold 3      (k-fold cross-validation over the train and val persons)

The last-epoch weights are the result (final.pt). Validation accuracy is logged every epoch but never used to select a checkpoint.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from vislbench import release
from vislbench.common import load_config, save_atomic, seed_all
from vislbench.skeleton import SkeletonClips
from vislbench.skeleton_models import LAYOUT, build


def lr_at(epoch, tr):
    """Per-epoch schedule: linear warm-up, then cosine decay to min_lr."""
    base, mn, wu, E = tr["lr"], tr["min_lr"], tr["warmup_epochs"], tr["epochs"]
    if epoch < wu:
        return base * (epoch + 1) / max(wu, 1)
    return mn + (base - mn) * 0.5 * (1.0 + math.cos(math.pi * (epoch - wu) / max(E - wu, 1)))


def epoch_hooks(model, tr, epoch):
    """SL-GCN only: the DropGraph keep probability decays over the first 100 epochs, and the decoupled adjacency stays frozen for the first freeze_decoupleA_epochs epochs."""
    if "keep_rate" in tr:
        kr = tr["keep_rate"]
        model.keep_prob = (1.0 - (1.0 - kr) / 100.0 * epoch) if epoch < 100 else kr
    k = tr.get("freeze_decoupleA_epochs", 0)
    for n, p in model.named_parameters():
        if k and "DecoupleA" in n:
            p.requires_grad = epoch >= k


def make_loader(ds, bs, shuffle, workers, drop_last, gen=None):
    kw = dict(batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=drop_last, pin_memory=torch.cuda.is_available(), generator=gen)
    if workers > 0:
        kw["prefetch_factor"] = 4
    return torch.utils.data.DataLoader(ds, **kw)


def train_epoch(model, loader, opt, crit, micro, clip, device):
    """One optimiser step per batch, with gradients accumulated over micro-batches (each micro-batch loss is weighted by its share of the batch)."""
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        N = y.numel()
        opt.zero_grad(set_to_none=True)
        for xc, yc in zip(x.split(micro), y.split(micro)):
            loss = crit(model(xc).float(), yc)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            (loss * (yc.numel() / N)).backward()
            total += loss.item() * yc.numel()
        if clip:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        n += N
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, micro, device):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        out.append(torch.cat([model(xc).float() for xc in x.split(micro)]).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", required=True, help="release folder that contains metadata/ and official/")
    ap.add_argument("--out", required=True, help="output folder (created if missing); an existing last.pt in it is resumed")
    ap.add_argument("--seed", type=int, default=None, help="random seed (overrides the config)")
    ap.add_argument("--fold", type=int, default=None, help="run k-fold cross-validation: hold out this fold of splits/kfold_v1.csv and leave the test split unused")
    ap.add_argument("--workers", type=int, default=None, help="number of data-loading workers (overrides the config)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tr_cfg, d_cfg, m_cfg = cfg["train"], cfg["data"], cfg["model"]
    if a.seed is not None:
        tr_cfg["seed"] = a.seed
    if a.workers is not None:
        d_cfg["workers"] = a.workers
    assert d_cfg["layout"] == LAYOUT[m_cfg["name"]], "data.layout %r does not match model %r" % (d_cfg["layout"], m_cfg["name"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, fold=a.fold), indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed, bs, E, workers = int(tr_cfg["seed"]), int(tr_cfg["batch_size"]), int(tr_cfg["epochs"]), int(d_cfg["workers"])
    micro = min(int(tr_cfg["micro_batch"]), bs)

    seed_all(seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    df = release.load_clips(a.root, "skeleton")
    tr, va = release.train_eval_sets(df, a.fold)
    release.check_disjoint(tr, va)
    sets = {"train": tr, "val": va}
    if a.fold is None:
        sets["test"] = release.split(df, "test")
    ds = {k: SkeletonClips(d, d_cfg, k == "train", seed) for k, d in sets.items()}
    ld_ev = {k: make_loader(ds[k], bs, False, workers, False) for k in ds if k != "train"}
    model = build(m_cfg["name"], m_cfg["num_class"], **m_cfg.get("kwargs", {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"], betas=tuple(tr_cfg["betas"]))
    crit = nn.CrossEntropyLoss(label_smoothing=tr_cfg.get("label_smoothing", 0.0))
    start, hist = 0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, hist = ck["epoch"], ck["history"]
        print("resumed from last.pt after epoch %d" % start, flush=True)
    print("train: %d clips, val: %d clips, batch size %d = %d micro-batches of %d" % (len(tr), len(va), bs, bs // micro, micro), flush=True)

    for epoch in range(start, E):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(epoch, tr_cfg)
        epoch_hooks(model, tr_cfg, epoch)
        ds["train"].set_epoch(epoch)
        gen = torch.Generator().manual_seed(seed * 100003 + epoch)
        loss = train_epoch(model, make_loader(ds["train"], bs, True, workers, True, gen), opt, crit, micro, tr_cfg["grad_clip"], device)
        lv = predict(model, ld_ev["val"], micro, device)
        row = dict(epoch=epoch + 1, lr=opt.param_groups[0]["lr"], train_loss=loss, val_top1=float((lv.argmax(1) == va.label.values).mean()),
                   minutes=(time.time() - t0) / 60)
        hist.append(row)
        print(json.dumps(row), flush=True)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "history": hist}, out / "last.pt")

    save_atomic({"model": model.state_dict()}, out / "final.pt")
    for k, loader in ld_ev.items():
        d = sets[k]
        np.savez_compressed(out / ("%s_logits.npz" % k), clip_id=d.clip_id.values.astype(str), label=d.label.values,
                            person_id=d.person_id.values.astype(str), logits=predict(model, loader, micro, device).astype(np.float32))
    print("finished: final.pt and the predictions are in %s" % out, flush=True)


if __name__ == "__main__":
    main()
