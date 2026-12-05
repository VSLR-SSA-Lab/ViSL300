"""Frame sampling, seeding and the learning-rate schedule shared by all models."""
import math
import os
import random

import numpy as np
import torch
import yaml
from torch.utils.data import Sampler


def uniform_segments(T, L, train, rng=None):
    """L frame indices for a clip of T frames, one from each of L equal segments.

    Training takes a random frame of each segment and evaluation takes its middle frame. Clips shorter than L repeat frames.
    """
    T = int(T)
    if T < L:
        return np.floor(np.linspace(0, max(T - 1, 0), L)).astype(np.int64)
    i = np.arange(L, dtype=np.int64)
    lo = (i * T + L - 1) // L
    hi = np.maximum(((i + 1) * T + L - 1) // L - 1, lo)
    if train:
        idx = lo + np.floor(rng.random(L) * (hi - lo + 1)).astype(np.int64)
    else:
        idx = (lo + hi) // 2
    return np.minimum(idx, T - 1)


def clip_rng(seed, epoch, i):
    return np.random.default_rng([int(seed), int(epoch), int(i)])


class EpochSampler(Sampler):
    """Yields (index, epoch) so that persistent workers know the current epoch. The order depends only on the seed and the epoch."""

    def __init__(self, n, seed, shuffle):
        self.n, self.seed, self.shuffle, self.epoch = int(n), int(seed), bool(shuffle), 0

    def set_epoch(self, e):
        self.epoch = int(e)

    def __iter__(self):
        order = np.random.default_rng([self.seed, 1000003, self.epoch]).permutation(self.n) if self.shuffle else np.arange(self.n)
        for i in order:
            yield (int(i), self.epoch)

    def __len__(self):
        return self.n


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def warmup_cosine(step, steps_per_epoch, epochs, warmup_epochs, base, start, end):
    """Linear warm-up from `start` to `base` over the warm-up epochs, then cosine decay to `end`. The step counts optimiser steps."""
    warm = max(1, warmup_epochs * steps_per_epoch)
    if step < warm:
        return start + (base - start) * step / warm
    p = (step - warm) / max(1, epochs * steps_per_epoch - warm)
    return end + 0.5 * (base - end) * (1.0 + math.cos(math.pi * min(p, 1.0)))


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
