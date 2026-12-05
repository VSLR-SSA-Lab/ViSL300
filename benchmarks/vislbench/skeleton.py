"""Skeleton inputs: joint layouts, graphs and the clip dataset.

The 75 joints are the MediaPipe Holistic pose landmarks 0 to 32, the left hand (33 to 53) and the right hand (54 to 74).
"""
from collections import deque

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import clip_rng, uniform_segments

NUM_NODE = 75
POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]
HAND_EDGES = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8),
              (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20)]
EDGES = POSE_EDGES + [(i + 33, j + 33) for i, j in HAND_EDGES] + [(i + 54, j + 54) for i, j in HAND_EDGES] + [(15, 33), (16, 54)]


def _adjacency(edges, n):
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def bfs_parent(edges, n, roots):
    adj = _adjacency(edges, n)
    parent, seen = list(range(n)), [False] * n
    q = deque(roots)
    for r in roots:
        seen[r] = True
    while q:
        u = q.popleft()
        for w in adj[u]:
            if not seen[w]:
                seen[w] = True
                parent[w] = u
                q.append(w)
    return np.array(parent, dtype=np.int64)


def component_roots(edges, n):
    adj, seen, roots = _adjacency(edges, n), [False] * n, []
    for s in range(n):
        if seen[s]:
            continue
        roots.append(s)
        seen[s] = True
        stack = [s]
        while stack:
            for w in adj[stack.pop()]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
    return roots


def directed_links(edges, n, root=0):
    """Inward/outward links: BFS tree edges child -> parent, every other edge in both directions."""
    parent = bfs_parent(edges, n, [root])
    inward, outward, tree = [], [], set()
    for child in range(n):
        if parent[child] != child:
            inward.append((child, int(parent[child])))
            outward.append((int(parent[child]), child))
            tree |= {(child, int(parent[child])), (int(parent[child]), child)}
    for i, j in edges:
        if (i, j) not in tree:
            inward.append((i, j))
            outward.append((j, i))
    return inward, outward


def edge2mat(link, n):
    A = np.zeros((n, n))
    for i, j in link:
        A[j, i] = 1.0
    return A


def normalize_digraph(A):
    d = A.sum(0)
    Dn = np.zeros_like(A)
    for i in range(A.shape[0]):
        if d[i] > 0:
            Dn[i, i] = d[i] ** (-1)
    return A @ Dn


def spatial_adjacency(n, inward, outward):
    return np.stack((edge2mat([(i, i) for i in range(n)], n), normalize_digraph(edge2mat(inward, n)), normalize_digraph(edge2mat(outward, n))))


INWARD75, OUTWARD75 = directed_links(EDGES, NUM_NODE)
BONE_PARENT_75 = bfs_parent(EDGES, NUM_NODE, component_roots(EDGES, NUM_NODE))


class SpatialGraph:
    """Graph class with the Graph(labeling_mode='spatial') interface that CTR-GCN and 2s-AGCN expect."""

    def __init__(self, labeling_mode="spatial"):
        self.num_node = NUM_NODE
        self.A = spatial_adjacency(NUM_NODE, INWARD75, OUTWARD75)


class AdjMatrixGraph:
    """Graph class with the interface that MS-G3D expects."""

    def __init__(self, *args, **kwargs):
        self.num_nodes = NUM_NODE
        A = np.zeros((NUM_NODE, NUM_NODE), dtype=np.float32)
        for i, j in EDGES:
            A[i, j] = A[j, i] = 1.0
        self.A_binary = A
        self.A_binary_with_I = A + np.eye(NUM_NODE, dtype=np.float32)


HAND10 = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]
SL27_INDEX = [0, 11, 12, 13, 14, 15, 16] + [33 + k for k in HAND10] + [54 + k for k in HAND10]
SL27_INWARD = [(i - 5, j - 5) for i, j in [(5, 6), (5, 7), (6, 8), (8, 10), (7, 9), (9, 11),
                                           (12, 13), (12, 14), (12, 16), (12, 18), (12, 20), (14, 15), (16, 17), (18, 19), (20, 21),
                                           (22, 23), (22, 24), (22, 26), (22, 28), (22, 30), (24, 25), (26, 27), (28, 29), (30, 31),
                                           (10, 12), (11, 22)]]
SL27_PARENT = np.full(27, -1, dtype=np.int64)
for _a, _b in SL27_INWARD:
    SL27_PARENT[_b] = _a


class SL27Graph:
    def __init__(self, labeling_mode="spatial"):
        self.num_node = 27
        self.A = spatial_adjacency(27, SL27_INWARD, [(j, i) for i, j in SL27_INWARD])


SPOTER_BODY = [0, None, 5, 2, 8, 7, 12, 11, 14, 13, 16, 15]


def spoter54(x):
    """The 54 SPOTER joints: nose, neck (mean of the two shoulders), eyes, ears, shoulders, elbows, wrists, then both hands."""
    out = np.zeros((x.shape[0], 54, 3), dtype=x.dtype)
    for k, j in enumerate(SPOTER_BODY):
        if j is not None:
            out[:, k] = x[:, j]
    both = valid_mask(x[:, [11, 12]]).all(1)
    out[:, 1] = np.where(both[:, None], (x[:, 11] + x[:, 12]) / 2.0, 0.0).astype(x.dtype)
    out[:, 12:] = x[:, 33:75]
    return out


LAYOUTS = {"mp75": lambda x: x, "sl27": lambda x: x[:, SL27_INDEX], "spoter54": spoter54}
NUM_NODES = {"mp75": 75, "sl27": 27, "spoter54": 54}


DEFAULT_COORD_CLIP = (-2.0, 2.0)


def load_skeleton(path, coord_clip=DEFAULT_COORD_CLIP):
    """Load a skeleton .npz as a float32 array (T, 75, 3) of x, y and z.

    NaN becomes 0, infinity becomes 1 (-1 for negative infinity), and coordinates are clipped to coord_clip
    (default [-2.0, 2.0]). Pass coord_clip=None to disable clipping.
    """
    with np.load(path) as d:
        x = np.concatenate([d["pose"][..., :3], d["left_hand"][..., :3], d["right_hand"][..., :3]], axis=1).astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    if coord_clip is not None:
        lo, hi = float(coord_clip[0]), float(coord_clip[1])
        if lo >= hi:
            raise ValueError(f"coord_clip lower bound must be < upper bound, got {coord_clip!r}")
        np.clip(x, lo, hi, out=x)
    return x


def valid_mask(x):
    return np.abs(x).sum(-1) > 0


def centre_on_nose(x, valid):
    nv = valid[:, 0]
    if not nv.any():
        return x
    c = x[nv, 0, :2].mean(0)
    x = x.copy()
    x[..., :2] = np.where(valid[..., None], x[..., :2] - c, 0.0)
    return x


def augment(x, rng, scale_p=0.3, rot_p=0.3, rot_deg=15.0, shift_p=0.3, shift_max=5):
    """Random scale (0.9 to 1.1), in-plane rotation and temporal shift, each applied with its own probability; the shift is filled with zeros."""
    x = x.copy()
    if rng.random() < scale_p:
        x *= np.float32(rng.uniform(0.9, 1.1))
    if rng.random() < rot_p:
        a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
        c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
        x0, y0 = x[..., 0].copy(), x[..., 1].copy()
        x[..., 0] = x0 * c - y0 * s
        x[..., 1] = x0 * s + y0 * c
    if rng.random() < shift_p:
        sh = int(rng.integers(-shift_max, shift_max + 1))
        if sh > 0:
            x[sh:] = x[:-sh].copy()
            x[:sh] = 0
        elif sh < 0:
            x[:sh] = x[-sh:].copy()
            x[sh:] = 0
    return x


def bones(x, valid, layout):
    """Bone is the joint minus its parent joint, and zero where either is missing. In the sl27 layout the root keeps its own joint."""
    V = x.shape[1]
    if layout == "mp75":
        par, keep = BONE_PARENT_75, np.zeros(V, bool)
        has = par != np.arange(V)
    elif layout == "sl27":
        par = SL27_PARENT
        has = par >= 0
        keep = ~has
    else:
        raise ValueError("bone streams are not defined for layout %s; use mp75 or sl27" % layout)
    bone, bv = np.zeros_like(x), np.zeros_like(valid)
    idx = np.where(has)[0]
    ok = valid[:, idx] & valid[:, par[idx]]
    bone[:, idx] = (x[:, idx] - x[:, par[idx]]) * ok[..., None]
    bv[:, idx] = ok
    bone[:, keep], bv[:, keep] = x[:, keep], valid[:, keep]
    return bone, bv


def motion(a, valid):
    m = np.zeros_like(a)
    ok = valid[1:] & valid[:-1]
    m[:-1] = (a[1:] - a[:-1]) * ok[..., None]
    return m


def make_stream(x, valid, stream, layout):
    if stream == "joint":
        return x
    if stream == "joint_motion":
        return motion(x, valid)
    b, bv = bones(x, valid, layout)
    if stream == "bone":
        return b
    if stream == "bone_motion":
        return motion(b, bv)
    raise ValueError("unknown stream %r in the config: use 'joint', 'bone', 'joint_motion' or 'bone_motion'" % stream)


class SkeletonClips(Dataset):
    """Returns (float32 (3, L, V, 1), label). Call set_epoch(e) before each training epoch."""

    def __init__(self, df, data_cfg, train, seed):
        self.paths = df.skeleton_path.tolist()
        self.labels = df.label.values.astype(np.int64)
        self.stream, self.layout, self.L = data_cfg["stream"], data_cfg["layout"], int(data_cfg["L"])
        self.aug = bool(data_cfg.get("aug", True)) and train
        self.aug_args = dict(data_cfg.get("aug_args") or {})
        self.centre = bool(data_cfg.get("centre_nose", False))
        cc = data_cfg.get("coord_clip", DEFAULT_COORD_CLIP)
        if cc is not None:
            if len(cc) != 2 or float(cc[0]) >= float(cc[1]):
                raise ValueError(f"data.coord_clip must be [lo, hi] with lo < hi or null, got {cc!r}")
            cc = (float(cc[0]), float(cc[1]))
        self.coord_clip = cc
        self.train, self.seed, self.epoch = bool(train), int(seed), 0

    def set_epoch(self, e):
        self.epoch = int(e)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rng = clip_rng(self.seed, self.epoch, i)
        x = load_skeleton(self.paths[i], coord_clip=self.coord_clip)
        if x.shape[0] == 0:
            x = np.zeros((1, NUM_NODE, 3), dtype=np.float32)
        x = LAYOUTS[self.layout](x[uniform_segments(x.shape[0], self.L, self.train, rng)])
        valid = valid_mask(x)
        if self.centre:
            x = centre_on_nose(x, valid)
        if self.aug:
            x = augment(x, rng, **self.aug_args)
            valid = valid_mask(x)
        s = make_stream(x, valid, self.stream, self.layout)
        return torch.from_numpy(np.ascontiguousarray(s.transpose(2, 0, 1))[..., None]), int(self.labels[i])
