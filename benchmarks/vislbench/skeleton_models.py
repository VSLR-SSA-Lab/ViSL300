"""Skeleton models. Each takes (N, 3, T, V, 1) and returns (N, num_class)."""
import torch.nn as nn

from . import third_party  # noqa: F401
from . import skeleton as S
from .hstgcn import HierarchicalSTGCN
from agcn.agcn import Model as AGCN
from ctrgcn.ctrgcn import Model as CTRGCN
from msg3d.msg3d import Model as MSG3D
from slgcn.decouple_gcn_attn import Model as SLGCN
from spoter.spoter_model import SPOTER

LAYOUT = {"hstgcn": "mp75", "ctrgcn": "mp75", "msg3d": "mp75", "agcn": "mp75", "slgcn": "sl27", "spoter": "spoter54"}


class HSTGCNWrap(nn.Module):
    def __init__(self, num_class):
        super().__init__()
        self.net = HierarchicalSTGCN(num_class, in_channels=3, hidden_dim=128, num_blocks_per_level=2, dropout=0.3)

    def forward(self, x):
        return self.net(x[..., 0].permute(0, 2, 3, 1).contiguous())["logits"]


class SLGCNWrap(nn.Module):
    """The training script updates keep_prob (the DropGraph keep probability) every epoch."""

    def __init__(self, num_class, groups=16, block_size=17):
        super().__init__()
        self.net = SLGCN(num_class=num_class, num_point=27, num_person=1, groups=groups, block_size=block_size, graph=S.SL27Graph,
                         graph_args={"labeling_mode": "spatial"}, in_channels=3)
        self.keep_prob = 0.9

    def forward(self, x):
        return self.net(x, self.keep_prob)


class SPOTERWrap(nn.Module):
    """One token per frame: the 54 joints with (x, y, z) each, flattened joint by joint."""

    def __init__(self, num_class):
        super().__init__()
        self.net = SPOTER(num_class, hidden_dim=162)

    def forward(self, x):
        n, c, t, v, _ = x.shape
        return self.net(x[..., 0].permute(0, 2, 3, 1).reshape(n, t, v * c))


def build(name, num_class, **kw):
    graph = dict(graph=S.SpatialGraph, graph_args={"labeling_mode": "spatial"})
    if name == "hstgcn":
        return HSTGCNWrap(num_class)
    if name == "ctrgcn":
        return CTRGCN(num_class=num_class, num_point=75, num_person=1, in_channels=3, drop_out=0, adaptive=True, **graph)
    if name == "agcn":
        return AGCN(num_class=num_class, num_point=75, num_person=1, in_channels=3, **graph)
    if name == "msg3d":
        return MSG3D(num_class=num_class, num_point=75, num_person=1, num_gcn_scales=13, num_g3d_scales=6, graph=S.AdjMatrixGraph,
                     in_channels=3)
    if name == "slgcn":
        return SLGCNWrap(num_class, **kw)
    if name == "spoter":
        return SPOTERWrap(num_class)
    raise ValueError("unknown skeleton model %r: use 'hstgcn', 'ctrgcn', 'agcn', 'msg3d', 'slgcn' or 'spoter'" % name)
