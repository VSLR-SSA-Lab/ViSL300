"""Hierarchical ST-GCN: spatial, intermediate and global stages of ST-GCN blocks on the MediaPipe-75 graph."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .skeleton import EDGES, NUM_NODE, normalize_digraph


def hop_distance(n, edges, max_hop=1):
    A = np.zeros((n, n))
    for i, j in edges:
        A[j, i] = 1
        A[i, j] = 1
    hop = np.zeros((n, n)) + np.inf
    arrive = np.stack([np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]) > 0
    for d in range(max_hop, -1, -1):
        hop[arrive[d]] = d
    return hop


def spatial_partition(n=NUM_NODE, center=0, max_hop=1):
    """ST-GCN spatial partition of the MediaPipe-75 graph into three subsets: the root, nodes closer to the centre and nodes farther from it."""
    edges = [(i, i) for i in range(n)] + EDGES
    hop = hop_distance(n, edges, max_hop)
    adjacency = np.zeros((n, n))
    for h in range(max_hop + 1):
        adjacency[hop == h] = 1
    norm = normalize_digraph(adjacency)
    A = []
    for h in range(max_hop + 1):
        root, close, far = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if hop[j, i] == h:
                    if hop[j, center] == hop[i, center]:
                        root[j, i] = norm[j, i]
                    elif hop[j, center] > hop[i, center]:
                        close[j, i] = norm[j, i]
                    else:
                        far[j, i] = norm[j, i]
        if h == 0:
            A.append(root)
        else:
            A.append(root + close)
            A.append(far)
    return np.stack(A)


class ConvTemporalGraphical(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(1, 1))

    def forward(self, x, A):
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        return torch.einsum("nkctv,kvw->nctw", (x, A)).contiguous(), A


class st_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0, residual=True):
        super().__init__()
        padding = ((kernel_size[0] - 1) // 2, 0)
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size[1])
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (kernel_size[0], 1), (stride, 1), padding),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)), nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x)
        x, A = self.gcn(x, A)
        return self.relu(self.tcn(x) + res), A


class HierarchicalSTGCN(nn.Module):
    """Takes an input of shape (N, T, V, C) and returns {'logits': tensor of shape (N, num_classes)}."""

    def __init__(self, num_classes, in_channels=3, hidden_dim=128, num_nodes=NUM_NODE, num_blocks_per_level=2, dropout=0.3):
        super().__init__()
        A_spatial = torch.tensor(spatial_partition(num_nodes), dtype=torch.float32)
        self.register_buffer("A_spatial", A_spatial)
        A_fc = torch.tensor(np.ones((1, num_nodes, num_nodes)) / num_nodes, dtype=torch.float32)
        self.register_buffer("A_global", A_fc)
        ks_spatial, ks_global = (9, A_spatial.size(0)), (9, A_fc.size(0))
        self.data_bn = nn.BatchNorm1d(in_channels * num_nodes)

        def stage(c_in, c_out, ks, stride, first_residual=True):
            mods = [st_gcn(c_in, c_out, ks, stride, dropout=dropout if first_residual else 0, residual=first_residual)]
            mods += [st_gcn(c_out, c_out, ks, 1, dropout=dropout) for _ in range(num_blocks_per_level - 1)]
            return nn.ModuleList(mods)

        self.st_gcn_spatial = stage(in_channels, hidden_dim, ks_spatial, 1, first_residual=False)
        self.st_gcn_inter = stage(hidden_dim, hidden_dim * 2, ks_spatial, 2)
        self.st_gcn_global = stage(hidden_dim * 2, hidden_dim * 4, ks_global, 2)
        self.edge_importance_spatial = nn.ParameterList([nn.Parameter(torch.ones(A_spatial.size())) for _ in self.st_gcn_spatial])
        self.edge_importance_inter = nn.ParameterList([nn.Parameter(torch.ones(A_spatial.size())) for _ in self.st_gcn_inter])
        self.edge_importance_global = nn.ParameterList([nn.Parameter(torch.ones(A_fc.size())) for _ in self.st_gcn_global])
        self.fcn = nn.Conv2d(hidden_dim * 4, num_classes, kernel_size=1)

    def forward(self, x):
        N, T, V, C = x.size()
        x = x.permute(0, 2, 3, 1).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()
        for gcn, imp in zip(self.st_gcn_spatial, self.edge_importance_spatial):
            x, _ = gcn(x, self.A_spatial * imp)
        for gcn, imp in zip(self.st_gcn_inter, self.edge_importance_inter):
            x, _ = gcn(x, self.A_spatial * imp)
        for gcn, imp in zip(self.st_gcn_global, self.edge_importance_global):
            x, _ = gcn(x, self.A_global * imp)
        x = F.avg_pool2d(x, x.size()[2:])
        return {"logits": self.fcn(x).view(N, -1)}
