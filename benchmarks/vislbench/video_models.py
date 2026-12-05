"""Video models. Each takes (B, C, L, H, W) and returns (B, n_classes)."""
import hashlib
import os
from pathlib import Path

import torch
import torch.nn as nn

from . import third_party  # noqa: F401
from i3d.pytorch_i3d import InceptionI3d
from rescrnn.ConvLSTM import ResCRNN

I3D_WEIGHTS = Path(__file__).resolve().parents[1] / "third_party" / "i3d" / "rgb_imagenet.pt"
CONV1 = "Conv3d_1a_7x7.conv3d.weight"
TRUNK = ("Conv3d_1a_7x7", "MaxPool3d_2a_3x3", "Conv3d_2b_1x1", "Conv3d_2c_3x3", "MaxPool3d_3a_3x3", "Mixed_3b", "Mixed_3c",
         "MaxPool3d_4a_3x3", "Mixed_4b", "Mixed_4c", "Mixed_4d", "Mixed_4e", "Mixed_4f")
TAIL = ("MaxPool3d_5a_2x2", "Mixed_5b", "Mixed_5c")
K400_FILES = {"mvit_v2_s_k400": ("mvit_v2_s-ae3be167.pth", "ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975"),
              "swin3d_t_k400": ("swin3d_t-7615ae03.pth", "7615ae035996b65eb38dad437ae533d2dfcd36f9f89d28c0f0fa7bfb8e6b3130")}


class I3DWrap(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).mean(dim=2)


def i3d_state(in_ch=3):
    """Kinetics-400 I3D weights. For one input channel the conv1 kernel is summed over the colour channels; for four, a mean channel is added."""
    sd = dict(torch.load(str(I3D_WEIGHTS), map_location="cpu", weights_only=True))
    w = sd[CONV1]
    if in_ch == 1:
        sd[CONV1] = w.sum(dim=1, keepdim=True)
    elif in_ch == 4:
        sd[CONV1] = torch.cat([w, w.mean(dim=1, keepdim=True)], dim=1)
    return sd


def build_i3d(n_classes, in_ch):
    net = InceptionI3d(400, in_channels=in_ch)
    net.load_state_dict(i3d_state(in_ch), strict=True)
    net.replace_logits(n_classes)
    return net


class I3DMid(nn.Module):
    """RGB and depth I3D streams, fused after Mixed_4f by a 1x1x1 convolution that starts out as the average of the two streams."""

    def __init__(self, n_classes):
        super().__init__()
        self.rgb = build_i3d(n_classes, 3)
        self.depth = InceptionI3d(400, in_channels=1)
        self.depth.load_state_dict(i3d_state(1), strict=True)
        for name in TAIL + ("logits",):
            del self.depth._modules[name]
        c = 832
        self.fuse = nn.Conv3d(2 * c, c, kernel_size=1, bias=True)
        with torch.no_grad():
            eye = torch.eye(c).view(c, c, 1, 1, 1)
            self.fuse.weight.zero_()
            self.fuse.weight[:, :c] = 0.5 * eye
            self.fuse.weight[:, c:] = 0.5 * eye
            self.fuse.bias.zero_()

    def forward(self, x):
        r, d = x[:, :3], x[:, 3:4]
        for name in TRUNK:
            r = self.rgb._modules[name](r)
            d = self.depth._modules[name](d)
        f = self.fuse(torch.cat([r, d], dim=1))
        for name in TAIL:
            f = self.rgb._modules[name](f)
        out = self.rgb.logits(self.rgb.dropout(self.rgb.avg_pool(f)))
        return out.squeeze(3).squeeze(3).mean(dim=2)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _k400_torchvision(name):
    """Kinetics-400 checkpoint from the torch hub cache. Download it once with torchvision, as described in the Setup section of benchmarks/README.md."""
    fname, sha = K400_FILES[name]
    hub = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints" / fname
    if _sha256(hub) != sha:
        raise RuntimeError("checkpoint %s is missing or checksum mismatch" % hub)
    return torch.load(str(hub), map_location="cpu", weights_only=True)


def _new_head(in_features, n_classes):
    h = nn.Linear(in_features, n_classes)
    nn.init.trunc_normal_(h.weight, std=0.02)
    nn.init.zeros_(h.bias)
    return h


def build(cfg, n_classes=300):
    name = cfg["model"]
    if name == "rescrnn":
        return ResCRNN(sample_size=224, sample_duration=int(cfg["L"]), num_classes=n_classes, lstm_hidden_size=512, lstm_num_layers=1,
                       arch="resnet18", attention=True)
    if name == "i3d_k400":
        return I3DWrap(build_i3d(n_classes, 1 if cfg["modality"] == "depth" else 3))
    if name == "i3d_rgbd_early":
        return I3DWrap(build_i3d(n_classes, 4))
    if name == "i3d_rgbd_mid":
        return I3DMid(n_classes)
    if name == "swin3d_t_k400":
        from torchvision.models.video import swin3d_t
        net = swin3d_t(weights=None)
        net.load_state_dict(_k400_torchvision(name), strict=True)
        net.head = _new_head(net.head.in_features, n_classes)
        return net
    if name == "mvit_v2_s_k400":
        from torchvision.models.video import mvit_v2_s
        net = mvit_v2_s(weights=None)
        net.load_state_dict(_k400_torchvision(name), strict=True)
        net.head[1] = _new_head(net.head[1].in_features, n_classes)
        return net
    raise ValueError("unknown model %r in the config" % name)
