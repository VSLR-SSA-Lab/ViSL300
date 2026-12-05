"""Report the parameters, the GMACs (fvcore, batch size 1) and the forward latency of a model at its training input shape.

    python profile_models.py --config configs/video/i3d_rgb_l64.yaml
    python profile_models.py --config configs/skeleton/hstgcn.yaml

Latency is measured on a CUDA GPU (without one, only the parameters and GMACs are reported), in eval mode with gradients off and
cudnn.benchmark on: 50 warm-up and 200 timed forward passes at batch sizes 1 and 8, with the GPU synchronised around each pass.
Video models run under fp16 autocast, as in training, and skeleton models in fp32.
"""
import argparse
import json
import time

import numpy as np
import torch

from vislbench.common import load_config


def build(cfg):
    if "model" in cfg and isinstance(cfg["model"], dict):
        from vislbench.skeleton import NUM_NODES
        from vislbench.skeleton_models import build as build_skel
        m = cfg["model"]
        return build_skel(m["name"], m["num_class"], **m.get("kwargs", {})), (3, int(cfg["data"]["L"]), NUM_NODES[cfg["data"]["layout"]], 1), False
    from vislbench.video_models import build as build_video
    channels = {"rgb": 3, "depth": 3 if cfg["model"] == "rescrnn" else 1, "rgbd": 4}[cfg["modality"]]
    return build_video(cfg), (channels, int(cfg["L"]), 224, 224), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="training config (.yaml) of the model to profile")
    ap.add_argument("--batches", default="1,8", help="comma-separated batch sizes for the latency measurement")
    a = ap.parse_args()
    model, shape, amp = build(load_config(a.config))
    model.eval()
    res = dict(config=a.config, params=int(sum(p.numel() for p in model.parameters())))
    from fvcore.nn import FlopCountAnalysis
    fca = FlopCountAnalysis(model, torch.randn(1, *shape))
    fca.unsupported_ops_warnings(False)
    res["gmacs"] = fca.total() / 1e9
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        model.to(dev)
        for b in (int(x) for x in a.batches.split(",")):
            x = torch.randn(b, *shape, device=dev)
            times = []
            with torch.no_grad():
                for k in range(250):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                        model(x)
                    torch.cuda.synchronize()
                    if k >= 50:
                        times.append((time.perf_counter() - t0) * 1000)
            res["ms_batch%d" % b] = float(np.mean(times))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
