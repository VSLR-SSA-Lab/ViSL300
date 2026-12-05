"""Score fusion of trained models. Every input and output is a predictions .npz file with the arrays clip_id, label, person_id and logits.

Stream fusion with fixed weights (run it once per split):
    python fuse.py streams --rule slgcn --inputs joint=runs/slgcn_joint/test_logits.npz bone=runs/slgcn_bone/test_logits.npz
        joint_motion=runs/slgcn_joint_motion/test_logits.npz bone_motion=runs/slgcn_bone_motion/test_logits.npz --out slgcn_test.npz
    python fuse.py streams --rule agcn --inputs joint=runs/agcn_joint/test_logits.npz bone=runs/agcn_bone/test_logits.npz --out agcn_test.npz
Late fusion of modalities (nine rules, every subset of two or more members); parameters are fitted on the validation predictions
and applied to the test predictions:
    python fuse.py late --member rgb=runs/i3d_rgb_l64_s1 depth=runs/i3d_depth_l64_s1 skel=runs/hstgcn_s1 --out fusion/late
Confidence-gated mixture (RMA-MoE): use the skeleton prediction when its softmax confidence reaches tau, otherwise a weighted sum of the logits:
    python fuse.py rmamoe --member skel=runs/hstgcn_s1 rgb=runs/swin3d_t_s1 depth=runs/i3d_depth_l64_s1 --out fusion/rmamoe
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

EPS = 1e-12
ROLES = ("rgb", "depth", "skel")
STREAM_RULES = {
    "slgcn": (["joint", "bone", "joint_motion", "bone_motion"], [1.0, 0.9, 0.5, 0.5], "logits"),
    "agcn": (["joint", "bone"], [1.0, 1.0], "softmax"),
    "agcn_raw": (["joint", "bone"], [1.0, 1.0], "logits"),
}
T_GRID = [round(0.5 + 0.1 * i, 1) for i in range(46)]
STEP = 20
TAUS = [0.80, 0.85, 0.90, 0.92, 0.95]
WGRID = [(0.60, 0.24, 0.16), (0.55, 0.27, 0.18), (0.65, 0.21, 0.14), (0.50, 0.30, 0.20), (0.70, 0.18, 0.12)]


def softmax(z, T=1.0):
    z = np.asarray(z, np.float64) / T
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load(path):
    z = np.load(path)
    return dict(clip_id=z["clip_id"].astype(str), label=z["label"].astype(np.int64), person_id=z["person_id"].astype(str),
                logits=z["logits"].astype(np.float64))


def save(path, ref, scores):
    np.savez_compressed(path, clip_id=ref["clip_id"], label=ref["label"], person_id=ref["person_id"], logits=np.asarray(scores, np.float64))


def align(members):
    """Keep only the clips that every member has predicted, sorted by clip_id."""
    common = sorted(set.intersection(*[set(m["clip_id"]) for m in members.values()]))
    out = {}
    for role, m in members.items():
        pos = {c: i for i, c in enumerate(m["clip_id"])}
        idx = np.array([pos[c] for c in common])
        out[role] = {k: v[idx] for k, v in m.items()}
    ref = next(iter(out.values()))
    for m in out.values():
        assert np.array_equal(m["label"], ref["label"]), "members disagree on labels for aligned clips"
    return out, ref


def cmd_streams(a):
    streams, weights, transform = STREAM_RULES[a.rule]
    files = dict(s.split("=", 1) for s in a.inputs)
    data = {s: load(files[s]) for s in streams}
    ref = data[streams[0]]
    for s in streams[1:]:
        assert np.array_equal(data[s]["clip_id"], ref["clip_id"]), "clip order mismatch in stream %s" % s
    score = sum(w * (softmax(data[s]["logits"]) if transform == "softmax" else data[s]["logits"]) for s, w in zip(streams, weights))
    save(a.out, ref, score / float(sum(weights)))


def ds_scores(Ps):
    """Dempster's rule over experts; each expert's belief is its posterior discounted by its normalised entropy."""
    K = Ps[0].shape[1]
    bs, us = [], []
    for P in Ps:
        u = -(P * np.log(P + EPS)).sum(1) / math.log(K)
        bs.append((1 - u)[:, None] * P)
        us.append(u)
    b, u = bs[0], us[0]
    for b2, u2 in zip(bs[1:], us[1:]):
        C = b.sum(1) * b2.sum(1) - (b * b2).sum(1)
        norm = np.clip(1 - C, EPS, None)
        b, u = (b * b2 + b * u2[:, None] + b2 * u[:, None]) / norm[:, None], (u * u2) / norm
    return b


def ranks(P):
    return np.argsort(np.argsort(P, axis=1, kind="stable"), axis=1, kind="stable")


def weighted(Ps, w):
    return np.tensordot(np.asarray(w, np.float64), np.stack(Ps), axes=(0, 0))


def fit_late(Zv, yv):
    """Fit the parameters of the accuracy-weighted, temperature, logistic-regression and grid-weighted rules on the validation predictions."""
    from sklearn.linear_model import LogisticRegression
    Pv = [softmax(Z) for Z in Zv]
    acc = np.array([np.mean(P.argmax(1) == yv) for P in Pv])
    temps = []
    for Z in Zv:
        best, best_nll = None, float("inf")
        for T in T_GRID:
            s = Z / T
            s = s - s.max(1, keepdims=True)
            nll = float(np.mean(np.log(np.exp(s).sum(1)) - s[np.arange(len(yv)), yv]))
            if nll < best_nll:
                best, best_nll = T, nll
        temps.append(best)
    lr = LogisticRegression(C=1.0, max_iter=300, random_state=0).fit(np.concatenate(Pv, axis=1), yv)
    assert np.array_equal(lr.classes_, np.arange(Zv[0].shape[1]))
    m, P = len(Pv), np.stack(Pv)
    grid = sorted(c for c in itertools.product(range(STEP + 1), repeat=m) if sum(c) == STEP)
    hits = {c: int((np.tensordot(np.array(c, np.float64) / STEP, P, axes=(0, 0)).argmax(1) == yv).sum()) for c in grid}
    top = max(hits.values())
    best = min((c for c in grid if hits[c] == top), key=lambda c: (sum((m * x - STEP) ** 2 for x in c), c))
    return dict(acc_weighted=(acc / acc.sum()).tolist(), temperature=temps,
                logreg=dict(coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist()), grid_weighted=[x / STEP for x in best])


def late_scores(Zs, par):
    Ps = [softmax(Z) for Z in Zs]
    X = np.concatenate(Ps, axis=1)
    return {"sum": np.sum(Ps, axis=0), "product": np.sum([np.log(P + EPS) for P in Ps], axis=0), "max": np.max(Ps, axis=0),
            "borda": np.sum([ranks(P) for P in Ps], axis=0).astype(np.float64), "acc_weighted": weighted(Ps, par["acc_weighted"]),
            "temperature": np.sum([softmax(Z, T) for Z, T in zip(Zs, par["temperature"])], axis=0),
            "logreg": X @ np.asarray(par["logreg"]["coef"]).T + np.asarray(par["logreg"]["intercept"]),
            "dempster_shafer": ds_scores(Ps), "grid_weighted": weighted(Ps, par["grid_weighted"])}


def run_dirs(specs):
    out = {}
    for s in specs:
        role, _, path = s.partition("=")
        if role not in ROLES:
            raise SystemExit("invalid --member role %r; expected one of %s" % (role, ROLES))
        out[role] = Path(path)
    return out


def cmd_late(a):
    dirs = run_dirs(a.member)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roles = [r for r in ROLES if r in dirs]
    params = {}
    for k in range(2, len(roles) + 1):
        for combo in itertools.combinations(roles, k):
            name = "+".join(combo)
            val, vref = align({r: load(dirs[r] / "val_logits.npz") for r in combo})
            par = fit_late([val[r]["logits"] for r in combo], vref["label"])
            params[name] = par
            test, tref = align({r: load(dirs[r] / "test_logits.npz") for r in combo})
            for rule, score in late_scores([test[r]["logits"] for r in combo], par).items():
                save(out / ("%s_%s_test.npz" % (name, rule)), tref, score)
    (out / "params.json").write_text(json.dumps(params, indent=1))


def gated(C, tau, w):
    """Skeleton logits where the skeleton softmax confidence is at least tau, otherwise w[0]*skel + w[1]*rgb + w[2]*depth."""
    conf = softmax(C["skel"]).max(1)
    mix = w[0] * C["skel"] + w[1] * C["rgb"] + w[2] * C["depth"]
    return np.where((conf >= tau)[:, None], C["skel"], mix)


def cmd_rmamoe(a):
    dirs = run_dirs(a.member)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val, vref = align({r: load(dirs[r] / "val_logits.npz") for r in ("skel", "rgb", "depth")})
    Cv = {r: m["logits"] for r, m in val.items()}
    best = None
    for tau in TAUS:
        for w in WGRID:
            acc = float(np.mean(gated(Cv, tau, w).argmax(1) == vref["label"]))
            if best is None or acc > best[0]:
                best = (acc, tau, w)
    _, tau, w = best
    test, tref = align({r: load(dirs[r] / "test_logits.npz") for r in ("skel", "rgb", "depth")})
    save(out / "rmamoe_test.npz", tref, gated({r: m["logits"] for r, m in test.items()}, tau, w))
    (out / "params.json").write_text(json.dumps(dict(tau=tau, weights=list(w), n_val=len(vref["label"]), n_test=len(tref["label"])), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("streams")
    s.add_argument("--rule", required=True, choices=sorted(STREAM_RULES), help="fixed-weight rule: slgcn (four streams), agcn or agcn_raw (two streams)")
    s.add_argument("--inputs", nargs="+", required=True, help="STREAM=FILE pairs; each FILE is the predictions file of one stream")
    s.add_argument("--out", required=True, help="predictions file to write (.npz)")
    for name in ("late", "rmamoe"):
        p = sub.add_parser(name)
        p.add_argument("--member", nargs="+", required=True, help="ROLE=RUN_DIR pairs, with ROLE rgb, depth or skel (rmamoe needs all three) and RUN_DIR a training output folder")
        p.add_argument("--out", required=True, help="folder for the results (created if missing)")
    a = ap.parse_args()
    {"streams": cmd_streams, "late": cmd_late, "rmamoe": cmd_rmamoe}[a.cmd](a)


if __name__ == "__main__":
    main()
