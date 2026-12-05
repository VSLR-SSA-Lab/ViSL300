"""Accuracy metrics and person-level bootstrap intervals."""
import numpy as np

from .release import N_CLASSES


def top5_indices(logits):
    return np.argsort(-np.asarray(logits, np.float64), axis=1, kind="stable")[:, :5]


def scores(logits, labels, n_classes=N_CLASSES):
    """Top-1 and top-5 accuracy over clips, mean per-class top-1, and macro precision, recall and F1 over all classes."""
    from sklearn.metrics import precision_recall_fscore_support
    y = np.asarray(labels).astype(int)
    pred = np.asarray(logits).argmax(1)
    t5 = (top5_indices(logits) == y[:, None]).any(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0)
    n_c = np.bincount(y, minlength=n_classes)
    acc_c = np.bincount(y, weights=(pred == y).astype(float), minlength=n_classes) / np.maximum(n_c, 1)
    return dict(n=int(len(y)), top1=float((pred == y).mean()), top5=float(t5.mean()), class_top1=float(acc_c[n_c > 0].mean()),
                macro_p=float(p), macro_r=float(r), macro_f1=float(f1))


def group_bootstrap(values, groups, B=10000, seed=0, level=0.95):
    """Percentile interval of the mean of `values` when whole persons are resampled with replacement."""
    values = np.asarray(values, float)
    _, gid = np.unique(np.asarray(groups), return_inverse=True)
    G = int(gid.max()) + 1
    sums = np.bincount(gid, weights=values, minlength=G)
    counts = np.bincount(gid, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for a in range(0, B, 2000):
        n = min(2000, B - a)
        idx = rng.integers(0, G, size=(n, G))
        out[a:a + n] = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(out, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def kfold_summary(acc, r, level=0.95):
    """Mean and standard deviation of the per-fold accuracy, with the naive t interval and the corrected one (Nadeau and Bengio, 2003).

    r is the mean over the folds of n_held_out / n_train.
    """
    from scipy.stats import t as tdist
    a = np.asarray(acc, float)
    K = len(a)
    m, sd = float(a.mean()), float(a.std(ddof=1))
    q = float(tdist.ppf(0.5 + level / 2, K - 1))
    naive = q * sd / np.sqrt(K)
    corr = q * float(np.sqrt((1.0 / K + float(r)) * a.var(ddof=1)))
    return dict(K=K, mean=m, sd=sd, naive_ci=(m - naive, m + naive), corrected_ci=(m - corr, m + corr))
