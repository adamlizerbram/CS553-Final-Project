"""Statistics helpers for the Task 10 analysis. numpy and scipy only (both are in the `octo` env).

Everything that is resampled uses the (task, initial state) pair as the unit: the same 200 pairs appear
in every setting and every method, so episodes that share a pair are not independent. A cluster
bootstrap (resample the pairs, keep every setting and method together) respects that.
"""

import numpy as np
from scipy.stats import binomtest


# ----------------------------------------------------------------------------- proportions
def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes out of n. Returns (lo, hi); (nan, nan) if n == 0."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b (only A succeeded), c (only B)."""
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def paired_diff_wald(b, c, n):
    """Difference of paired proportions (A - B) = (b - c) / n with a Wald 95% interval.
    Variance of the paired difference: (b + c - (b - c)^2 / n) / n^2."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    d = (b - c) / n
    var = max(b + c - (b - c) ** 2 / n, 0.0) / n ** 2
    se = np.sqrt(var)
    return float(d), float(d - 1.959964 * se), float(d + 1.959964 * se)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as the input; nan stays nan)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_weights(n_clusters, n_boot, rng):
    """(n_boot, n_clusters) array of how many times each cluster is drawn in each bootstrap sample."""
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    w = np.zeros((n_boot, n_clusters), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_clusters)
    np.add.at(w, (rows, idx.ravel()), 1.0)
    return w


def weighted_mean_boot(x, W):
    """Bootstrap distribution of the mean of x (n_clusters,) under cluster weights W (n_boot, n_clusters)."""
    return (W @ x) / W.sum(axis=1)


def percentile_ci(boot, alpha=0.05):
    boot = np.asarray(boot, dtype=float)
    boot = boot[~np.isnan(boot)]
    if boot.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def boot_pvalue(boot, null=0.0):
    """Two-sided bootstrap p-value for 'the statistic differs from `null`' (with +1 smoothing)."""
    boot = np.asarray(boot, dtype=float)
    boot = boot[~np.isnan(boot)]
    if boot.size == 0:
        return float("nan")
    lo = (np.sum(boot <= null) + 1) / (boot.size + 1)
    hi = (np.sum(boot >= null) + 1) / (boot.size + 1)
    return float(min(1.0, 2 * min(lo, hi)))


# ----------------------------------------------------------------------------- AUROC
def _auroc_prepare(scores, fail):
    scores = np.asarray(scores, dtype=float)
    fail = np.asarray(fail).astype(float)
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    new = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    return order, fail[order], gid, starts


def _auroc_from_weights(w, y, gid, starts):
    wneg = w * (1.0 - y)
    wpos = w * y
    gneg = np.add.reduceat(wneg, starts, axis=-1)
    below = np.cumsum(gneg, axis=-1) - gneg  # negative weight strictly below each tie group
    num = (wpos * (np.take(below, gid, axis=-1) + 0.5 * np.take(gneg, gid, axis=-1))).sum(axis=-1)
    den = wpos.sum(axis=-1) * wneg.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def auroc(scores, fail, weights=None):
    """P(score of a failure > score of a success), ties counted 1/2. Same value as sklearn's roc_auc_score
    with `fail` as the label and `scores` as the score. nan if either class is empty."""
    order, y, gid, starts = _auroc_prepare(scores, fail)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)[order]
    return float(_auroc_from_weights(w, y, gid, starts))


def auroc_boot(scores, fail, cluster_of, W, chunk=200):
    """AUROC and its cluster-bootstrap distribution.
    scores, fail: per episode. cluster_of: index of each episode's (task, init) cluster.
    W: (n_boot, n_clusters) weights from bootstrap_weights. Returns (point, boots (n_boot,))."""
    order, y, gid, starts = _auroc_prepare(scores, fail)
    c = np.asarray(cluster_of)[order]
    point = float(_auroc_from_weights(np.ones(len(y)), y, gid, starts))
    boots = np.empty(W.shape[0])
    for lo in range(0, W.shape[0], chunk):
        boots[lo : lo + chunk] = _auroc_from_weights(W[lo : lo + chunk][:, c], y, gid, starts)
    return point, boots


# ----------------------------------------------------------------------------- risk-coverage
COVERAGE_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def _sel_acc(w, succ_sorted, grid):
    """Success rate among the lowest-score fraction `grid` of the (weighted) episodes. w: (..., N)."""
    cw = np.cumsum(w, axis=-1)
    cs = np.cumsum(w * succ_sorted, axis=-1)
    tot = cw[..., -1:]
    out = []
    for c in grid:
        idx = (cw >= c * tot - 1e-9).argmax(axis=-1)
        num = np.take_along_axis(cs, idx[..., None], axis=-1)[..., 0]
        den = np.take_along_axis(cw, idx[..., None], axis=-1)[..., 0]
        out.append(num / den)
    return np.stack(out, axis=-1)  # (..., len(grid))


def risk_coverage(scores, success, cluster_of=None, W=None, grid=COVERAGE_GRID, chunk=200):
    """Selective accuracy at each coverage level, keeping the episodes with the LOWEST scores first.
    Returns dict: grid, sel_acc (point), aurc (point; mean error rate over the grid; lower is better),
    and, when W is given, sel_acc_boot (n_boot, len(grid)) and aurc_boot (n_boot,)."""
    scores = np.asarray(scores, dtype=float)
    succ = np.asarray(success).astype(float)
    order = np.argsort(scores, kind="mergesort")
    s = succ[order]
    sel = _sel_acc(np.ones(len(s)), s, grid)
    out = {"grid": np.asarray(grid), "sel_acc": sel, "aurc": float(np.mean(1.0 - sel))}
    if W is not None:
        c = np.asarray(cluster_of)[order]
        sb = np.empty((W.shape[0], len(grid)))
        for lo in range(0, W.shape[0], chunk):
            sb[lo : lo + chunk] = _sel_acc(W[lo : lo + chunk][:, c], s, grid)
        out["sel_acc_boot"] = sb
        out["aurc_boot"] = np.mean(1.0 - sb, axis=1)
    return out


# ----------------------------------------------------------------------------- agreement between members
def phi_coefficient(a, b):
    """Pearson correlation of two binary vectors; nan if either is constant."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def cohen_kappa(a, b):
    """Cohen's kappa for two binary vectors; nan when chance agreement is 1."""
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    po = np.mean(a == b)
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe >= 1 else float((po - pe) / (1 - pe))
