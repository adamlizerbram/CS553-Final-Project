"""Checks for stats_utils.py. Run from the repo root:  python -m pytest analysis/test_stats_utils.py -q
(The sklearn comparisons are skipped when scikit-learn isn't installed.)"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_utils as su


def test_wilson_known_values():
    lo, hi = su.wilson(80, 100)
    assert abs(lo - 0.7112) < 5e-4 and abs(hi - 0.8666) < 5e-4
    lo, hi = su.wilson(0, 20)
    assert lo == 0.0 and abs(hi - 0.1611) < 5e-4
    assert np.isnan(su.wilson(0, 0)[0])


def test_mcnemar_and_paired_diff():
    assert su.mcnemar_exact(0, 0) == 1.0
    assert abs(su.mcnemar_exact(10, 0) - 2 * 0.5 ** 10) < 1e-12
    d, lo, hi = su.paired_diff_wald(10, 4, 200)
    assert abs(d - 0.03) < 1e-12 and lo < d < hi


def test_holm_matches_hand_calculation():
    adj = su.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_auroc_basic_and_ties():
    assert su.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert su.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert su.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert np.isnan(su.auroc([1, 2, 3], [0, 0, 0]))


@pytest.mark.parametrize("seed", range(5))
def test_auroc_matches_sklearn(seed):
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    y = rng.random(300) < 0.4
    s = np.round(rng.normal(size=300) + 0.8 * y, 1)  # rounding creates ties
    assert abs(su.auroc(s, y) - metrics.roc_auc_score(y, s)) < 1e-12


def test_weighted_auroc_equals_repeating_rows():
    rng = np.random.default_rng(1)
    y = rng.random(60) < 0.5
    s = np.round(rng.normal(size=60) + y, 1)
    w = rng.integers(0, 4, 60).astype(float)
    rep = np.repeat(np.arange(60), w.astype(int))
    assert abs(su.auroc(s, y, w) - su.auroc(s[rep], y[rep])) < 1e-12


def test_auroc_boot_point_and_spread():
    rng = np.random.default_rng(2)
    n_cl = 50
    cl = np.tile(np.arange(n_cl), 4)  # 4 settings x 50 clusters
    y = rng.random(len(cl)) < 0.4
    s = rng.normal(size=len(cl)) + 1.0 * y
    W = su.bootstrap_weights(n_cl, 400, rng)
    p, b = su.auroc_boot(s, y, cl, W)
    assert abs(p - su.auroc(s, y)) < 1e-12
    lo, hi = su.percentile_ci(b)
    assert lo < p < hi and hi - lo < 0.3


def test_bootstrap_weights_sum_to_n():
    W = su.bootstrap_weights(30, 100, np.random.default_rng(0))
    assert np.all(W.sum(axis=1) == 30)


def test_risk_coverage_perfect_and_random():
    # lowest scores are all successes: perfect ranking
    s = np.arange(100.0)
    succ = s < 60
    rc = su.risk_coverage(s, succ)
    g = rc["grid"]
    assert np.allclose(rc["sel_acc"][g <= 0.6], 1.0)
    assert abs(rc["sel_acc"][-1] - 0.6) < 1e-12
    # constant outcome: any ranking gives the same curve
    rc2 = su.risk_coverage(np.random.default_rng(0).normal(size=100), np.ones(100, bool))
    assert np.allclose(rc2["sel_acc"], 1.0) and rc2["aurc"] == 0.0


def test_risk_coverage_boot_shapes():
    rng = np.random.default_rng(3)
    cl = np.tile(np.arange(40), 3)
    succ = rng.random(120) < 0.7
    s = rng.normal(size=120) - 0.5 * succ
    W = su.bootstrap_weights(40, 120, rng)
    rc = su.risk_coverage(s, succ, cl, W)
    assert rc["sel_acc_boot"].shape == (120, len(rc["grid"])) and rc["aurc_boot"].shape == (120,)


def test_agreement_measures():
    a = np.array([1, 1, 0, 0, 1, 0])
    assert abs(su.phi_coefficient(a, a) - 1.0) < 1e-12
    assert abs(su.cohen_kappa(a, a) - 1.0) < 1e-12
    assert np.isnan(su.phi_coefficient(a, np.ones(6)))
    assert abs(su.cohen_kappa(a, 1 - a) + 1.0) < 1e-12
