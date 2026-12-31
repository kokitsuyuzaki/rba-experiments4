"""studies/N0063: quantile normalisation, ComBat across three series, the IMRG filter and SVM-RFE.

`test_corrected_fold_ignores_the_held_out_arrays` is the leak test.  `test_quantile_is_per_array_at_scoring
_time` is the other half of the claim made in `pipeline.Quantile`'s docstring: the reference distribution comes
from the fitting arrays, but mapping an array onto it uses nothing but that array's own ranks, so one held-out
array's values cannot move another held-out array's.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0063"))

from rba4 import Pipe, Stage, splits
from rba4.core import transform_fold
from pipeline import ComBatBatch, DegImrg, LassoRisk, Quantile, SvmRfe


def toy(n=150, p=80, seed=0):
    """Three series with their own offsets and scales; genes 0-5 separate the two classes."""
    g = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    X = g.normal(7.0, 1.0, (n, p))
    X[y == 1, :6] += 1.8
    series = np.repeat(np.arange(3), n // 3).astype(float)
    for b in range(3):
        X[series == b] = X[series == b] * (1.0 + 0.4 * b) + 1.5 * b
    return np.column_stack([series, X]), y


def imrg(p=80):
    m = np.zeros(p, bool)
    m[:25] = True
    return m


def pipe(ranks, keep):
    return Pipe([Stage("quantile", Quantile(ranks=ranks, keep=keep), leak="L2"),
                 Stage("combat", ComBatBatch(), leak="L2"),
                 Stage("deg", DegImrg(k=8, min_k=2), leak="L1"),
                 Stage("svmrfe", SvmRfe(k=3), leak="L1")], LassoRisk(cv=3))


def test_quantile_gives_every_array_the_same_distribution():
    X, y = toy()
    Z = Quantile().fit(X).transform(X)[:, 1:]
    s = np.sort(Z, axis=1)
    assert np.allclose(s, s[0], atol=1e-8)


def test_quantile_is_per_array_at_scoring_time():
    X, y = toy()
    tr, te = splits(y, "holdout", seed=0, test_size=0.4)[0]
    q = Quantile().fit(X[tr])
    a = q.transform(X)
    Xb = X.copy()
    g = np.random.default_rng(5)
    Xb[te[0]] = np.concatenate([[X[te[0], 0]], g.normal(30, 5, X.shape[1] - 1)])
    b = q.transform(Xb)
    other = np.setdiff1d(np.arange(len(y)), [te[0]])
    assert np.allclose(a[other], b[other])
    assert not np.allclose(a[te[0]], b[te[0]])


def test_precomputed_ranks_match_ranks_computed_on_the_fly():
    X, y = toy()
    r = rankdata(X[:, 1:], method="average", axis=1) - 1.0
    a = Quantile().fit(X).transform(X)
    b = Quantile(ranks=r).fit(X).transform(X)
    assert np.allclose(a, b)


def test_combat_reads_no_label_in_its_default_form():
    X, y = toy()
    a = ComBatBatch().fit(X, y).transform(X)
    b = ComBatBatch().fit(X, 1 - y).transform(X)
    assert np.allclose(a, b)


def test_combat_with_the_label_in_the_design_does_read_it():
    """The variant reported only as a bound: it must behave differently, or the bound is empty."""
    X, y = toy()
    a = ComBatBatch(with_label=True).fit(X, y).transform(X)
    b = ComBatBatch().fit(X).transform(X)
    assert not np.allclose(a, b)


def test_deg_rank_rule_keeps_exactly_k_genes_and_prefers_the_planted_ones():
    X, y = toy()
    Z = ComBatBatch().fit(Quantile().fit(X).transform(X)).transform(
        Quantile().fit(X).transform(X))
    d = DegImrg(keep=imrg(), k=8, min_k=2).fit(Z, y)
    assert d.get_support().sum() == 8
    assert d.get_support()[:6].sum() >= 5
    assert not d.get_support()[25:].any()


@pytest.mark.parametrize("leaky,should_change",
                         [(frozenset(), False),
                          (frozenset({"quantile", "combat", "deg", "svmrfe"}), True)])
def test_corrected_fold_ignores_the_held_out_arrays(leaky, should_change):
    X, y = toy()
    keep = imrg()
    r = rankdata(X[:, 1:], method="average", axis=1) - 1.0
    tr, te = splits(y, "holdout", seed=0, test_size=0.3)[0]
    p = pipe(r, keep)
    Xtr_a, ytr_a, _, fit_a = transform_fold(p, X, y, tr, te, leaky, seed=0)

    g = np.random.default_rng(13)
    Xb, yb = X.copy(), y.copy()
    Xb[te, 1:] = g.normal(25.0, 5.0, (len(te), X.shape[1] - 1))
    yb[te] = 1 - yb[te]
    rb = rankdata(Xb[:, 1:], method="average", axis=1) - 1.0
    pb = pipe(rb, keep)
    Xtr_b, ytr_b, _, fit_b = transform_fold(pb, Xb, yb, tr, te, leaky, seed=0)

    same = (np.array_equal(dict(fit_a)["deg"].get_support(),
                           dict(fit_b)["deg"].get_support())
            and np.array_equal(dict(fit_a)["svmrfe"].get_support(),
                               dict(fit_b)["svmrfe"].get_support())
            and np.shape(Xtr_a) == np.shape(Xtr_b) and np.allclose(Xtr_a, Xtr_b))
    assert np.array_equal(ytr_a, ytr_b)
    assert (not same) is should_change
