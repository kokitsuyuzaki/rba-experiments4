"""N0266 - the fold contract for the keratoconus pipeline.

The load-bearing test is `test_fold_fit_ignores_heldout_rows`: it scrambles the held-out rows
and asserts that nothing fitted inside the fold moves.  If any stage were to peek at the
held-out samples -- the batch correction, the differential-expression filter, the three-algorithm
screen or the column standardisation -- the scrambled copy would give a different fit and the
test would fail.  The companion assertion on condition A is what makes it a leak detector rather
than a tautology: under the authors' order the same scramble *does* change the fit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studies" / "N0266"))

from rba4.core import Pipe, Stage, splits, transform_fold          # noqa: E402
from rba4.steps import ComBat                                      # noqa: E402

pipeline = pytest.importorskip("pipeline")
DegPool, Screen, svm_estimator = pipeline.DegPool, pipeline.Screen, pipeline.svm_estimator

PROC = Path("/data/rba4/processed/N0266")
ALL = {"combat", "deg", "screen", "scale"}


def toy(seed=0, n=60, p=300):
    """A small two-batch, two-group matrix with signal, so the stages have something to fit."""
    g = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    batch = np.tile([0, 1], n // 2)
    X = g.normal(0, 1, (n, p))
    X[:, :30] += y[:, None] * 2.5            # differential genes
    X += batch[:, None] * 1.5                # batch offset
    pool = np.zeros(p, bool)
    pool[:120] = True                        # fixed pathway pool
    return np.c_[batch, X], y, pool


def build(pool):
    return Pipe(
        stages=[Stage("combat", ComBat(n_cov=0), leak="L2"),
                Stage("deg", DegPool(pool=pool, alpha=0.05, lfc=1.0, min_k=5), leak="L1"),
                Stage("screen", Screen(k=10), leak="L1"),
                Stage("scale", StandardScaler(), leak="L2")],
        est=svm_estimator(),
    )


def fitted_signature(pipe, X, y, tr, te, leaky):
    """Everything the fitted stages learned, as one comparable tuple."""
    Xtr, ytr, Xte, fitted = transform_fold(pipe, X, y, tr, te, frozenset(leaky), 0)
    f = dict(fitted)
    return (np.asarray(f["combat"].g_).copy(),
            f["deg"].get_support().copy(),
            np.flatnonzero(f["deg"].get_support())[f["screen"].get_support()].copy(),
            f["scale"].mean_.copy())


def test_fold_fit_ignores_heldout_rows():
    """Condition B must not move when the held-out rows are replaced by noise; A must."""
    X, y, pool = toy()
    pipe = build(pool)
    tr, te = splits(y, "stratified", 5, 0)[0]

    g = np.random.default_rng(1)
    Xs = X.copy()
    Xs[np.ix_(te, np.arange(1, X.shape[1]))] = g.normal(5.0, 3.0, (len(te), X.shape[1] - 1))

    base_b = fitted_signature(pipe, X, y, tr, te, set())
    scrambled_b = fitted_signature(pipe, Xs, y, tr, te, set())
    for a, b in zip(base_b, scrambled_b):
        assert np.array_equal(a, b), "a stage fitted inside the fold saw the held-out rows"

    base_a = fitted_signature(pipe, X, y, tr, te, ALL)
    scrambled_a = fitted_signature(pipe, Xs, y, tr, te, ALL)
    assert not all(np.array_equal(a, b) for a, b in zip(base_a, scrambled_a)), \
        "condition A should depend on the held-out rows; the test is not discriminating"


def deg_pvalues(pipe, X, y, tr, te, leaky):
    _, _, _, fitted = transform_fold(pipe, X, y, tr, te, frozenset(leaky), 0)
    return dict(fitted)["deg"].p_.copy()


def test_heldout_labels_never_reach_the_in_fold_fit():
    """Scrambling only the held-out *labels* must leave condition B's screen untouched.

    The comparison is on the differential-expression p-values rather than on the surviving
    mask: a mask can absorb a label flip when the separation is wide, p-values cannot.
    """
    X, y, pool = toy()
    pipe = build(pool)
    tr, te = splits(y, "stratified", 5, 0)[0]
    y2 = y.copy()
    y2[te] = 1 - y2[te]

    assert np.array_equal(deg_pvalues(pipe, X, y, tr, te, set()),
                          deg_pvalues(pipe, X, y2, tr, te, set())), \
        "the in-fold differential-expression step used held-out labels"
    assert not np.array_equal(deg_pvalues(pipe, X, y, tr, te, ALL),
                              deg_pvalues(pipe, X, y2, tr, te, ALL)), \
        "condition A should depend on the held-out labels; the test is not discriminating"
    assert np.array_equal(fitted_signature(pipe, X, y, tr, te, set())[1],
                          fitted_signature(pipe, X, y2, tr, te, set())[1])


def test_screen_keeps_only_the_overlap():
    """The screen's output is a subset of what each of the three algorithms kept."""
    X, y, pool = toy()
    Z = ComBat(n_cov=0).fit(X).transform(X)
    Zd = DegPool(pool=pool, min_k=5).fit(Z, y).transform(Z)
    s = Screen(k=12).fit(Zd, y)
    assert s.mask_.sum() >= 1
    if not s.fallback_:
        assert s.n_overlap_ == int(s.mask_.sum())
        assert all(n <= 12 for n in s.n_each_)


def test_deg_pool_is_inside_the_pathway_pool():
    X, y, pool = toy()
    Z = ComBat(n_cov=0).fit(X).transform(X)
    d = DegPool(pool=pool, min_k=5).fit(Z, y)
    assert d.get_support().sum() > 0
    assert np.all(pool[d.get_support()]), "selection escaped the fixed pathway pool"


@pytest.mark.skipif(not (PROC / "merged.npz").exists(), reason="prepare.py has not been run")
def test_cohort_matches_table1():
    d = np.load(PROC / "merged.npz", allow_pickle=True)
    y = d["y"].astype(int)
    assert len(y) == 76 and int(y.sum()) == 44 and int((y == 0).sum()) == 32


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1]
                         / "results/predictions/N0266.tsv.gz").exists(),
                    reason="run.py has not been run")
def test_A_and_B_cover_the_same_samples():
    import pandas as pd
    p = Path(__file__).resolve().parents[1] / "results/predictions/N0266.tsv.gz"
    df = pd.read_csv(p, sep="\t")
    assert {"A", "B"} <= set(df.condition)
    for seed, g in df[df.condition.isin(["A", "B"])].groupby("seed"):
        a = sorted(g[g.condition == "A"]["index"])
        b = sorted(g[g.condition == "B"]["index"])
        assert a == b, f"A and B evaluate different samples at seed {seed}"
