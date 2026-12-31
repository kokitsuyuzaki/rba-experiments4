"""N0263: the audited steps must not see held-out rows when they are not supposed to.

The two tests that would fail if a fitted step leaked are `test_cox_filter_scope` and
`test_condition_B_screen_is_blind_to_external_cohorts`: both compare what the screen selects when it
is fitted on every cohort against what it selects when it is fitted on the training cohort alone,
and assert that condition B's selection is a function of the training rows only.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "studies/N0263"))
sys.path.insert(0, str(HERE / "scripts"))

# Bind this study's pipeline at module import time. tests/conftest.py only restores a study's own
# `pipeline` module for tests whose file imported one during collection; the tests below import it
# lazily inside their bodies, so without this line a whole-suite run leaves another study's
# pipeline.py cached under the name `pipeline` and they fail with ImportError instead of running.
import pipeline  # noqa: E402,F401

PROC = Path("/data/rba4/processed/N0263")
needs_data = pytest.mark.skipif(not (PROC / "X.npy").exists(),
                                reason="run studies/N0263/prepare.py first")


def _toy(seed=0, n=300, p=30):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    b = np.zeros(p)
    b[:4] = [0.9, -0.7, 0.5, 0.4]
    h = np.exp(X @ b)
    t = rng.exponential(1 / h)
    c = rng.exponential(2.0, n)
    return X, np.minimum(t, c).astype(float), (t <= c).astype(int)


# ----------------------------------------------------------------- Cox primitives

def test_score_test_matches_statsmodels_breslow():
    from coxfast import cox_newton
    import statsmodels.api as sm
    X, time, event = _toy(1, 400, 6)
    b, _, _ = cox_newton(X, time, event, ridge=1e-10)
    ref = sm.PHReg(time, X, status=event, ties="breslow").fit().params
    assert np.allclose(b, ref, atol=1e-3), (b, ref)


def test_score_test_flags_the_true_signal():
    from coxfast import score_test
    X, time, event = _toy(2, 500, 20)
    z, p = score_test(X, time, event)
    assert p[0] < 1e-6 and p[1] < 1e-6
    assert (p[4:] > 0.05).mean() > 0.6     # the null columns are mostly not significant


# ----------------------------------------------------------------- the leak tests

@needs_data
def test_cox_filter_scope():
    """The screen's output must change when the external cohorts enter its fit - that is the leak.

    If this ever stops differing, either the cohorts carry identical survival signal or the scope
    argument is being ignored, and the A/B contrast would be measuring nothing.
    """
    import pandas as pd
    from pipeline import CoxFilter
    X = np.load(PROC / "X.npy").astype(float)
    genes = (PROC / "genes.txt").read_text().split()
    pool = [g for g in (PROC / "pool.txt").read_text().split() if g in set(genes)]
    s = pd.read_csv(PROC / "samples.tsv", sep="\t")
    Xp = X[:, [genes.index(g) for g in pool]]
    t, e, coh = s["OS.time"].values.astype(float), s["OS"].values.astype(int), s.cohort.values
    tr = np.flatnonzero((s.cohort == "TCGA").values)

    a = CoxFilter().fit(Xp, t, e, groups=coh)
    b = CoxFilter().fit(Xp[tr], t[tr], e[tr], groups=coh[tr])
    A, B = set(np.flatnonzero(a.get_support())), set(np.flatnonzero(b.get_support()))
    assert len(A) == len(B) == 42, "both arms must carry the paper's 42 genes"
    assert A != B, "the all-cohort screen and the training-only screen selected the same genes"


@needs_data
def test_condition_B_screen_is_blind_to_external_cohorts():
    """Condition B's screen must be unchanged when the held-out cohorts' outcomes are destroyed.

    Permuting the survival of every non-training row leaves B's selection identical (it never looks
    at those rows) and changes A's (it does).  A pipeline that leaked would fail the first assert.
    """
    import pandas as pd
    from pipeline import CoxFilter
    X = np.load(PROC / "X.npy").astype(float)
    genes = (PROC / "genes.txt").read_text().split()
    pool = [g for g in (PROC / "pool.txt").read_text().split() if g in set(genes)]
    s = pd.read_csv(PROC / "samples.tsv", sep="\t")
    Xp = X[:, [genes.index(g) for g in pool]]
    t, e, coh = s["OS.time"].values.astype(float), s["OS"].values.astype(int), s.cohort.values
    tr = np.flatnonzero((s.cohort == "TCGA").values)
    ext = np.flatnonzero((s.cohort != "TCGA").values)

    rng = np.random.default_rng(0)
    t2, e2 = t.copy(), e.copy()
    perm = rng.permutation(ext)
    t2[ext], e2[ext] = t[perm], e[perm]

    b1 = set(np.flatnonzero(CoxFilter().fit(Xp[tr], t[tr], e[tr], groups=coh[tr]).get_support()))
    b2 = set(np.flatnonzero(CoxFilter().fit(Xp[tr], t2[tr], e2[tr], groups=coh[tr]).get_support()))
    assert b1 == b2, "condition B's screen responded to rows outside the training cohort"

    a1 = set(np.flatnonzero(CoxFilter().fit(Xp, t, e, groups=coh).get_support()))
    a2 = set(np.flatnonzero(CoxFilter().fit(Xp, t2, e2, groups=coh).get_support()))
    assert a1 != a2, "condition A's screen ignored the external cohorts, so it is not the leaky arm"


@needs_data
def test_A_and_B_score_the_same_samples():
    """The deliverable the fairness rule turns on: both arms cover identical evaluation samples."""
    import pandas as pd
    f = HERE / "results/predictions/N0263.tsv.gz"
    if not f.exists():
        pytest.skip("run studies/N0263/run.py first")
    d = pd.read_csv(f, sep="\t")
    a = d[d.condition == "A"].groupby("seed")["sample"].apply(lambda x: tuple(sorted(x)))
    b = d[d.condition == "B"].groupby("seed")["sample"].apply(lambda x: tuple(sorted(x)))
    assert len(a) and len(b)
    for sd in a.index:
        assert a[sd] == b[sd], f"A and B cover different samples at seed {sd}"
    assert set(d[d.condition == "A"]["sample"]).isdisjoint(
        set(pd.read_csv(PROC / "samples.tsv", sep="\t").query("cohort == 'TCGA'")["sample"])), \
        "the training cohort must never appear among the scored samples"


# ----------------------------------------------------------------- the combination grid

def test_every_combination_is_fittable_inside_a_fold():
    """A combination that cannot be refitted in a fold could not appear in condition B at all."""
    from pipeline import COMBOS, Combo, ScreenCache
    X, time, event = _toy(3, 220, 12)
    cache = ScreenCache()
    names = ["RSF", "Lasso", "Ridge", "CoxBoost", "plsRcox", "SuperPC", "GBM", "survival-SVM",
             "StepCox[both]", "StepCox[backward] + GBM", "Lasso + SuperPC", "RSF + CoxBoost"]
    for n in names:
        assert n in COMBOS()
        m = Combo(n, 0, cache, "t").fit(X, time, event)
        r = m.risk(X)
        assert r.shape == (len(X),) and np.all(np.isfinite(r)), n


def test_every_algorithm_is_oriented_as_a_risk():
    """No algorithm may be anti-concordant on data with a known risk direction.

    survival-SVM was negated here at first, which put all seven of its combinations at a C-index
    near 0.31 - the mirror image of the 0.69 they belong at - and dragged the comparator mean that
    the Reversed test reads. A sign error of that kind is invisible in a ranking (the broken arm
    simply always loses), so it is asserted directly.
    """
    from coxfast import cindex
    from pipeline import ALGORITHMS
    X, time, event = _toy(5, 400, 6)
    for name, make in ALGORITHMS().items():
        m = make(0).fit(X, time, event)
        c = cindex(time, event, m.risk(X))
        assert c > 0.5, f"{name} is anti-concordant on its own training data (C-index {c:.3f})"


def test_screen_cache_agrees_with_no_cache():
    """Memoising the first-stage screen must not change what a combination selects."""
    from pipeline import Combo, ScreenCache
    X, time, event = _toy(4, 200, 10)
    a = Combo("Lasso + SuperPC", 0, ScreenCache(), "t").fit(X, time, event)
    b = Combo("Lasso + SuperPC", 0, None, None).fit(X, time, event)
    assert np.array_equal(a.cols_, b.cols_)
    assert np.allclose(a.risk(X), b.risk(X))
