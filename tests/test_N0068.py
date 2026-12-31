"""Contract of the custom steps of studies/N0068: the integer-preserving SMOTE and the causal ATE filter."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0068")]
from rba4 import Pipe, Stage, splits, transform_fold                     # noqa: E402
from pipeline import CausalATE, IntSmote, cgevc                          # noqa: E402

INT = tuple(range(5))                      # columns 0-4 integral, column 5 continuous


def table(n=160, seed=0, minority=40):
    g = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[g.choice(n, minority, replace=False)] = 1
    X = np.column_stack([g.integers(0, 2, n), g.integers(0, 4, n), g.integers(0, 3, n),
                         g.integers(30, 80, n), g.integers(100, 200, n), g.normal(size=n)]).astype(float)
    X[:, 0] += y * (g.random(n) < 0.7)                # a treatment with a real effect
    X[:, 0] = np.clip(X[:, 0], 0, 1)
    return X, y


def test_intsmote_keeps_the_real_rows_first_and_unchanged():
    X, y = table()
    Xr, yr = IntSmote(int_cols=INT, random_state=42).fit_resample(X, y)
    assert len(Xr) == 2 * int((y == 0).sum())
    assert np.allclose(Xr[: len(X)], X) and np.array_equal(yr[: len(y)], y)
    assert np.bincount(yr)[0] == np.bincount(yr)[1]


def test_intsmote_truncates_the_integer_columns_only():
    X, y = table()
    Xr, _ = IntSmote(int_cols=INT, random_state=42).fit_resample(X, y)
    new = Xr[len(X):]
    assert len(new) > 0
    for j in INT:
        assert np.all(new[:, j] == np.trunc(new[:, j])), f"column {j} should be whole"
    assert not np.all(new[:, 5] == np.trunc(new[:, 5])), "the continuous column must stay continuous"


def test_intsmote_synthetic_rows_stay_inside_the_rows_it_was_fitted_on():
    X, y = table()
    tr = np.arange(0, len(X), 2)
    Xr, yr = IntSmote(int_cols=INT, random_state=42).fit_resample(X[tr], y[tr])
    new = Xr[len(tr):]
    lo, hi = X[tr].min(0), X[tr].max(0)
    assert np.all(new >= lo - 1e-9) and np.all(new <= hi + 1e-9)


def test_causal_ate_matches_the_ols_treatment_coefficient():
    import statsmodels.api as sm
    X, y = table()
    a = CausalATE(continuous=(3, 4, 5), n_keep=3).fit(X, y)
    assert len(a.ate_) == X.shape[1] == len(a.confounders_)
    for j, conf in enumerate(a.confounders_):
        cols = [j] + list(conf)
        m = sm.OLS(y, sm.add_constant(X[:, cols])).fit()
        assert abs(a.ate_[j] - float(m.params[1])) < 1e-8
        assert j not in conf


def test_causal_ate_keeps_the_largest_absolute_effects():
    X, y = table()
    a = CausalATE(continuous=(3, 4, 5), n_keep=3).fit(X, y)
    order = np.argsort(-np.abs(a.ate_), kind="stable")[:3]
    assert set(np.flatnonzero(a.get_support())) == set(order)
    assert a.transform(X).shape == (len(X), 3)


def test_causal_ate_is_reproducible():
    X, y = table()
    one = CausalATE(continuous=(3, 4, 5), n_keep=3).fit(X, y)
    two = CausalATE(continuous=(3, 4, 5), n_keep=3).fit(X, y)
    assert np.allclose(one.ate_, two.ate_) and np.array_equal(one.get_support(), two.get_support())


@pytest.mark.parametrize("leaky", [(), ("smote",), ("smote", "ate")])
def test_leaky_set_decides_which_rows_the_resampler_and_the_filter_see(leaky):
    X, y = table()
    p = Pipe([Stage("smote", IntSmote(int_cols=INT, random_state=42), kind="resample", leak="L5"),
              Stage("ate", CausalATE(continuous=(3, 4, 5), n_keep=3), leak="L1")], cgevc())
    tr, te = splits(y, "holdout", 5, 0, test_size=0.25)[0]
    Xtr, ytr, Xte, fitted = transform_fold(p, X, y, tr, te, frozenset(leaky), 0)
    assert Xte.shape == (len(te), 3) and len(Xtr) == len(ytr) >= len(tr)
    if "smote" in leaky:
        assert len(Xtr) >= len(tr), "whole-dataset SMOTE must hand surviving synthetic rows to training"
    else:
        lo, hi = X[tr].min(0), X[tr].max(0)
        src = np.asarray(Xtr)
        a = dict(fitted)["ate"]
        assert np.all(src >= lo[a.get_support()] - 1e-9) and np.all(src <= hi[a.get_support()] + 1e-9)
