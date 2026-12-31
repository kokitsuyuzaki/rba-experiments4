"""Contract of the custom steps of studies/P0503 (median imputation + RFE-XGBoost feature selection)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/P0503")]
from rba4 import Pipe, Stage, splits, transform_fold                      # noqa: E402
from pipeline import BEST, Median, RFEXGB, XGBCfg, sample_space, xgb      # noqa: E402

FAST = dict(n_estimators=20, max_depth=3, learning_rate=0.3, subsample=1.0, colsample_bytree=1.0,
            min_child_weight=1, gamma=0, reg_alpha=0, reg_lambda=1)


def planted(n=160, p=40, k=5, seed=0):
    """A target that depends on k of p columns, the rest noise."""
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, p))
    y = X[:, :k] @ np.full(k, 5.0) + g.normal(0, 0.1, n)
    return X, y


# ---------------------------------------------------------------------------------------- Median
def test_median_is_the_identity_when_nothing_is_missing():
    X, _ = planted()
    out = Median().fit(X).transform(X)
    assert np.array_equal(out, X)


def test_median_uses_only_the_rows_it_was_fitted_on():
    X, y = planted(n=40, p=6, k=2)
    X[30:, :] = 1e6                       # held-out rows with a wildly different distribution
    Z = X.copy(); Z[0, 0] = np.inf
    m = Median().fit(Z[:30])
    assert np.isclose(m.med_[0], np.median(Z[1:30, 0]))
    filled = m.transform(Z)
    assert np.isclose(filled[0, 0], m.med_[0]) and np.isfinite(filled).all()


def test_median_fitted_on_all_rows_differs_from_training_only():
    X, _ = planted(n=40, p=3, k=2)
    X[20:, 0] = 100.0
    Z = X.copy(); Z[0, 0] = -np.inf
    tr = np.arange(20)
    assert not np.isclose(Median().fit(Z).med_[0], Median().fit(Z[tr]).med_[0])


# ---------------------------------------------------------------------------------------- RFEXGB
def test_rfe_returns_exactly_target_n_features_and_finds_the_planted_ones():
    X, y = planted(n=200, p=40, k=5)
    s = RFEXGB(params=FAST, target_n=5, random_state=0).fit(X, y)
    assert s.get_support().sum() == 5
    assert len(set(np.flatnonzero(s.get_support())) & {0, 1, 2, 3, 4}) >= 4
    assert s.transform(X).shape == (200, 5)


def test_rfe_drop_schedule_matches_the_released_notebook():
    """`rfe_xgb` drops max(1, int(0.10 * len(features))) features per round until target_n remain."""
    feats, rounds = 40, 0
    while feats > 7:
        feats -= max(1, int(feats * 0.10)); rounds += 1
    X, y = planted(n=120, p=40)
    s = RFEXGB(params=FAST, target_n=7, random_state=0).fit(X, y)
    assert s.n_fits_ == rounds and s.get_support().sum() == 7


def test_rfe_is_deterministic_and_memoised():
    X, y = planted(n=120, p=30)
    a = RFEXGB(params=FAST, target_n=6, random_state=0).fit(X, y)
    b = RFEXGB(params=FAST, target_n=6, random_state=0).fit(X, y)
    assert np.array_equal(a.get_support(), b.get_support())
    assert b.n_fits_ == 0                                   # second fit served from the cache
    c = RFEXGB(params=FAST, target_n=6, random_state=1).fit(X, y)
    assert c.n_fits_ > 0                                    # a different seed is a different cache entry


def test_rfe_inside_the_fold_ignores_the_held_out_rows():
    """Condition B must not depend on the held-out values; condition A must."""
    X, y = planted(n=150, p=25, k=4)
    tr, te = splits(y, "kfold", 5, 0)[0]
    p = Pipe([Stage("rfe", RFEXGB(params=FAST, target_n=5), leak="L1")], xgb(FAST))
    base = transform_fold(p, X, y, tr, te, frozenset(), 0)[3][0][1].get_support()
    Z = X.copy(); Z[te, 5:] += 50.0; w = y.copy(); w[te] += 50.0
    moved = transform_fold(p, Z, w, tr, te, frozenset(), 0)[3][0][1].get_support()
    assert np.array_equal(base, moved), "the in-fold selection used the held-out rows"
    leaked = transform_fold(p, Z, w, tr, te, frozenset({"rfe"}), 0)[3][0][1].get_support()
    assert not np.array_equal(base, leaked), "the leaky condition did not use the held-out rows"


# ---------------------------------------------------------------------------------------- search
def test_sample_space_is_reproducible_and_distinct():
    a, b = sample_space(12, seed=42), sample_space(12, seed=42)
    assert a == b and len({tuple(sorted(c.items())) for c in a}) == 12
    assert all(set(c) == set(BEST) for c in a)


def test_xgbcfg_is_settable_by_one_parameter():
    X, y = planted(n=80, p=10)
    m = XGBCfg().set_params(cfg=FAST).fit(X, y)
    assert m.predict(X).shape == (80,)
    from sklearn.base import clone
    assert clone(m).get_params()["cfg"] == FAST
