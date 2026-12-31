"""Contract of the custom steps of studies/N0516: the per-column LocalOutlierFactor with mean imputation, the
MinMax scaler, and the XGBoost top-k feature selector.

Two things these tests exist to hold. First, that the step the released code applies with `fit_predict` - which
has no out-of-sample form - is here fitted with `novelty=True` so that a held-out cell can be put through the
rule the training cells produced, and that the fitted statistics really do come from the fitting rows alone.
Second, that the memo cache in `pipeline.CACHE`, which exists only so that the five feature counts of the grid
do not each pay for the same 151 LOF fits, changes nothing about the answer.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0516")]
from pipeline import CACHE, MinMax, OutlierImpute, TopKByXGB, xgb  # noqa: E402

N, P = 260, 12


def table(seed=0):
    g = np.random.default_rng(seed)
    X = g.normal(0, 1, (N, P))
    y = (g.random(N) < 0.33).astype(int)
    X[y == 1, :3] += 2.0
    X[0, 6] = 60.0                       # one unmistakable outlier, past OutlierImpute's skipped columns
    X[1, 9] = -40.0
    return X, y


def test_the_outlier_step_replaces_a_wild_value_with_the_features_mean():
    X, y = table()
    o = OutlierImpute(n_neighbors=50).fit(X)
    Z = o.transform(X)
    assert Z[0, 6] != X[0, 6] and abs(Z[0, 6]) < 5, Z[0, 6]
    assert Z[1, 9] != X[1, 9] and abs(Z[1, 9]) < 5, Z[1, 9]
    assert Z.shape == X.shape


def test_the_first_five_columns_are_left_alone_as_the_released_loop_leaves_them():
    """The released DataTransform loops over x.iloc[:, 5:], so five real features get no outlier handling.

    Reproducing that is what makes the reconstruction match the authors' deposited design matrices exactly
    (1.8e-15 against released_X_train.csv), so it is pinned here rather than treated as an implementation
    detail. It is held identical in every condition, so no Delta depends on it.
    """
    X, y = table()
    wild = X.copy()
    wild[0, 0] = 999.0                   # a value no outlier detector could miss, in a skipped column
    o = OutlierImpute(n_neighbors=50).fit(wild)
    assert o.transform(wild)[0, 0] == 999.0
    assert np.isnan(o.mean_[:5]).all() and np.isfinite(o.mean_[5:]).all()
    # with the skip switched off it is caught, which is what says the skip is doing the work
    assert OutlierImpute(n_neighbors=50, skip=0).fit(wild).transform(wild)[0, 0] != 999.0


def test_the_outlier_step_is_fitted_only_on_the_rows_it_is_given():
    X, y = table()
    tr = np.arange(N - 40)
    a = OutlierImpute(n_neighbors=50).fit(X[tr])
    Y = X.copy()
    Y[-40:] *= 7.0
    b = OutlierImpute(n_neighbors=50).fit(Y[tr])
    assert np.allclose(a.mean_, b.mean_, equal_nan=True), "the means must come from the fitting rows"


def test_a_row_outside_the_fit_goes_through_the_rule_the_fitting_rows_produced():
    X, y = table()
    tr = np.arange(N - 40)
    o = OutlierImpute(n_neighbors=50).fit(X[tr])
    whole = o.transform(X)
    part = o.transform(X[-40:])
    assert np.allclose(whole[-40:], part)


def test_the_legacy_form_refits_on_whatever_it_is_shown_and_the_novelty_form_does_not():
    X, y = table()
    tr = np.arange(N - 40)
    leg = OutlierImpute(n_neighbors=50, legacy=True).fit(X[tr])
    a = leg.transform(X[tr])
    b = leg.transform(X)[: len(tr)]
    assert not np.allclose(a, b), "fit_predict re-decides outliers from the matrix it is handed"
    nov = OutlierImpute(n_neighbors=50).fit(X[tr])
    assert np.allclose(nov.transform(X[tr]), nov.transform(X)[: len(tr)])


def test_the_scaler_statistics_come_from_the_fitting_rows():
    X, y = table()
    tr = np.arange(N - 40)
    s = MinMax().fit(X[tr])
    Z = s.transform(X[tr])
    assert Z.min() >= -1e-12 and Z.max() <= 1 + 1e-12
    out = s.transform(X[-40:] * 3.0 + 10.0)
    assert out.max() > 1.0, "rows outside the fit are not re-scaled into [0, 1]"


def test_the_top_k_selector_keeps_k_features_and_ranks_the_informative_ones_first():
    X, y = table()
    sel = TopKByXGB(k=4, random_state=0).fit(X, y)
    assert int(sel.get_support().sum()) == 4
    assert sel.transform(X).shape == (N, 4)
    assert sel.get_support()[:3].sum() >= 2, "the three planted features should dominate the ranking"


def test_the_top_k_selector_uses_the_labels_and_only_the_rows_it_is_given():
    X, y = table()
    a = TopKByXGB(k=4, random_state=0).fit(X, y).get_support()
    b = TopKByXGB(k=4, random_state=0).fit(X, np.random.default_rng(5).permutation(y)).get_support()
    assert not np.array_equal(a, b), "it is a supervised step"
    tr = np.arange(N - 40)
    c = TopKByXGB(k=4, random_state=0).fit(X[tr], y[tr]).get_support()
    Y = X.copy()
    Y[-40:, 7] += 50.0
    d = TopKByXGB(k=4, random_state=0).fit(Y[tr], y[tr]).get_support()
    assert np.array_equal(c, d)


def test_k_larger_than_the_feature_count_keeps_every_feature():
    X, y = table()
    assert int(TopKByXGB(k=P + 99, random_state=0).fit(X, y).get_support().sum()) == P


def test_the_memo_cache_changes_nothing():
    X, y = table()
    CACHE.clear()
    cold_o = OutlierImpute(n_neighbors=50).fit(X).transform(X)
    cold_r = TopKByXGB(k=5, random_state=0).fit(X, y).importance_
    n = len(CACHE)
    assert n > 0, "the cache must actually be used"
    warm_o = OutlierImpute(n_neighbors=50).fit(X).transform(X)
    warm_r = TopKByXGB(k=5, random_state=0).fit(X, y).importance_
    assert np.allclose(cold_o, warm_o) and np.allclose(cold_r, warm_r)
    assert len(CACHE) == n, "a repeat of the same computation must not add entries"
    CACHE.clear()
    assert np.allclose(cold_o, OutlierImpute(n_neighbors=50).fit(X).transform(X))


def test_a_transform_result_is_not_shared_between_callers():
    X, y = table()
    o = OutlierImpute(n_neighbors=50).fit(X)
    a = o.transform(X)
    a[0, 0] = 12345.0
    b = o.transform(X)
    assert b[0, 0] != 12345.0, "the cache must hand out a copy"


def test_the_estimator_is_the_papers_xgboost_with_one_setting_everywhere():
    a, b = xgb(random_state=1), xgb(random_state=2)
    pa, pb = a.get_params(), b.get_params()
    assert pa["n_estimators"] == pb["n_estimators"] and pa["max_depth"] == pb["max_depth"]
    assert pa["random_state"] != pb["random_state"]
    X, y = table()
    assert (xgb(random_state=0).fit(X, y).predict(X) == y).mean() > 0.9
