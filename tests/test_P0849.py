"""Contract of the custom steps of studies/P0849: column-mean filling, the paper's SMOTE, ENN cleaning."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/P0849")]
from sklearn.ensemble import GradientBoostingClassifier                   # noqa: E402
from sklearn.tree import DecisionTreeClassifier                           # noqa: E402
from rba4 import Pipe, Stage, splits, transform_fold                      # noqa: E402
from pipeline import ColMean, EnnFit, Smote, dyn_k, paper_split           # noqa: E402


def table(n=200, p=4, seed=0, minority=40, missing=0.2):
    """Two separated clouds, a rare positive class, and NaN in column 1 of some rows."""
    g = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[g.choice(n, minority, replace=False)] = 1
    X = g.normal(size=(n, p)) + y[:, None] * 1.5
    X[g.random(n) < missing, 1] = np.nan
    return X, y


def pipe(est=None):
    return Pipe([Stage("impute", ColMean([1]), leak="L2"),
                 Stage("balance", Smote(), kind="resample", leak="L5")],
                EnnFit(est if est is not None else DecisionTreeClassifier(random_state=0)))


def test_dynamic_k_follows_the_paper_rule():
    """"smote_k_neighbors = max(1, min(2, min_class_count - 1))"."""
    assert dyn_k(np.array([0] * 500 + [1] * 268)) == 2          # PIMA
    assert dyn_k(np.array([0] * 10 + [1] * 3)) == 2
    assert dyn_k(np.array([0] * 10 + [1] * 2)) == 1
    assert dyn_k(np.array([0] * 10 + [1] * 1)) == 1             # never fails for want of neighbours


def test_colmean_fills_only_the_named_columns_from_the_fitting_rows():
    X, y = table()
    c = ColMean([1]).fit(X)
    Z = c.transform(X)
    assert np.isfinite(Z).all()
    keep = np.isfinite(X)
    assert np.array_equal(Z[keep], X[keep])                     # nothing else is touched
    assert np.isclose(c.mu_[1], np.nanmean(X[:, 1]))
    assert np.allclose(Z[~np.isfinite(X[:, 1]), 1], c.mu_[1])
    # the other reading of the paper's sentence gives a different, smaller, value
    d = ColMean([1], zero_in_mean=True).fit(X)
    assert d.mu_[1] != c.mu_[1] and np.isclose(d.mu_[1], np.nansum(X[:, 1]) / len(X))
    # a column with no missing entry is left exactly as it is in both readings
    assert np.array_equal(ColMean([0]).fit(X).transform(X)[:, 0], X[:, 0])


def test_colmean_fitted_in_a_fold_differs_from_the_global_fit():
    X, y = table(seed=5)
    tr, te = splits(y, "stratified", 5, 0)[0]
    assert ColMean([1]).fit(X).mu_[1] != ColMean([1]).fit(X[tr]).mu_[1]


def test_smote_returns_the_original_rows_first_and_unchanged():
    """The evaluation library asserts this so that it can divide the synthetic rows itself."""
    X, y = table()
    Z = ColMean([1]).fit(X).transform(X)
    Xr, yr = Smote(random_state=0).fit_resample(Z, y)
    assert len(Xr) > len(Z)
    assert np.allclose(Xr[: len(Z)], Z) and np.array_equal(yr[: len(y)], y)
    assert set(np.unique(yr[len(y):])) == {1}                   # the extra rows are all minority
    assert (yr == 0).sum() == (yr == 1).sum()
    assert Smote(random_state=0).fit_resample(Z, np.zeros(len(y), int))[0].shape == Z.shape


def test_enn_edits_both_classes_and_still_fits():
    X, y = table(minority=90)
    Z = ColMean([1]).fit(X).transform(X)
    Xr, yr = Smote(random_state=0).fit_resample(Z, y)
    e = EnnFit(DecisionTreeClassifier(random_state=0)).fit(Xr, yr)
    assert e.n_fit_ < e.n_in_                                   # rows were deleted
    assert len(e.predict(Z)) == len(Z)
    f = EnnFit(DecisionTreeClassifier(random_state=0), enn=False).fit(Xr, yr)
    assert f.n_fit_ == f.n_in_
    # "ENN ... removes samples (from both classes)": with minority points planted inside the majority
    # cloud, sampling_strategy="all" deletes them and the default "auto" leaves them in place
    from imblearn.under_sampling import EditedNearestNeighbours
    g = np.random.default_rng(0)
    Q = np.vstack([g.normal(scale=.3, size=(100, 2)), np.full((40, 2), 3.0), g.normal(scale=.3, size=(5, 2))])
    q = np.array([0] * 100 + [1] * 45)
    a = EditedNearestNeighbours(sampling_strategy="all").fit_resample(Q, q)[1]
    b = EditedNearestNeighbours(sampling_strategy="auto").fit_resample(Q, q)[1]
    assert (a == 1).sum() < (b == 1).sum() == 45


def test_held_out_rows_reach_the_fitted_steps_only_in_the_leaky_arm():
    X, y = table(seed=2)
    tr, te = splits(y, "stratified", 5, 0)[0]
    X2 = X.copy(); X2[te] += 50.0                               # move only the held-out rows
    y2 = y.copy(); y2[te] = 1 - y2[te]                          # and only their labels
    f = lambda A, b, leaky=frozenset(): transform_fold(pipe(), A, b, tr, te, leaky, 0)

    base, moved, relabelled = f(X, y), f(X2, y), f(X, y2)
    for other in (moved, relabelled):
        assert np.array_equal(base[0], other[0]), "the corrected arm must not react to the held-out rows"
        assert np.array_equal(base[1], other[1])
    assert not np.array_equal(f(X, y, {"impute"})[0], f(X2, y, {"impute"})[0])
    assert not np.array_equal(f(X, y, {"balance"})[0], f(X2, y, {"balance"})[0])
    # and in both arms the scored rows are exactly the held-out real rows
    for leaky in (frozenset(), {"impute"}, {"balance"}, {"impute", "balance"}):
        Xtr, ytr, Xte, _ = f(X, y, leaky)
        assert Xte.shape == (len(te), X.shape[1])
        assert len(Xtr) == len(ytr) > len(tr)


def test_paper_split_scores_synthetic_rows_and_drops_part_of_the_real_ones():
    """Condition A0 must behave exactly as the paper describes; A and B must not."""
    X, y = table(n=300, minority=60, seed=3)
    r = paper_split(X, y, [1], GradientBoostingClassifier(n_estimators=10, random_state=0), seed=0)
    assert r["n_balanced"] > 0 and r["n_test"] == len(r["y"])
    assert r["n_real_balanced"] < len(y), "ENN must delete some of the real records"
    assert (~r["real_mask"]).sum() > 0, "the scored part must contain synthetic rows"
    assert r["real_mask"].sum() > 0
    assert abs(r["n_test"] / r["n_balanced"] - 0.2) < 0.02
