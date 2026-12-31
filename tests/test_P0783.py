"""Contract of the custom step of studies/P0783: the Relief feature ranking and its directory cache."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/P0783")]
from skrebate import ReliefF                                              # noqa: E402
from sklearn.ensemble import RandomForestClassifier                       # noqa: E402
from rba4 import Pipe, Stage, splits, transform_fold                      # noqa: E402
import pipeline                                                           # noqa: E402
from pipeline import FastReliefF, ReliefRank                              # noqa: E402

PROC = Path("/data/rba4/processed/P0783")


def toy(n=160, p=12, seed=0):
    """Three informative columns and nine noise columns, with a rare positive class."""
    g = np.random.default_rng(seed)
    y = (g.random(n) < 0.2).astype(int)
    X = g.random((n, p))
    X[:, 3] = np.clip(0.5 + 0.35 * y + g.normal(scale=0.08, size=n), 0, 1)
    X[:, 7] = np.clip(0.5 - 0.30 * y + g.normal(scale=0.10, size=n), 0, 1)
    X[:, 1] = np.clip(0.5 + 0.20 * y + g.normal(scale=0.15, size=n), 0, 1)
    return X, y


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE", tmp_path / "relief")
    return tmp_path / "relief"


def test_relief_rank_is_skrebate_relieff_with_its_defaults(cache):
    X, y = toy()
    r = ReliefRank(k=4, n_neighbors=20).fit(X, y)
    w = ReliefF(n_neighbors=20, n_jobs=1).fit(X, y).feature_importances_
    assert np.allclose(r.w_, w, rtol=0, atol=1e-12), "the vectorised scoring must agree with skrebate's own"
    assert list(r.order_) == list(np.argsort(-r.w_, kind="stable"))
    assert r.get_support().sum() == 4
    assert set(np.flatnonzero(r.get_support())) == set(np.argsort(-w, kind="stable")[:4])
    assert r.transform(X).shape == (len(X), 4)
    assert {3, 7} <= set(np.flatnonzero(r.get_support())), "the planted columns must rank high"
    assert ReliefRank(k=0, n_neighbors=20).fit(X, y).get_support().sum() == 1   # never an empty matrix


def test_the_cache_is_keyed_by_the_fitting_rows_and_changes_nothing(cache):
    X, y = toy(seed=2)
    a = ReliefRank(k=3, n_neighbors=20).fit(X, y)
    assert len(list(cache.glob("*.npy"))) == 1
    b = ReliefRank(k=5, n_neighbors=20).fit(X, y)                 # same rows, other k: one cache entry
    assert np.allclose(a.w_, b.w_) and len(list(cache.glob("*.npy"))) == 1
    ReliefRank(k=3, n_neighbors=20).fit(X[:120], y[:120])         # other rows: a new entry
    ReliefRank(k=3, n_neighbors=21).fit(X, y)                     # other setting: a new entry
    assert len(list(cache.glob("*.npy"))) == 3
    y2 = 1 - y
    ReliefRank(k=3, n_neighbors=20).fit(X, y2)                    # other labels: a new entry
    assert len(list(cache.glob("*.npy"))) == 4


def test_a_ranking_fitted_in_a_fold_differs_from_the_one_fitted_on_everything(cache):
    X, y = toy(seed=3)
    tr, te = splits(y, "stratified", 10, 0)[0]
    g = ReliefRank(k=6, n_neighbors=20).fit(X, y).order_
    f = ReliefRank(k=6, n_neighbors=20).fit(X[tr], y[tr]).order_
    assert list(g) != list(f), "if these agreed the conditions could not differ"


def test_held_out_labels_reach_the_ranking_only_in_the_leaky_arm(cache):
    X, y = toy(seed=4)
    tr, te = splits(y, "stratified", 10, 0)[0]
    y2 = y.copy(); y2[te] = 1 - y2[te]
    p = Pipe([Stage("relief", ReliefRank(k=5, n_neighbors=20), leak="L1")], RandomForestClassifier(random_state=0))
    f = lambda b, leaky=frozenset(): transform_fold(p, X, b, tr, te, leaky, 0)
    assert np.array_equal(f(y)[0], f(y2)[0]), "the corrected arm must not see the held-out labels"
    assert not np.array_equal(f(y, {"relief"})[0], f(y2, {"relief"})[0])
    for leaky in (frozenset(), {"relief"}):
        Xtr, ytr, Xte, _ = f(y, leaky)
        assert Xtr.shape == (len(tr), 5) and Xte.shape == (len(te), 5) and len(ytr) == len(tr)


def test_the_vectorised_relieff_finds_skrebates_own_neighbours(cache):
    """The neighbour sets are identical; only the order of the floating-point sums differs."""
    class Loop(ReliefF):                      # skrebate deletes the distance array after fitting, so the
        def _run_algorithm(self):             # neighbour sets have to be kept while it is still there
            self.nn_ = [self._find_neighbors(i) for i in range(self._datalen)]
            return super()._run_algorithm()

    class Fast(FastReliefF):
        def _run_algorithm(self):
            self.nn_ = self._all_neighbors()
            return super()._run_algorithm()

    X, y = toy(n=200, seed=5)
    f = Fast(n_neighbors=15, n_jobs=1).fit(X, y)
    s = Loop(n_neighbors=15, n_jobs=1).fit(X, y)
    assert [list(v) for v in f.nn_] == [list(v) for v in s.nn_]
    assert np.allclose(f.feature_importances_, s.feature_importances_, rtol=0, atol=1e-12)


@pytest.mark.skipif(not (PROC / "class1.npz").exists(), reason="run studies/P0783/prepare.py first")
def test_the_published_relief_order_is_reproduced():
    """The paper does not name the Relief variant; this is the evidence that skrebate's defaults are it."""
    pub = json.loads((ROOT / "studies/P0783/published_relief_order.json").read_text())
    for name, exact in (("class1", True), ("class123", True)):
        z = np.load(PROC / f"{name}.npz", allow_pickle=True)
        order = ReliefRank(k=1).fit(z["X"].astype(float), z["y"].astype(int)).order_
        want = pub[name]["order"]
        assert list(map(int, order[: len(want)])) == list(want), name
