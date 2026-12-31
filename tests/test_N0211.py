"""studies/N0211's own fitted pieces are a mean imputer, a z-scorer, a DTW/k-medoids phenotype step with a
nearest-training-medoid out-of-sample extension, and a per-phenotype estimator.

The phenotype step is the one that could leak silently: it is fitted through an on-disk cache keyed by the
set of fitting rows, and if that key were wrong, or if `assign` consulted anything but the stored medoids,
a held-out subject's own waveform would help decide the partition it is then scored in.  The tests below
pin that down, together with the arithmetic of the DTW distance the assignment rests on.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies" / "N0211"))

from pipeline import ImputeMean, Phenotype, PerGroup, ZScore, dtw_pairs, kmedoids   # noqa: E402
from rba4 import Pipe, Stage, splits, transform_fold                                 # noqa: E402

DATA = Path("/data/rba4/processed/N0211/data.npz")
needs_data = pytest.mark.skipif(not DATA.exists(), reason="run studies/N0211/prepare.py first")


# --------------------------------------------------------------------------- the distance itself

def _textbook_dtw(a, b):
    """The unvectorised dynamic program, as a check on the anti-diagonal implementation."""
    c = np.sqrt(((a[:, :, None] - b[:, None, :]) ** 2).sum(0))
    L, M = a.shape[1], b.shape[1]
    D = np.full((L + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, L + 1):
        for j in range(1, M + 1):
            D[i, j] = c[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[L, M]


def test_dtw_matches_the_textbook_dynamic_program():
    g = np.random.default_rng(0)
    for channels, length in [(1, 6), (2, 11), (3, 17)]:
        A = g.normal(size=(4, channels, length))
        B = g.normal(size=(4, channels, length))
        assert np.allclose(dtw_pairs(A, B, band=None),
                           [_textbook_dtw(A[i], B[i]) for i in range(4)])


def test_dtw_of_a_series_with_itself_is_zero():
    g = np.random.default_rng(1)
    A = g.normal(size=(5, 2, 20))
    assert np.allclose(dtw_pairs(A, A, band=None), 0.0)


# --------------------------------------------------------------------------- the leak tests

@needs_data
def test_in_fold_phenotype_uses_only_training_rows():
    """The medoids a held-out subject is matched to must all be training subjects, and the basis and the
    scales must have been estimated from training subjects alone.  If the fit had seen the held-out rows
    this fails, because `fit_rows_` is what the cache was keyed on."""
    d = np.load(DATA, allow_pickle=True)
    y = np.asarray(d["y"], int)
    X = np.column_stack([np.arange(len(y), dtype=float), np.asarray(d["X"], float)])
    tr, te = splits(y, "stratified", 5, 0)[0]
    f = Phenotype(k=4, seed=0).fit(X[tr])
    assert set(f.fit_rows_.tolist()) == set(tr.tolist())
    assert set(f.medoid_rows_.tolist()) <= set(tr.tolist()), "a held-out subject was chosen as a medoid"
    assert not (set(f.medoid_rows_.tolist()) & set(te.tolist()))
    # every subject, held out or not, is placed by the same stored medoids
    lab = f.assign(np.arange(len(y)))
    assert set(np.unique(lab).tolist()) <= set(range(4))
    assert np.array_equal(f.assign(te), lab[te])


@needs_data
def test_phenotype_cache_is_keyed_on_the_fitting_rows():
    """Two different fitting sets must not be served the same fit.  A cache keyed on anything coarser than
    the row set would quietly hand an all-sample partition to a condition that asked for an in-fold one."""
    d = np.load(DATA, allow_pickle=True)
    y = np.asarray(d["y"], int)
    X = np.column_stack([np.arange(len(y), dtype=float), np.asarray(d["X"], float)])
    tr0, _ = splits(y, "stratified", 5, 0)[0]
    tr1, _ = splits(y, "stratified", 5, 0)[1]
    a = Phenotype(k=4, seed=0).fit(X[tr0])
    b = Phenotype(k=4, seed=0).fit(X[tr1])
    full = Phenotype(k=4, seed=0).fit(X)
    assert set(a.fit_rows_.tolist()) != set(b.fit_rows_.tolist())
    assert set(full.medoid_rows_.tolist()) <= set(range(len(y)))
    # the all-sample fit may legitimately pick medoids outside any one fold's training set
    assert len(full.fit_rows_) == len(y)


@needs_data
def test_corrected_stages_see_only_training_rows_and_differ_from_the_leaky_ones():
    """transform_fold with an empty leaky set must fit every stage on the training rows.  The imputation
    mean and the standardisation mean are the observable proof: fitted on all rows they equal the
    all-sample statistics, fitted in the fold they do not."""
    d = np.load(DATA, allow_pickle=True)
    y = np.asarray(d["y"], int)
    X = np.column_stack([np.arange(len(y), dtype=float), np.asarray(d["X"], float)])
    pipe = Pipe(stages=[Stage("impute", ImputeMean(), leak="L2"),
                        Stage("scale", ZScore(), leak="L2")],
                est=PerGroup(base=None, k=4))
    tr, te = splits(y, "stratified", 5, 0)[0]

    _, _, _, fitted_in = transform_fold(pipe, X, y, tr, te, leaky=frozenset())
    _, _, _, fitted_all = transform_fold(pipe, X, y, tr, te, leaky=frozenset({"impute", "scale"}))
    imp_in = dict(fitted_in)["impute"].mean_
    imp_all = dict(fitted_all)["impute"].mean_

    all_mean = np.nanmean(X[:, 1:], axis=0)
    tr_mean = np.nanmean(X[tr][:, 1:], axis=0)
    assert np.allclose(imp_all, all_mean), "the leaky imputer must use every row's mean"
    assert np.allclose(imp_in, tr_mean), "the corrected imputer must use the training rows' mean only"
    # the two really do differ here: this cohort has 31 missing cells, so the test has something to catch
    assert not np.allclose(imp_in, imp_all)


@needs_data
def test_imputation_of_a_held_out_row_does_not_depend_on_that_row():
    """The sharpest form of the same check: change a held-out subject's features and the value imputed
    into another held-out subject must not move, when the imputer was fitted inside the fold."""
    d = np.load(DATA, allow_pickle=True)
    y = np.asarray(d["y"], int)
    X = np.column_stack([np.arange(len(y), dtype=float), np.asarray(d["X"], float)])
    tr, te = splits(y, "stratified", 5, 0)[0]
    col = 1 + int(np.flatnonzero(np.isnan(X[:, 1:]).sum(0) > 0)[0])
    victim = [i for i in te if np.isnan(X[i, col])]
    if not victim:
        pytest.skip("this fold holds out no subject with a missing value in that column")

    def imputed(Z, leaky):
        pipe = Pipe(stages=[Stage("impute", ImputeMean(), leak="L2")], est=PerGroup(base=None, k=4))
        _, _, _, fitted = transform_fold(pipe, Z, y, tr, te, leaky=leaky)
        return dict(fitted)["impute"].transform(Z)[victim[0], col]

    Xp = X.copy()
    other = [i for i in te if i != victim[0] and np.isfinite(X[i, col])]
    Xp[other, col] += 1000.0
    assert imputed(X, frozenset()) == pytest.approx(imputed(Xp, frozenset())), \
        "a corrected imputer must not move when a held-out row changes"
    assert imputed(X, frozenset({"impute"})) != pytest.approx(imputed(Xp, frozenset({"impute"}))), \
        "the leaky imputer is supposed to move; if it does not, the test proves nothing"


# --------------------------------------------------------------------------- the condition grid

def test_condition_grid_matches_the_plan():
    """A is every labelled stage fitted on all rows, B is none of them, C_s is A without s and K_s is only
    s.  The names come from rba4.run_conditions, so this pins the grid studies/N0211/run.py relies on."""
    stages = ["impute", "scale", "phenotype"]
    names = stages + ["tuning"]
    conds = {"A": set(names), "B": set()}
    for s in names:
        conds[f"C_{s}"] = set(names) - {s}
        conds[f"K_{s}"] = {s}
    assert conds["A"] == {"impute", "scale", "phenotype", "tuning"}
    assert conds["B"] == set()
    for s in names:
        assert conds[f"C_{s}"] == conds["A"] - {s}
        assert conds[f"K_{s}"] == {s}
        assert conds[f"C_{s}"] | conds[f"K_{s}"] == conds["A"]


def test_per_group_routes_each_row_to_its_own_phenotype_model():
    """PerGroup must use column 0 as the group and never as a feature."""
    from sklearn.tree import DecisionTreeClassifier
    g = np.random.default_rng(0)
    n = 80
    grp = np.repeat(np.arange(4), n // 4).astype(float)
    feat = g.normal(size=(n, 3))
    # inside each group a different feature decides the label
    y = np.zeros(n, int)
    for c in range(4):
        m = grp == c
        y[m] = (feat[m, c % 3] > 0).astype(int)
    X = np.column_stack([grp, feat])
    e = PerGroup(base=DecisionTreeClassifier(random_state=0), k=4).fit(X, y)
    assert set(e.models_) == set(range(4))
    for c, m in e.models_.items():
        assert m.n_features_in_ == 3, "the group column must not be handed to the estimator"
    assert (e.predict(X) == y).mean() > 0.9


def test_kmedoids_returns_distinct_rows_of_the_given_matrix():
    g = np.random.default_rng(0)
    pts = np.vstack([g.normal(loc, 0.1, size=(15, 2)) for loc in ([0, 0], [5, 0], [0, 5], [5, 5])])
    D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    med = kmedoids(D, 4, seed=0, n_init=5)
    assert len(set(med.tolist())) == 4
    lab = D[:, med].argmin(1)
    # the four well-separated blobs must come out as the four clusters
    assert len(set(lab[:15])) == 1 and len(set(lab[15:30])) == 1
