"""N0428: the four fitted steps and what each condition is allowed to see.

`pipeline` is imported at module level on purpose. A leakage test that only imports inside a function passes
in isolation and silently does nothing in a whole-suite run; that was a real defect in this audit.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0428")]

import pipeline  # noqa: E402
from pipeline import (ENSEMBLES, PUBLISHED_CELL, SAMPLERS, EnsembleChoice, MinMax, OverSampler,  # noqa: E402
                      accuracy_scorer, grid)
from rba4 import Pipe, Stage, splits  # noqa: E402
from rba4.core import oof, transform_fold  # noqa: E402
from rba4.steps import ProjPCA  # noqa: E402

RAW = Path("/data/rba4/raw/N0428/Leukemia_GSE9476.csv")
LEAKY = frozenset({"minmax", "smote", "pca"})


def toy(n=60, p=40, seed=0):
    r = np.random.default_rng(seed)
    y = np.array(["a"] * 26 + ["b"] * 10 + ["c"] * 10 + ["d"] * 8 + ["e"] * (n - 54))
    X = r.normal(size=(len(y), p)) + (y == "a")[:, None]
    return X, y


def pipe(kind="svm_smote", which="rf", with_grid=False):
    p = Pipe([Stage("minmax", MinMax(), leak="L2"),
              Stage("smote", OverSampler(kind=kind), "resample", leak="L5"),
              Stage("pca", ProjPCA(n_components=5), leak="L3")], EnsembleChoice(which=which))
    if with_grid:
        p.grid = grid()
        p.scorer = accuracy_scorer
        p.inner = 3
    return p


# ---------------------------------------------------------------- the fitted steps

def test_minmax_fitted_on_training_rows_only_and_held_out_rows_may_leave_the_unit_interval():
    X, _ = toy()
    m = MinMax().fit(X[:40])
    assert np.allclose(m.transform(X[:40]).min(0), 0) and np.allclose(m.transform(X[:40]).max(0), 1)
    Z = m.transform(X[40:])
    assert Z.min() < 0 or Z.max() > 1, "a held-out row that never exceeds the training extremes is suspicious"


def test_minmax_on_all_samples_differs_from_minmax_in_fold():
    X, _ = toy()
    assert not np.allclose(MinMax().fit(X).transform(X[40:]), MinMax().fit(X[:40]).transform(X[40:]))


def test_minmax_range_is_never_zero():
    X, _ = toy()
    X[:, 0] = 3.0
    m = MinMax().fit(X)
    assert np.all(m.range_ > 0) and np.all(np.isfinite(m.transform(X)))


def test_every_sampler_returns_the_original_rows_first_and_balances_the_classes():
    X, y = toy()
    for kind in SAMPLERS:
        o = OverSampler(kind=kind)
        Xr, yr = o.fit_resample(X, y)
        assert np.allclose(Xr[: len(X)], X), f"{kind} reordered the original rows"
        assert np.array_equal(yr[: len(y)], y), f"{kind} reordered the original labels"
        n0 = np.unique(y, return_counts=True)[1]
        n = np.unique(yr, return_counts=True)[1]
        assert np.all(n >= n0), f"{kind} lost rows from a class"
        if kind == "none":
            assert np.array_equal(n, n0)
        else:
            # "the quantity of training samples for every class across all datasets is adjusted to match the
            # highest counts of the majority classes in the original datasets" is the paper's description.
            # Two of the samplers it names do not do that in imbalanced-learn, the tool the paper cites:
            # KMeansSMOTE overshoots by a row or two when it spreads new points over clusters, and SVM-SMOTE
            # - the setting the headline result uses - generates only from support vectors near the class
            # border and routinely stops short of the majority count. Both are recorded in notes.md as a
            # discrepancy between the paper's sentence and its tool, not corrected here; what the test
            # enforces is that every minority class grew and no class overshot by much.
            assert np.all(n[n0 < n0.max()] > n0[n0 < n0.max()]), kind
            assert n.max() <= n0.max() + 5, kind


def test_sampler_records_whether_it_had_to_retract_to_a_smaller_neighbourhood():
    X, y = toy(n=24)
    y = np.array(["a"] * 16 + ["b"] * 6 + ["c"] * 2)
    X = X[: len(y)]
    o = OverSampler(kind="svm_smote")
    o.fit_resample(X, y)
    assert o.fallback_ in ("", "svm_smote_smaller_k", "duplicate")


def test_pca_components_come_from_the_training_rows_only():
    X, y = toy()
    tr, te = np.arange(40), np.arange(40, 60)
    p = pipe()
    a = transform_fold(p, X, y, tr, te, LEAKY, 0)[2]        # leaky: fitted on all 60
    b = transform_fold(p, X, y, tr, te, frozenset(), 0)[2]  # honest: fitted on the 40
    assert a.shape == b.shape and not np.allclose(a, b)


def test_held_out_rows_never_enter_any_fitted_step_under_condition_B():
    """Changing a held-out row must not move any *other* held-out row's features when nothing leaks."""
    X, y = toy()
    tr, te = np.arange(40), np.arange(40, 60)
    p = pipe()
    base = transform_fold(p, X, y, tr, te, frozenset(), 0)[2]
    X2 = X.copy()
    X2[te[1:]] += 7.0
    moved = transform_fold(p, X2, y, tr, te, frozenset(), 0)[2]
    assert np.allclose(base[0], moved[0]), "a held-out row's features depended on the other held-out rows"
    leaked = transform_fold(p, X2, y, tr, te, LEAKY, 0)[2]
    ref = transform_fold(p, X, y, tr, te, LEAKY, 0)[2]
    assert not np.allclose(leaked[0], ref[0]), "the leaky arm should be exactly what does depend on them"


def test_synthetic_rows_never_reach_the_evaluated_set():
    """However the oversampler is fitted, the rows that get scored are the real held-out rows and only those."""
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    for leaky in (LEAKY, frozenset()):
        r = oof(pipe(), X, y, folds, leaky, 0)
        assert len(r["index"]) == len(X)
        assert sorted(r["index"]) == list(range(len(X)))
        assert np.array_equal(r["y"], y[r["index"]])


def test_A_and_B_score_exactly_the_same_samples():
    X, y = toy()
    folds = splits(y, "stratified", 5, 0)
    a = oof(pipe(), X, y, folds, LEAKY, 0)
    b = oof(pipe(), X, y, folds, frozenset(), 0)
    assert np.array_equal(a["index"], b["index"]) and np.array_equal(a["y"], b["y"])


# ---------------------------------------------------------------- the model-choice step

def test_the_grid_is_the_thirty_six_cells_of_table_4():
    g = grid()
    assert len(SAMPLERS) == 6 and len(ENSEMBLES) == 6
    assert len(g["smote__kind"]) * len(g["est__which"]) == 36
    assert PUBLISHED_CELL == ("svm_smote", "rf") and PUBLISHED_CELL[0] in SAMPLERS


def test_every_ensemble_fits_and_gives_one_score_column_per_class():
    X, y = toy(p=10)
    for which in ENSEMBLES:
        e = EnsembleChoice(which=which).fit(X, y)
        P = e.predict_proba(X)
        assert P.shape == (len(y), len(np.unique(y))), which
        assert set(e.predict(X)) <= set(np.unique(y)), which


def test_nested_selection_never_reads_the_outer_test_fold():
    """With the model choice inside the folds, perturbing the test fold must not change which cell is chosen."""
    X, y = toy(p=10)
    folds = splits(y, "stratified", 5, 0)
    p = pipe(with_grid=True)
    chosen = oof(p, X, y, folds, frozenset(), 0, nested=True)["params"]
    X2 = X.copy()
    X2[folds[0][1]] += 9.0
    p2 = pipe(with_grid=True)
    chosen2 = oof(p2, X2, y, folds, frozenset(), 0, nested=True)["params"]
    assert chosen[0] == chosen2[0], "the inner selection of fold 0 saw fold 0's test rows"


# ---------------------------------------------------------------- the real dataset

@pytest.mark.skipif(not RAW.exists(), reason="CuMiDa leukaemia matrix not downloaded")
def test_the_real_matrix_matches_the_papers_table_2():
    import pandas as pd
    d = pd.read_csv(RAW)
    assert d.shape == (64, 22285)
    counts = dict(zip(*np.unique(d["type"], return_counts=True)))
    assert counts == {"AML": 26, "Bone_Marrow": 10, "Bone_Marrow_CD34": 8, "PB": 10, "PBSC_CD34": 10}


@pytest.mark.skipif(not RAW.exists(), reason="CuMiDa leukaemia matrix not downloaded")
def test_published_accuracies_are_exact_fractions_of_the_sixty_four_real_samples():
    """Table 4 is scored on the 64 original samples, not on the oversampled 130.

    Every entry is k/64 to two decimals and none is a k/130; that is the arithmetic that keeps the
    resampling leak (L5) from being established from the text alone. See notes.md.
    """
    for pct in (100.00, 98.44, 95.31, 92.19, 89.06, 78.12, 75.00, 65.62):
        k = round(pct / 100 * 64)
        assert round(100 * k / 64, 2) == pct, (pct, k)
    # the same two-decimal figures are not reachable as a count out of the oversampled 130 rows
    reachable = {round(100 * k / 130, 2) for k in range(131)}
    for pct in (98.44, 95.31, 92.19, 89.06, 78.12, 65.62):
        assert pct not in reachable, pct
