"""Contract of the custom steps of studies/P1287 (PCA-based unsupervised feature extraction + LDA)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/P1287")]
from rba4 import Pipe, Stage, splits, transform_fold                     # noqa: E402
from pipeline import SelectOutliers, PCLoadings, LDA, basis, loadings, accuracy_scorer  # noqa: E402


def planted(n=40, p=300, k=12, seed=0):
    """Two groups that differ on k of p features, each sample standardised over the features."""
    g = np.random.default_rng(seed)
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    X = g.normal(size=(n, p))
    X[y == 1, :k] += 3.0
    X = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=0, keepdims=True)
    return X, y, k


def test_loadings_are_the_out_of_sample_projection():
    X, y, _ = planted()
    d, Vt = basis(X)
    f = PCLoadings(3).fit(X)
    L = f.transform(X)
    assert L.shape == (len(X), 3)
    # a row transformed on its own equals its row of the jointly transformed matrix
    assert np.allclose(f.transform(X[5:6]), L[5:6])
    # and it is the projection on the fitted gene-space singular vectors, scaled by the singular value
    assert np.allclose(L, loadings(X, d, Vt)[:, :3])


def test_selection_finds_the_planted_features_and_the_separating_component():
    X, y, k = planted()
    s = SelectOutliers(alpha=0.01).fit(X, y)
    assert set(range(k)) <= set(np.flatnonzero(s.get_support())), "planted features must be selected"
    assert len(s.omega_) >= 1 and s.pc_p_[s.omega_].max() < 0.05
    assert s.transform(X).shape == (len(X), int(s.get_support().sum()))


def test_selection_falls_back_when_no_component_separates():
    g = np.random.default_rng(1)
    X = g.normal(size=(20, 50))
    X = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=0, keepdims=True)
    y = np.array([0] * 10 + [1] * 10)
    s = SelectOutliers(alpha=1e-12, min_k=2).fit(X, y)
    assert len(s.omega_) >= 1
    assert s.get_support().sum() == 2, "min_k keeps the pipeline runnable in a fold with no signal"


def test_lda_matches_sklearn_with_the_same_prior():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    g = np.random.default_rng(2)
    X = np.vstack([g.normal(0, 1, (30, 3)), g.normal(1.2, 1, (30, 3))])
    y = np.array([0] * 30 + [1] * 30)
    ours = LDA([0.5, 0.5]).fit(X, y)
    theirs = LinearDiscriminantAnalysis(priors=[0.5, 0.5], store_covariance=True).fit(X, y)
    assert np.array_equal(ours.predict(X), theirs.predict(X))
    # MASS::lda, which the paper calls, pools with denominator n - n_classes; sklearn divides by n, so the
    # two covariances differ by exactly that factor and only the posteriors' sharpness, not the decision.
    assert np.allclose(ours.S_, theirs.covariance_ * len(y) / (len(y) - 2))
    assert np.allclose(np.argmax(ours.predict_proba(X), 1), np.argmax(theirs.predict_proba(X), 1))


def test_fixed_prior_differs_from_the_empirical_one_when_classes_are_unbalanced():
    g = np.random.default_rng(3)
    X = np.vstack([g.normal(0, 1, (45, 2)), g.normal(0.6, 1, (5, 2))])
    y = np.array([0] * 45 + [1] * 5)
    assert not np.array_equal(LDA([0.5, 0.5]).fit(X, y).predict(X), LDA().fit(X, y).predict(X))


def test_leaky_stage_sees_held_out_rows_and_a_corrected_one_does_not():
    X, y, _ = planted(seed=4)
    pipe = Pipe([Stage("select", SelectOutliers(), leak="L1"),
                 Stage("feat", PCLoadings(2), leak="L3")], LDA([0.5, 0.5]))
    tr, te = splits(y, "stratified", 4, 0)[0]
    _, _, _, leaked = transform_fold(pipe, X, y, tr, te, leaky={"select", "feat"})
    _, _, _, clean = transform_fold(pipe, X, y, tr, te, leaky=set())
    sl, cl = dict(leaked)["select"], dict(clean)["select"]
    assert len(sl.p_) == len(cl.p_) == X.shape[1]
    # the leaky fit used every row, the corrected one only the training rows
    assert np.allclose(sl.p_, SelectOutliers().fit(X, y).p_)
    assert np.allclose(cl.p_, SelectOutliers().fit(X[tr], y[tr]).p_)


@pytest.mark.parametrize("n", [1, 3])
def test_accuracy_scorer_matches_a_hard_threshold(n):
    g = np.random.default_rng(n)
    y = g.integers(0, 2, 50)
    s = g.random(50)
    assert accuracy_scorer(y, s) == pytest.approx(((s > 0.5).astype(int) == y).mean())


def test_both_profiles_are_prepared_with_the_shapes_and_counts_of_table_1():
    """prepare.py must land on exactly the probe and sample counts Table 1 prints for each profile."""
    import pandas as pd
    from prepare import DATASETS
    d = Path("/data/rba4/processed/P1287")
    for acc, spec in DATASETS.items():
        f = d / f"expr_{acc}.pkl"
        if not f.exists():
            pytest.skip(f"{acc} not prepared")
        Z, y = pd.read_pickle(f), pd.read_csv(d / f"labels_{acc}.tsv", sep="\t", index_col=0)["y"].values
        assert Z.shape == spec["shape"][::-1]                      # samples x probes
        assert ((y == 1).sum(), (y == 0).sum()) == spec["counts"]
        assert np.allclose(Z.values.mean(1), 0, atol=1e-10)        # standardised per sample, over probes
        assert np.allclose(Z.values.std(1, ddof=0), 1, atol=1e-3)


def test_each_profile_searches_a_grid_that_contains_its_published_L():
    """Condition A0 is impossible if the published L is outside the grid, so the grids must contain it."""
    from run import DATASETS as RUN_DATASETS
    for acc, spec in RUN_DATASETS.items():
        assert spec["l_published"] in spec["l_grid"], acc
        assert sum(sum(r) for r in spec["published_confusion"]) == spec["published_correct"] + \
            spec["published_confusion"][0][1] + spec["published_confusion"][1][0]
