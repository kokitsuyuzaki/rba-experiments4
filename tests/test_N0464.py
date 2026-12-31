"""Contract of the custom steps of studies/N0464: ComBat over the two series with and without the AS/Control
label in its design, the limma differential-expression filter, and the LASSO/random-forest hub-gene selector.

The point the study turns on is that `ComBatMerge` separates two things the paper's own call confounds - the
scope of the fit and the content of the design matrix - so the tests below check each of them on its own.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0464")]
from pipeline import ComBatMerge, DropIndex, HubGenes, LimmaDEG, limma_table  # noqa: E402

N, P = 40, 120


def table(seed=0, shift=3.0, effect=1.5):
    """Two series with a platform shift and a real AS/Control difference in the first twelve genes."""
    g = np.random.default_rng(seed)
    y = np.tile([0, 1], N // 2)
    series = np.repeat(["GSE_a", "GSE_b"], N // 2)
    X = g.normal(6, 1, (N, P))
    X[series == "GSE_b"] += shift
    X[y == 1, :12] += effect
    M = np.hstack([np.arange(N, dtype=float)[:, None], X])
    return M, y, series


def test_the_index_column_survives_every_stage_and_is_consumed_by_the_last():
    M, y, series = table()
    Z = ComBatMerge(batch=series, labels=y, supervised=False).fit(M).transform(M)
    assert np.array_equal(Z[:, 0], M[:, 0]), "ComBat must carry the sample index through"
    W = LimmaDEG(lfc=0.5, fdr=0.05, classes=[1, 0], min_k=10).fit(Z, y).transform(Z)
    assert np.array_equal(W[:, 0], M[:, 0]), "the DEG filter must carry the sample index through"
    H = HubGenes(n_hub=5, random_state=0).fit(W, y).transform(W)
    assert H.shape == (N, 5), "the hub stage returns only the hub genes, index column consumed"


def test_the_supervised_design_uses_the_labels_and_design_one_does_not():
    M, y, series = table()
    sup = ComBatMerge(batch=series, labels=y, supervised=True).fit(M).transform(M)
    uns = ComBatMerge(batch=series, labels=y, supervised=False).fit(M).transform(M)
    assert not np.allclose(sup[:, 1:], uns[:, 1:]), "the AS/Control design must change the correction"
    flipped = ComBatMerge(batch=series, labels=1 - y, supervised=False).fit(M).transform(M)
    assert np.allclose(uns[:, 1:], flipped[:, 1:]), "without a design the labels must not enter at all"
    # Flipping a binary label is not a change of design: model.matrix(~label) spans the same column space
    # either way, so the correction is identical and that is correct. A permutation does change it.
    perm = np.random.default_rng(1).permutation(y)
    permuted = ComBatMerge(batch=series, labels=perm, supervised=True).fit(M).transform(M)
    assert np.allclose(sup[:, 1:], ComBatMerge(batch=series, labels=1 - y, supervised=True)
                       .fit(M).transform(M)[:, 1:]), "a flipped binary label spans the same design"
    assert not np.allclose(sup[:, 1:], permuted[:, 1:]), "a permuted label must change the correction"


def test_combat_removes_the_series_shift():
    M, y, series = table(shift=5.0, effect=0.0)
    before = abs(M[series == "GSE_a", 1:].mean() - M[series == "GSE_b", 1:].mean())
    out = ComBatMerge(batch=series, labels=y, supervised=False).fit(M).transform(M)[:, 1:]
    after = abs(out[series == "GSE_a"].mean() - out[series == "GSE_b"].mean())
    assert after < before / 20, (before, after)


def test_combat_is_fitted_only_on_the_rows_it_is_given():
    M, y, series = table()
    tr = np.arange(N - 8)
    a = ComBatMerge(batch=series, labels=y, supervised=False).fit(M[tr])
    Y = M.copy()
    Y[N - 1, 1:] += 40.0                      # change a row outside the fit
    b = ComBatMerge(batch=series, labels=y, supervised=False).fit(Y[tr])
    assert np.allclose(a.alpha_, b.alpha_) and np.allclose(a.sd_, b.sd_)
    assert np.allclose(a.g_, b.g_) and np.allclose(a.d_, b.d_)


def test_a_row_outside_the_fit_is_transformed_by_the_stored_parameters_alone():
    M, y, series = table()
    tr = np.arange(N - 8)
    cb = ComBatMerge(batch=series, labels=y, supervised=False).fit(M[tr])
    whole = cb.transform(M)
    part = cb.transform(M[-8:])
    assert np.allclose(whole[-8:, 1:], part[:, 1:])


def test_combat_refuses_a_series_it_never_saw():
    M, y, series = table()
    only_a = np.flatnonzero(series == "GSE_a")
    cb = ComBatMerge(batch=series, labels=y, supervised=False)
    with pytest.raises(AssertionError):
        cb.fit(M[only_a])                      # one series only: ComBat has nothing to harmonise
    cb = ComBatMerge(batch=series, labels=y, supervised=False).fit(M)
    other = np.where(series == "GSE_a", "GSE_c", series)
    cb2 = ComBatMerge(batch=other, labels=y, supervised=False)
    cb2.__dict__.update({k: v for k, v in cb.__dict__.items() if k.endswith("_")})
    with pytest.raises(AssertionError):
        cb2.transform(M)


def test_the_deg_filter_keeps_the_genes_that_pass_both_of_the_papers_thresholds():
    M, y, series = table(effect=4.0)
    d = LimmaDEG(lfc=0.5, fdr=0.05, classes=[1, 0], min_k=1).fit(M, y)
    p, q, lfc = limma_table(M[:, 1:], y, [1, 0])
    assert np.array_equal(d.get_support(), (q < 0.05) & (np.abs(lfc) > 0.5))
    assert d.get_support()[:12].all(), "the twelve planted genes must pass"
    assert d.n_up_ + d.n_down_ == int(d.get_support().sum())
    assert not d.fallback_


def test_the_deg_filter_falls_back_when_nothing_passes():
    M, y, series = table(effect=0.0)
    d = LimmaDEG(lfc=5.0, fdr=1e-12, classes=[1, 0], min_k=20).fit(M, y)
    assert d.fallback_ and int(d.get_support().sum()) == 20


def test_the_log_fold_change_sign_follows_the_declared_class_order():
    M, y, series = table(effect=2.0)
    _, _, lfc = limma_table(M[:, 1:], y, [1, 0])
    assert (lfc[:12] > 0).all(), "with classes=[1, 0] the AS group is the numerator"
    _, _, back = limma_table(M[:, 1:], y, [0, 1])
    assert np.allclose(lfc, -back)


@pytest.mark.skipif(shutil.which("/data/conda/envs/rba4-r/bin/Rscript") is None,
                    reason="the R environment is not present here")
def test_the_hub_selector_keeps_exactly_n_hub_genes_from_the_lasso_candidates():
    M, y, series = table(effect=2.0)
    h = HubGenes(n_hub=5, random_state=0).fit(M, y)
    assert int(h.get_support().sum()) == 5
    assert h.n_candidates_ >= 5 or int(h.get_support().sum()) == h.n_candidates_
    assert set(np.flatnonzero(h.get_support())) <= set(h.candidates_) or h.n_candidates_ < 5


@pytest.mark.skipif(shutil.which("/data/conda/envs/rba4-r/bin/Rscript") is None,
                    reason="the R environment is not present here")
def test_the_hub_selector_is_fitted_only_on_the_rows_it_is_given():
    M, y, series = table(effect=2.0)
    tr = np.arange(N - 8)
    a = HubGenes(n_hub=5, random_state=0).fit(M[tr], y[tr])
    Y = M.copy()
    Y[-8:, 1:20] += 30.0
    b = HubGenes(n_hub=5, random_state=0).fit(Y[tr], y[tr])
    assert np.array_equal(a.get_support(), b.get_support())


def test_drop_index_removes_the_first_column_only():
    M, y, series = table()
    assert np.allclose(DropIndex().fit(M).transform(M), M[:, 1:])
