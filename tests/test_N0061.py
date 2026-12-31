"""Contract of the custom steps of studies/N0061: the TCGAbiolinks normalisation, the quantile gene filter,
ComBat on year of diagnosis and the Spearman outlier rule."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0061")]
from pipeline import ComBatYear, GCQuantNorm, QuantileFilter, Voom, gc_bins, spearman_outliers  # noqa: E402

N, P = 24, 300


def table(seed=0):
    g = np.random.default_rng(seed)
    C = g.poisson(np.outer(g.lognormal(0, 0.5, N), g.lognormal(3, 1, P))).astype(float)
    X = np.hstack([np.arange(N, dtype=float)[:, None], C])
    gc = g.uniform(0.25, 0.75, P)
    y = np.tile([0, 1], N // 2)
    year = np.repeat([2006, 2007, 2008, 2009], N // 4)
    return X, gc, y, year


def test_gc_bins_are_equal_sized_and_cover_every_gene():
    _, gc, _, _ = table()
    b = gc_bins(gc, 10)
    assert len(b) == len(gc) and set(np.unique(b)) <= set(range(10))
    counts = np.bincount(b, minlength=10)
    assert counts.sum() == len(gc) and counts.max() - counts.min() <= 1


def test_normalisation_of_one_sample_does_not_depend_on_the_others():
    X, gc, _, _ = table()
    n = GCQuantNorm(gc=gc).fit(X)
    whole = n.transform(X)
    part = n.transform(X[:7])
    assert np.allclose(whole[:7, 1:], part[:, 1:], atol=1e-8)
    assert np.array_equal(whole[:, 0], X[:, 0]), "the sample index column must survive"


def test_normalisation_is_fitted_only_on_the_rows_it_is_given():
    X, gc, _, _ = table()
    tr = np.arange(N - 6)
    a = GCQuantNorm(gc=gc).fit(X[tr])
    Y = X.copy()
    Y[N - 1, 1:] *= 11
    b = GCQuantNorm(gc=gc).fit(Y[tr])
    assert np.allclose(a.reference_, b.reference_) and np.isclose(a.mean_uq_, b.mean_uq_)


def test_quantile_filter_keeps_the_genes_above_the_quantile_of_the_row_means():
    X, gc, _, _ = table()
    f = QuantileFilter(0.25).fit(X)
    m = X[:, 1:].mean(0)
    assert np.array_equal(f.get_support(), m > np.quantile(m, 0.25))
    assert f.transform(X).shape == (N, 1 + int(f.get_support().sum()))


def test_voom_is_a_per_sample_transform():
    X, gc, _, _ = table()
    v = Voom().fit(X)
    whole, part = v.transform(X), v.transform(X[3:8])
    assert np.allclose(whole[3:8, 1:], part[:, 1:])


def test_combat_with_the_subtype_design_uses_the_labels_and_without_it_does_not():
    X, gc, y, year = table()
    Z = Voom().fit(X).transform(X)
    sup = ComBatYear(batch=year, labels=y, supervised=True).fit(Z).transform(Z)
    uns = ComBatYear(batch=year, labels=y, supervised=False).fit(Z).transform(Z)
    assert not np.allclose(sup[:, 1:], uns[:, 1:]), "the supervised design must change the correction"
    flipped = ComBatYear(batch=year, labels=1 - y, supervised=False).fit(Z).transform(Z)
    assert np.allclose(uns[:, 1:], flipped[:, 1:]), "without a design the labels must not enter"


def test_combat_removes_the_year_shift():
    g = np.random.default_rng(2)
    year = np.repeat([2006, 2007, 2008, 2009], N // 4)
    Z = g.normal(0, 1, (N, P)) + np.where(year == 2006, 4.0, 0.0)[:, None]
    Zi = np.hstack([np.arange(N, dtype=float)[:, None], Z])
    y = np.tile([0, 1], N // 2)
    out = ComBatYear(batch=year, labels=y, supervised=False).fit(Zi).transform(Zi)[:, 1:]
    before = abs(Z[year == 2006].mean() - Z[year != 2006].mean())
    after = abs(out[year == 2006].mean() - out[year != 2006].mean())
    assert after < before / 4


def test_spearman_outliers_flags_a_deliberately_discordant_sample():
    g = np.random.default_rng(3)
    base = g.lognormal(3, 1, P)
    C = np.vstack([base * g.lognormal(0, 0.05, P) for _ in range(N)])
    C[0] = g.permutation(base)                      # one sample with no relation to the rest
    m, out = spearman_outliers(C.T, 0.6)
    assert len(m) == N and out[0] and not out[1:].any()
