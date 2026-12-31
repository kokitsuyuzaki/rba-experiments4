"""Contract of the custom steps of studies/N0097: quantile normalisation, the presence filter, the
four-test vote and the per-time-point decision-tree chain."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0097")]
from pipeline import (C45Chain, PresenceFilter, QuantileNorm, est_s0,     # noqa: E402
                      vote_mask, vote_pvalues)


def arrays(n=24, t=6, p=400, seed=0):
    """(patients, time points, probes) of positive MAS5-like intensities, with a per-array scale shift."""
    g = np.random.default_rng(seed)
    X = g.lognormal(5.0, 1.3, size=(n, t, p))
    X *= g.uniform(0.5, 2.0, size=(n, t, 1))               # the shift quantile normalisation removes
    y = np.arange(n) % 2
    X[y == 1, :, :20] *= 6.0                               # a signal in the first 20 probes
    return X, y


def test_quantile_norm_puts_the_fitted_arrays_on_one_distribution():
    X, y = arrays()
    tr = np.arange(len(X) // 2)
    q = QuantileNorm().fit(X[tr])
    Z = q.transform(X)
    flat = Z[tr].reshape(-1, Z.shape[2])
    ref = np.sort(flat[0])
    for row in flat[1:]:
        assert np.allclose(np.sort(row), ref, atol=1e-6)
    assert np.allclose(np.sort(q.ref_), q.ref_), "the reference must be a sorted distribution"


def test_quantile_norm_reference_comes_only_from_the_fitted_arrays():
    X, y = arrays()
    tr = np.arange(len(X) // 2)
    a = QuantileNorm().fit(X[tr]).ref_
    b = QuantileNorm().fit(X).ref_
    assert not np.allclose(a, b)
    held = QuantileNorm().fit(X[tr]).transform(X[len(X) // 2:])
    assert np.isfinite(held).all()
    lg = np.log2(np.maximum(a, 1e-6))          # ref_ is on the intensity scale, transform logs it
    assert held.min() >= lg.min() - 1e-6 and held.max() <= lg.max() + 1e-6


def test_presence_filter_uses_the_fitted_arrays_only():
    X, y = arrays()
    Z = QuantileNorm().fit(X).transform(X)
    tr = np.arange(len(X) // 2)
    f = PresenceFilter(cut=7.0, frac=0.75).fit(Z[tr])
    flat = Z[tr].reshape(-1, Z.shape[2])
    want = (flat > 7.0).mean(0) >= 0.75
    assert np.array_equal(f.get_support(), want)
    assert f.transform(Z).shape == (len(X), X.shape[1], int(want.sum()))


def test_est_s0_is_a_quantile_of_the_standard_errors():
    g = np.random.default_rng(1)
    num, sd = g.normal(size=600), np.abs(g.normal(1.0, 0.3, size=600))
    s0 = est_s0(num, sd)
    assert np.isfinite(s0) and 0 <= s0 <= sd.max()
    assert est_s0(num[:5], sd[:5]) == 0.0           # too few probes to estimate it


def test_vote_pvalues_and_vote_mask():
    X, y = arrays()
    Z = QuantileNorm().fit(X).transform(X)[:, 0, :]
    pv = vote_pvalues(Z, y, 0.0)
    assert pv.shape == (4, Z.shape[1])
    assert np.all((pv >= 0) & (pv <= 1))
    m = vote_mask(pv, 0.01, n_pass=3)
    assert np.array_equal(m, (pv < 0.01).sum(0) >= 3)
    assert vote_mask(pv, 0.01, n_pass=4).sum() <= m.sum()
    assert m[:20].sum() > m[20:].sum(), "the planted probes should dominate the vote"


def test_c45_chain_skips_time_points_with_too_few_de_probes():
    X, y = arrays()
    Z = QuantileNorm().fit(X).transform(X)
    m = C45Chain(pcut=1e-30, min_de=5).fit(Z, y)
    assert all(t is None for t in m.trees_), "no time point should clear a 1e-30 cutoff"
    assert np.allclose(m.predict_proba(Z)[:, 1], 0.0), "a chain with no tree predicts the negative class"


def test_c45_chain_predicts_poor_when_any_time_point_says_poor():
    X, y = arrays()
    Z = QuantileNorm().fit(X).transform(X)
    m = C45Chain(pcut=0.01, min_de=1).fit(Z, y)
    built = [i for i, t in enumerate(m.trees_) if t is not None]
    assert built, "at least one time point must get a tree"
    per = np.column_stack([m.trees_[i].predict(C45Chain._feat(Z, m.sel_, i)) for i in built])
    assert np.array_equal((m.predict_proba(Z)[:, 1] >= 0.5).astype(int), per.max(1).astype(int))
    assert all(m.sel_[i].sum() >= 1 for i in built)


def test_c45_chain_inner_cutoff_is_chosen_from_the_grid():
    X, y = arrays()
    Z = QuantileNorm().fit(X).transform(X)
    grid = (1e-4, 1e-2, 5e-2)
    m = C45Chain(pcut=1e-3, pcut_mode="inner", grid=grid, min_de=1, inner_k=3).fit(Z, y)
    assert m.pcut_ in grid
    assert len(m.inner_accuracy_) == len(grid)
    assert all(0 <= a <= 1 for a in m.inner_accuracy_)


@pytest.mark.parametrize("mode", ["fixed", "inner"])
def test_c45_chain_is_deterministic(mode):
    X, y = arrays()
    Z = QuantileNorm().fit(X).transform(X)
    kw = dict(pcut=0.01, pcut_mode=mode, grid=(1e-3, 1e-2), min_de=1, inner_k=3)
    a = C45Chain(**kw).fit(Z, y).predict_proba(Z)
    b = C45Chain(**kw).fit(Z, y).predict_proba(Z)
    assert np.allclose(a, b)
