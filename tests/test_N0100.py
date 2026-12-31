"""Contract of the custom steps of studies/N0100: the dataset-wide syllable scaling and the non-negative
tensor decomposition with its non-negative least-squares extension to an animal outside the fit."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0100")]
from pipeline import NonNegCP, ScaleSyllables, _hals_loadings   # noqa: E402

T, S, R = 12, 8, 3                       # time bins, syllables, components


def tensor(n=40, seed=0):
    """n fish-days drawn from a known non-negative rank-R model, shaped (fish-day, time bin, syllable)."""
    g = np.random.default_rng(seed)
    f = [g.random((n, R)) + 0.1, g.random((T, R)) + 0.1, g.random((S, R)) + 0.1]
    X = np.einsum("nr,tr,sr->nts", *f)
    X += g.random(X.shape) * 0.01
    return X, f


def test_scaling_uses_only_the_rows_it_is_fitted_on():
    X, _ = tensor()
    tr = np.arange(30)
    a = ScaleSyllables().fit(X[tr])
    Y = X.copy()
    Y[30:] *= 50
    b = ScaleSyllables().fit(Y[tr])
    assert np.allclose(a.min_, b.min_) and np.allclose(a.range_, b.range_)


def test_scaling_is_per_syllable_over_time_and_rows():
    X, _ = tensor()
    s = ScaleSyllables().fit(X)
    assert np.allclose(s.min_, X.min(axis=(0, 1))) and np.allclose(s.range_, X.max(axis=(0, 1)) - s.min_)
    Z = s.transform(X)
    assert Z.min() >= -1e-9 and Z.max() <= 1 + 1e-9


def test_hals_loadings_are_non_negative_and_fit_better_than_zero():
    g = np.random.default_rng(1)
    K = g.random((T * S, R)) + 0.1
    true = g.random((5, R))
    Y = true @ K.T
    W = _hals_loadings(K, Y)
    assert W.shape == (5, R) and (W >= 0).all()
    assert np.linalg.norm(Y - W @ K.T) < 1e-3 * np.linalg.norm(Y)


def test_hals_never_returns_a_negative_loading_where_least_squares_would():
    g = np.random.default_rng(2)
    K = g.random((T * S, R)) + 0.1
    y = (K[:, 0] - 3.0 * K[:, 1])[None, :]           # a target outside the non-negative cone
    assert (np.linalg.lstsq(K, y.T, rcond=None)[0] < 0).any(), "the test case must break ordinary least squares"
    assert (_hals_loadings(K, y) >= 0).all()


def test_decomposition_reproduces_its_own_reconstruction_for_a_fitted_row():
    """The extension solves the same non-negative least-squares problem the fit solved for the sample mode, so
    a row that was in the fit must be reconstructed at least as well as the fit reconstructs it. The loadings
    themselves need not agree component by component: a component whose time or syllable factor has collapsed
    towards zero leaves its loading unidentified, which is a property of the decomposition, not of the
    extension."""
    X, _ = tensor(n=36, seed=3)
    d = NonNegCP(rank=R, random_state=0, max_iter=200).fit(X)
    W = d.transform(X)
    assert W.shape == (len(X), R) and (W >= 0).all()
    flat = X.reshape(len(X), -1)
    mine = np.linalg.norm(flat - W @ d.K_.T)
    theirs = np.linalg.norm(flat - d.factors_[0] @ d.K_.T)
    assert mine <= theirs + 1e-8 * np.linalg.norm(flat), f"{mine:.4f} should not exceed {theirs:.4f}"


def test_an_animal_outside_the_decomposition_is_placed_in_the_training_factors():
    X, _ = tensor(n=40, seed=4)
    tr, te = np.arange(30), np.arange(30, 40)
    d = NonNegCP(rank=R, random_state=0, max_iter=200).fit(X[tr])
    time_f, syl_f = d.factors_[1].copy(), d.factors_[2].copy()
    W = d.transform(X[te])
    assert (W >= 0).all()
    assert np.allclose(d.factors_[1], time_f) and np.allclose(d.factors_[2], syl_f), (
        "transforming a held-out animal must not move the non-sample factors")
    recon = (W @ d.K_.T).reshape(X[te].shape)
    assert np.linalg.norm(X[te] - recon) < np.linalg.norm(X[te]), "the placement must explain some variance"


def test_transform_of_one_row_does_not_depend_on_the_others():
    X, _ = tensor(n=40, seed=5)
    d = NonNegCP(rank=R, random_state=0, max_iter=200).fit(X[:30])
    whole = d.transform(X)
    part = d.transform(X[33:37])
    assert np.allclose(whole[33:37], part, atol=1e-6)
