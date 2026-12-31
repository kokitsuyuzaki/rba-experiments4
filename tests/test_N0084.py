"""Contract of the custom steps of studies/N0084: enONE normalisation, its out-of-sample extension, the
age-correlation pre-selection and the elastic-net grid."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "studies/N0084")]
from pipeline import AgeCorrelation, EnONENorm, enet_grid, rle_factors   # noqa: E402

G_HUM, G_SP = 30, 20
GENES = [f"ENSG{i:05d}" for i in range(G_HUM)] + [f"FB{i:05d}" for i in range(G_SP)]


def cohort(n=14, seed=0):
    """n subjects, each with an Enrich and an Input library over G_HUM human and G_SP fly genes."""
    g = np.random.default_rng(seed)
    depth = g.lognormal(0, 0.4, 2 * n)
    base = g.lognormal(4, 1.0, len(GENES))
    M = g.poisson(np.outer(base, depth) * 40).astype(float)        # genes x libraries, Enrich then Input
    X = np.hstack([np.arange(n, dtype=float)[:, None], M[:, :n].T, M[:, n:].T])
    age = g.integers(20, 70, n).astype(float)
    agegroup = np.where(age < 35, "Y", np.where(age < 55, "M", "O"))
    return X, age, agegroup


def cache(tmp_path, nad=8):
    d = tmp_path / "gs"
    d.mkdir(exist_ok=True)
    (d / "keep").write_text("\n".join(GENES) + "\n")
    (d / "anchor").write_text("\n".join(GENES[G_HUM:G_HUM + 12]) + "\n")
    (d / "nad").write_text("\n".join(GENES[:nad]) + "\n")
    return str(d)


def fitted(tmp_path, X, agegroup, rows=None, k=4):
    z = EnONENorm(genes=GENES, agegroup=agegroup, exclude=(), k=k, cache=cache(tmp_path), n_genes=len(GENES))
    return z.fit(X if rows is None else X[rows])


def test_rle_reference_makes_the_factors_column_independent():
    g = np.random.default_rng(1)
    M = g.poisson(np.outer(g.lognormal(4, 1, 40), g.lognormal(0, 0.5, 9)) * 30).astype(float)
    f_all, ref = rle_factors(M)
    f_sub, _ = rle_factors(M[:, :5], ref)
    assert np.allclose(f_all[:5], f_sub), "a library's size factor must not depend on which others are present"


def test_the_out_of_sample_extension_reproduces_the_fit_for_the_fitted_subjects(tmp_path):
    X, age, ag = cohort()
    tr = np.arange(0, len(age) - 3)
    z = fitted(tmp_path, X, ag, rows=tr)
    whole = z.transform(X)
    only_tr = z.transform(X[tr])
    assert np.allclose(whole[tr, 1:], only_tr[:, 1:], atol=1e-8), (
        "the transform of a subject must not depend on which other subjects are transformed with it")
    nad_cols = int(z.nad_mask_.sum())
    assert whole.shape[1] == 1 + nad_cols + int(z.hum_.sum())


def test_the_fit_uses_only_the_rows_it_was_given(tmp_path):
    X, age, ag = cohort()
    tr = np.arange(0, len(age) - 3)
    a = fitted(tmp_path, X, ag, rows=tr)
    Y = X.copy()
    Y[len(age) - 1, 1:] *= 7.0                                   # wreck a subject that is not in the fit
    b = fitted(tmp_path, Y, ag, rows=tr)
    assert np.allclose(a.mu_, b.mu_) and np.allclose(a.alpha_, b.alpha_)


def test_four_factors_of_unwanted_variation_are_removed(tmp_path):
    X, age, ag = cohort()
    z = fitted(tmp_path, X, ag, k=4)
    assert z.V_.shape[1] == 4 and len(z.d_) == 4
    assert z.alpha_.shape[0] == 4


def test_age_correlation_applies_the_two_thresholds_to_the_two_blocks():
    g = np.random.default_rng(3)
    n, n_nad = 40, 6
    y = np.linspace(20, 70, n)
    F = g.normal(size=(n, 12))
    F[:, 0] = y * 0.6 + g.normal(0, 14, n)          # a NAD column with a middling correlation
    F[:, n_nad] = y * 0.6 + g.normal(0, 14, n)      # the same strength in the expression block
    X = np.hstack([np.arange(n, dtype=float)[:, None], F])
    s = AgeCorrelation(n_nad=n_nad).fit(X, y)
    rho = np.abs(s.rho_)
    for j in range(F.shape[1]):
        cut = 0.3 if j < n_nad else 0.5
        assert s.mask_[j] == (rho[j] >= cut and s.p_[j] < 0.05)
    assert s.transform(X).shape == (n, 1 + int(s.mask_.sum()))


def test_age_correlation_sees_only_the_rows_it_is_fitted_on():
    g = np.random.default_rng(4)
    n = 30
    y = np.linspace(20, 70, n)
    F = g.normal(size=(n, 8))
    X = np.hstack([np.arange(n, dtype=float)[:, None], F])
    tr = np.arange(n - 5)
    a = AgeCorrelation(n_nad=4).fit(X[tr], y[tr])
    Y = X.copy()
    Y[n - 1, 1:] += 50
    b = AgeCorrelation(n_nad=4).fit(Y[tr], y[tr])
    assert np.array_equal(a.mask_, b.mask_) and np.allclose(a.rho_, b.rho_)


def test_enet_grid_matches_a_single_elastic_net_fit():
    from sklearn.linear_model import ElasticNet
    g = np.random.default_rng(5)
    n, p = 30, 40
    F = g.normal(size=(n, p))
    y = F[:, :3] @ np.array([3.0, -2.0, 1.0]) + g.normal(0, 0.5, n) + 45
    X = np.hstack([np.arange(n, dtype=float)[:, None], F])
    tr, te = np.arange(20), np.arange(20, n)
    pred, nsel = enet_grid(X[tr], y[tr], X[te], [0.5], [1.2])
    mu, sd = F[tr].mean(0), np.where(F[tr].std(0) > 0, F[tr].std(0), 1)
    m = ElasticNet(alpha=1.2, l1_ratio=0.5, fit_intercept=True, max_iter=20000, tol=1e-5)
    m.fit((F[tr] - mu) / sd, y[tr])
    assert np.allclose(pred[(0.5, 1.2)], m.predict((F[te] - mu) / sd), atol=1e-4)
    assert nsel[(0.5, 1.2)] == int((m.coef_ != 0).sum())


def test_enet_grid_covers_the_authors_grid():
    g = np.random.default_rng(6)
    n, p = 24, 15
    F = g.normal(size=(n, p))
    y = F[:, 0] * 4 + 40 + g.normal(0, 1, n)
    X = np.hstack([np.arange(n, dtype=float)[:, None], F])
    alphas, lams = [0.01, 0.5, 1.0], [0.1, 1.2, 10.0]
    pred, _ = enet_grid(X[:20], y[:20], X[20:], alphas, lams)
    assert set(pred) == {(a, l) for a in alphas for l in lams}
    assert all(np.isfinite(v).all() for v in pred.values())
