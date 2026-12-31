"""The custom steps of studies/P0040: the vectorised covariate-adjusted Cox score screen and its transformers."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "studies/P0040"))
from pipeline import cox_score_p, _null_beta, ScreenCox, ZScoreGenes, _breslow, CoxPH
from rba4 import Pipe, Stage, splits, oof
from rba4.core import transform_fold


def survdata(n=80, p=6, q=2, seed=0, beta=None):
    r = np.random.default_rng(seed)
    Z = np.column_stack([r.normal(size=n), (r.random(n) < 0.4).astype(float)])[:, :q]
    G = r.normal(size=(n, p))
    lin = Z[:, 0] * 0.7 + G[:, 0] * 0.9
    t = r.exponential(np.exp(-lin))
    c = r.exponential(np.full(n, 1.5))
    time = np.minimum(t, c); event = (t <= c).astype(float)
    time = time + 1e-6 * np.arange(n)                       # keep the event times distinct
    return G, Z, time, event


def breslow_loglik(X, time, event, b):
    """Breslow partial log-likelihood, written out directly."""
    o = np.argsort(time, kind="stable")
    X, t, d = X[o], time[o], event[o]
    lp = X @ b
    out = 0.0
    for i in np.flatnonzero(d == 1):
        out += lp[i] - np.log(np.exp(lp[i:]).sum())
    return out


def numeric_score_chi2(G, Z, time, event):
    """Reference: gradient and observed information of the full model at (beta_Z_hat, 0) by finite differences."""
    b0 = _null_beta(Z, time, event)
    chi = []
    for j in range(G.shape[1]):
        X = np.column_stack([Z, G[:, j]])
        b = np.concatenate([b0, [0.0]]); k = len(b); h = 1e-5
        U = np.array([(breslow_loglik(X, time, event, b + h * np.eye(k)[m])
                       - breslow_loglik(X, time, event, b - h * np.eye(k)[m])) / (2 * h) for m in range(k)])
        H = np.empty((k, k))
        for a in range(k):
            for c in range(k):
                e1, e2 = np.eye(k)[a] * h, np.eye(k)[c] * h
                H[a, c] = -(breslow_loglik(X, time, event, b + e1 + e2) - breslow_loglik(X, time, event, b + e1 - e2)
                            - breslow_loglik(X, time, event, b - e1 + e2) + breslow_loglik(X, time, event, b - e1 - e2)) / (4 * h * h)
        chi.append(float(U @ np.linalg.solve(H, U)))
    return np.array(chi)


def test_null_beta_maximises_the_partial_likelihood():
    _, Z, time, event = survdata()
    b = _null_beta(Z, time, event)
    base = breslow_loglik(Z, time, event, b)
    for m in range(len(b)):
        for s in (-1, 1):
            step = np.zeros(len(b)); step[m] = s * 1e-3
            assert breslow_loglik(Z, time, event, b + step) <= base + 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_score_test_matches_finite_differences(seed):
    G, Z, time, event = survdata(seed=seed)
    from scipy import stats
    got = stats.chi2.isf(cox_score_p(G, Z, time, event), 1)
    want = numeric_score_chi2(G, Z, time, event)
    assert np.allclose(got, want, rtol=2e-3, atol=2e-3), (got, want)


def test_score_test_is_chunk_invariant():
    G, Z, time, event = survdata(p=17)
    a = cox_score_p(G, Z, time, event, chunk=100)
    b = cox_score_p(G, Z, time, event, chunk=3)
    assert np.allclose(a, b)


def test_score_test_finds_the_signal_and_is_calibrated():
    r = np.random.default_rng(3)
    G, Z, time, event = survdata(n=300, p=200, seed=3)
    p = cox_score_p(G, Z, time, event)
    assert p[0] < 1e-3                                   # column 0 carries the effect
    assert 0.02 < (p[1:] < 0.05).mean() < 0.12           # the rest are null


def test_screen_keeps_covariates_and_respects_the_threshold():
    G, Z, time, event = survdata(n=200, p=50, seed=5)
    X = np.hstack([Z, G]); y = np.column_stack([time, event])
    s = ScreenCox(n_cov=Z.shape[1], fdr=0.1, min_k=1).fit(X, y)
    m = s.get_support()
    assert m[:Z.shape[1]].all()
    from rba4.steps import bh
    assert np.array_equal(m[Z.shape[1]:], bh(s.p_) < 0.1)
    assert s.transform(X).shape == (len(y), int(m.sum()))


def test_screen_falls_back_when_nothing_passes():
    G, Z, time, event = survdata(n=60, p=30, seed=7)
    X = np.hstack([Z, np.random.default_rng(1).normal(size=(60, 30))]); y = np.column_stack([time, event])
    s = ScreenCox(n_cov=Z.shape[1], fdr=1e-12, min_k=4).fit(X, y)
    assert int(s.get_support()[Z.shape[1]:].sum()) == 4


def test_zscore_leaves_covariates_alone_and_uses_only_the_fitting_rows():
    G, Z, time, event = survdata(n=50, p=8)
    X = np.hstack([Z, G])
    tr = np.arange(30)
    z = ZScoreGenes(n_cov=Z.shape[1]).fit(X[tr])
    out = z.transform(X)
    assert np.array_equal(out[:, :Z.shape[1]], X[:, :Z.shape[1]])
    assert np.allclose(out[tr, Z.shape[1]:].mean(0), 0, atol=1e-12)
    assert np.allclose(out[tr, Z.shape[1]:].std(0, ddof=1), 1)
    assert not np.allclose(out[30:, Z.shape[1]:].mean(0), 0, atol=1e-6)


def test_leaky_and_honest_screens_differ_and_the_honest_one_sees_no_test_row():
    """The contract of rba4: a stage in `leaky` is fitted on all rows, otherwise on the training rows only."""
    G, Z, time, event = survdata(n=120, p=60, seed=11)
    X = np.hstack([Z, G]); y = np.column_stack([time, event])
    pipe = Pipe([Stage("screen", ScreenCox(Z.shape[1], 0.2, min_k=2), leak="L1")], CoxPH())
    tr, te = splits(y, "kfold", 4, 0)[0]
    _, _, _, f_all = transform_fold(pipe, X, y, tr, te, leaky={"screen"}, seed=0)
    _, _, _, f_tr = transform_fold(pipe, X, y, tr, te, leaky=frozenset(), seed=0)
    p_all, p_tr = f_all[0][1].p_, f_tr[0][1].p_
    assert not np.allclose(p_all, p_tr)
    ref = cox_score_p(G[tr], Z[tr], time[tr], event[tr])
    assert np.allclose(p_tr, ref)
    assert np.allclose(p_all, cox_score_p(G, Z, time, event))


def test_breslow_survival_curves_are_monotone_and_in_range():
    G, Z, time, event = survdata(n=80, p=4)
    y = np.column_stack([time, event])
    r = np.random.default_rng(0).normal(size=80) * 0.3
    times = np.linspace(time.min() + 1e-6, np.percentile(time[event == 1], 90), 20)
    S = _breslow(y, r, r[:10], times)
    assert S.shape == (10, 20)
    assert ((S >= 0) & (S <= 1)).all()
    assert (np.diff(S, axis=1) <= 1e-12).all()
