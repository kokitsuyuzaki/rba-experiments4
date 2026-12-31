"""Fast Cox primitives for N0263: a vectorised univariate score test and a Newton Breslow fit.

The paper's chain needs a univariate Cox p-value for every gene (the 42-gene screen), a univariate
Cox score for every gene inside SuperPC, and many small multivariate Cox fits inside the stepwise
search.  Done through lifelines' DataFrame interface that is tens of thousands of fits; done here it
is a handful of array passes, which is what makes the 106-combination grid runnable twice over.

`score_test` is the Cox score statistic with Breslow ties - the same statistic `superpc` uses to rank
genes, and the score-test p-value for a single covariate.  `cox_newton` is the ordinary Breslow
partial-likelihood fit by Newton-Raphson with optional ridge, used wherever a small multivariate Cox
model is needed.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["score_test", "cox_newton", "cindex"]


def _order(time, event):
    o = np.lexsort((-np.asarray(event, float), np.asarray(time, float)))
    return o


def score_test(X, time, event):
    """Univariate Cox score statistic z and two-sided p-value for every column of X.

    Breslow handling of ties.  Returns (z, p), each of length X.shape[1].
    """
    X = np.asarray(X, float)
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    n, p = X.shape
    o = np.argsort(-time, kind="stable")          # descending time: risk set grows by prefix
    Xs, ts, es = X[o], time[o], event[o]

    c1 = np.cumsum(Xs, axis=0)                     # sum of x over the risk set
    c2 = np.cumsum(Xs ** 2, axis=0)
    cnt = np.arange(1, n + 1, dtype=float)

    # for tied times the risk set is everyone with time >= t; take the last index of each tie block
    # (descending order, so the final occurrence of a value has the full risk set)
    last = np.full(n, True)
    last[:-1] = ts[:-1] != ts[1:]
    idx = np.searchsorted(-ts, -ts, side="right") - 1      # index of the last row sharing this time

    m = cnt[idx][:, None]
    s1 = c1[idx]
    s2 = c2[idx]
    mean = s1 / m
    var = s2 / m - mean ** 2
    var = np.maximum(var, 0.0)

    ev = es.astype(bool)
    U = ((Xs[ev] - mean[ev])).sum(axis=0)
    I = (var[ev] * (m[ev] / np.maximum(m[ev] - 1.0, 1.0))).sum(axis=0)
    I = np.where(I > 1e-12, I, np.nan)
    z = U / np.sqrt(I)
    z = np.nan_to_num(z, nan=0.0)
    pv = 2.0 * stats.norm.sf(np.abs(z))
    return z, np.nan_to_num(pv, nan=1.0)


def cox_newton(X, time, event, ridge=0.01, max_iter=40, tol=1e-7):
    """Breslow partial-likelihood Cox fit by Newton-Raphson with an L2 penalty.

    Returns (beta, loglik, se).  `ridge` keeps separation and collinearity from blowing up, and
    matches the small penalizer used when these models are fitted through lifelines.
    """
    X = np.asarray(X, float)
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    n, p = X.shape
    if p == 0:
        return np.zeros(0), 0.0, np.zeros(0)
    o = np.argsort(-time, kind="stable")
    Xs, ts, es = X[o], time[o], event[o].astype(bool)
    idx = np.searchsorted(-ts, -ts, side="right") - 1

    # Only the risk sets at event times enter the likelihood.  Accumulating the second moment over
    # every row would build an (n, p, p) array each iteration; instead the rows are grouped into the
    # segments between consecutive event-time checkpoints and summed segment by segment, which keeps
    # the working set at (m, p, p) for the m distinct event times.
    chk = np.unique(idx[es])
    seg = np.concatenate([[0], chk[:-1] + 1]) if len(chk) else np.array([0])
    ev_at = np.searchsorted(chk, idx[es])                 # which checkpoint each event belongs to
    d_ev = np.bincount(ev_at, minlength=len(chk)).astype(float)
    Xev = np.zeros((len(chk), p))
    np.add.at(Xev, ev_at, Xs[es])                         # sum of covariates of events per checkpoint

    beta = np.zeros(p)
    ll = -np.inf
    H = -np.eye(p)
    for _ in range(max_iter):
        eta = np.clip(Xs @ beta, -30, 30)
        w = np.exp(eta)
        b0 = np.add.reduceat(w, seg)
        b1 = np.add.reduceat(w[:, None] * Xs, seg, axis=0)
        b2 = np.add.reduceat(np.einsum("i,ij,ik->ijk", w, Xs, Xs), seg, axis=0)
        S0 = np.maximum(np.cumsum(b0), 1e-300)
        S1 = np.cumsum(b1, axis=0)
        S2 = np.cumsum(b2, axis=0)
        mean = S1 / S0[:, None]
        new_ll = float((eta[es]).sum() - (d_ev * np.log(S0)).sum() - 0.5 * ridge * beta @ beta)
        U = (Xev - d_ev[:, None] * mean).sum(axis=0) - ridge * beta
        H = -((d_ev[:, None, None] * (S2 / S0[:, None, None]
                                      - np.einsum("ij,ik->ijk", mean, mean))).sum(axis=0)) - ridge * np.eye(p)
        try:
            step = np.linalg.solve(H, U)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, U, rcond=None)[0]
        nb = beta - step
        if not np.all(np.isfinite(nb)):
            break
        if abs(new_ll - ll) < tol * (abs(ll) + 1):
            beta, ll = nb, new_ll
            break
        beta, ll = nb, new_ll
    try:
        cov = np.linalg.inv(-H)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        se = np.full(p, np.nan)
    return beta, ll, se


def cindex(time, event, risk):
    """Harrell's C-index; higher risk should mean shorter survival."""
    from lifelines.utils import concordance_index
    return float(concordance_index(time, -np.asarray(risk, float), event))
