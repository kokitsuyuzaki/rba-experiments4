"""N0205 (doi:10.1186/s12920-024-01916-5): the fitted steps of the 32-mcrmRNA LASSO-Cox risk model.

Working matrix: [the 18,091 mRNA columns | a copy of the 19 cuproptosis columns]. Survival labels are a
two-column array (OS time in days, event).

Steps, in the paper's order (Materials and methods > Screening of mcrmRNA, then > Construction of the model):

  ucox   "First, a univariate Cox regression analysis was conducted on the mRNA gene data from a cohort of
          494 patients, resulting in the identification of 2,721 genes that exhibited significant associations
          with prognosis."  -> P < 0.05                                                               (L1)
  coexp  "Spearman correlation analysis was then performed, with a correlation coefficient threshold of
          Cor > 0.50 and a significance level of p < 0.001, to explore the relationships between the
          prognosis-related genes and cuproptosis-related genes and m6A regulators, respectively."     (L2)
  est    "In the training set, the LASSO Cox regression method was performed ... we utilized tenfold
          cross-validation to select the optimal lambda value ... Subsequently, 32 mcrmRNA were selected"

and only then, for the reported figures, "A cohort of 494 patients with HNSCC was randomly allocated into a
training set and a testing set at a ratio of 2:1".

Two deviations are forced and are recorded in meta.yaml and notes.md:
  * the m6A half of the co-expression filter cannot be reproduced (the 602 RM2Target regulators are not
    deposited), so `CuproptosisCoexp` applies the cuproptosis half only, i.e. it reproduces the paper's
    crmRNA set (346 genes) rather than its mcrmRNA set (297 genes);
  * the paper's Methods say Spearman and its Results say Pearson for the same step; Spearman is used, and the
    Pearson variant is reported alongside in results.json.

`cox_univariate` is the vectorised Newton solver for the Efron partial likelihood of one covariate at a time
that studies/N0080/pipeline.py introduced; it is copied here so that this study folder stands alone, and
tests/test_N0205.py checks it against lifelines.CoxPHFitter.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin

warnings.filterwarnings("ignore")
EPS = 1e-12


# --------------------------------------------------------------------- univariate Cox (Efron ties)
class _Risk:
    """Time-sorted risk-set structure, built once per (time, event) vector."""

    def __init__(self, t, e):
        t = np.asarray(t, float)
        e = np.asarray(e, int)
        o = np.argsort(t, kind="stable")
        self.o, self.t, self.e = o, t[o], e[o]
        self.n = len(o)
        ev = np.unique(self.t[self.e == 1])
        self.start = np.searchsorted(self.t, ev, "left")
        self.groups = [np.flatnonzero((self.t == v) & (self.e == 1)) for v in ev]
        self.d = np.array([len(g) for g in self.groups])
        self.frac = [np.arange(k) / k for k in self.d]


def _efron(R, X, b):
    """log-likelihood, score and observed information of beta_j for every column j of X (n x p)."""
    Xs = X[R.o]
    eta = Xs * b
    eta -= eta.max(0, keepdims=True)
    r = np.exp(eta)
    S = np.cumsum(r[::-1], 0)[::-1]
    G = np.cumsum((Xs * r)[::-1], 0)[::-1]
    H = np.cumsum((Xs * Xs * r)[::-1], 0)[::-1]
    ll = np.zeros(X.shape[1])
    g1 = np.zeros(X.shape[1])
    h1 = np.zeros(X.shape[1])
    for i0, grp, fr in zip(R.start, R.groups, R.frac):
        SR, GR, HR = S[i0], G[i0], H[i0]
        SD, GD, HD = r[grp].sum(0), (Xs[grp] * r[grp]).sum(0), (Xs[grp] * Xs[grp] * r[grp]).sum(0)
        ll += (Xs[grp] * b).sum(0)
        g1 += Xs[grp].sum(0)
        for c in fr:
            den = SR - c * SD
            num = GR - c * GD
            nh = HR - c * HD
            ll -= np.log(den)
            g1 -= num / den
            h1 += (nh * den - num * num) / (den * den)
    return ll, g1, h1


def cox_univariate(X, t, e, n_iter=25, tol=1e-8):
    """Per-column univariate Cox PH (Efron ties). Returns (beta, se, p, hazard ratio)."""
    X = np.asarray(X, float)
    R = _Risk(t, e)
    b = np.zeros(X.shape[1])
    ok = X.std(0) > 1e-9
    for _ in range(n_iter):
        _, g1, h1 = _efron(R, X, b)
        step = np.clip(np.divide(g1, h1, out=np.zeros_like(g1), where=h1 > 1e-12), -5.0, 5.0)
        b = b + np.where(ok, step, 0.0)
        if np.max(np.abs(step[ok])) < tol:
            break
    _, _, h1 = _efron(R, X, b)
    se = np.where(h1 > 1e-12, 1.0 / np.sqrt(np.maximum(h1, 1e-300)), np.inf)
    z = np.divide(b, se, out=np.zeros_like(b), where=np.isfinite(se))
    p = np.where(ok & np.isfinite(se), 2 * stats.norm.sf(np.abs(z)), 1.0)
    return b, se, p, np.exp(b)


def cox_loglik(beta, X, time, event):
    """Breslow partial log-likelihood of a linear risk score (used for the LASSO's CV deviance)."""
    eta = X @ beta
    eta = eta - eta.max()
    o = np.argsort(-time, kind="stable")
    ws, es, ts = np.exp(eta[o]), event[o].astype(bool), time[o]
    uniq, first = np.unique(ts[::-1], return_index=True)
    last = len(ts) - 1 - first
    pos = np.searchsorted(-uniq[::-1], -ts, side="left")
    S0 = np.cumsum(ws)[last[::-1][pos]]
    return float(eta[o][es].sum() - np.log(np.maximum(S0[es], EPS)).sum())


# --------------------------------------------------------------------- fitted steps
def split_blocks(Z, n_ref):
    Z = np.asarray(Z, float)
    return Z[:, : Z.shape[1] - n_ref], Z[:, Z.shape[1] - n_ref:]


class UniCox(BaseEstimator, TransformerMixin):
    """Univariate Cox screen of the mRNA block at P < alpha; the reference block passes through."""

    def __init__(self, alpha=0.05, n_ref=19, min_k=5):
        self.alpha, self.n_ref, self.min_k = alpha, n_ref, min_k

    def fit(self, X, y):
        A, _ = split_blocks(X, self.n_ref)
        y = np.asarray(y, float)
        _, _, p, hr = cox_univariate(A, y[:, 0], y[:, 1])
        self.p_, self.hr_ = p, hr
        m = p < self.alpha
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(len(p), bool)
            m[np.argsort(p, kind="stable")[: self.min_k]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        A, B = split_blocks(X, self.n_ref)
        return np.hstack([A[:, self.mask_], B])


class CuproptosisCoexp(BaseEstimator, TransformerMixin):
    """Keep the prognosis genes correlated with at least one cuproptosis gene; returns the mRNA block alone.

    method='spearman' ranks the columns first (the Methods section's test); 'pearson' is the Results section's.
    """

    def __init__(self, n_ref=19, r_min=0.5, alpha=1e-3, method="spearman", min_k=5):
        self.n_ref, self.r_min, self.alpha, self.method, self.min_k = n_ref, r_min, alpha, method, min_k

    def fit(self, X, y=None):
        A, B = split_blocks(X, self.n_ref)
        n = len(A)
        if self.method == "spearman":
            A = np.apply_along_axis(stats.rankdata, 0, A)
            B = np.apply_along_axis(stats.rankdata, 0, B)
        Ac, Bc = A - A.mean(0), B - B.mean(0)
        sa = np.sqrt((Ac ** 2).sum(0))
        sb = np.sqrt((Bc ** 2).sum(0))
        R = np.clip((Ac.T @ Bc) / np.maximum(np.outer(sa, sb), EPS), -1 + 1e-12, 1 - 1e-12)
        with np.errstate(all="ignore"):
            tt = np.abs(R) * np.sqrt((n - 2) / (1 - R ** 2))
            pv = 2 * stats.t.sf(tt, n - 2)
        self.R_ = R
        m = ((R > self.r_min) & (pv < self.alpha)).any(1)      # the paper writes "Cor > 0.50", one-sided
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(R.shape[0], bool)
            m[np.argsort(-R.max(1))[: self.min_k]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        A, _ = split_blocks(X, self.n_ref)
        return A[:, self.mask_]


# --------------------------------------------------------------------- the risk model
class CoxLassoCV(BaseEstimator, RegressorMixin):
    """LASSO-Cox with the penalty chosen by k-fold cross-validation of the partial-likelihood deviance.

    predict() returns the risk score, i.e. the linear predictor on the standardised features; the paper's
    "Risk score = Coef1 x mRNA1 + ..." is exactly that.
    """

    def __init__(self, cv=10, n_alphas=50, random_state=0, max_features=200):
        self.cv, self.n_alphas, self.random_state, self.max_features = cv, n_alphas, random_state, max_features

    def _path(self, X, t, e):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        yy = np.array([(bool(a), b) for a, b in zip(e, t)], dtype=[("event", bool), ("time", float)])
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=self.n_alphas, alpha_min_ratio=0.01,
                                   fit_baseline_model=False)
        m.fit(X, yy)
        return m

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        t, e = y[:, 0], y[:, 1]
        self.mu_ = X.mean(0)
        self.sd_ = np.where(X.std(0) > 0, X.std(0), 1.0)
        Z = (X - self.mu_) / self.sd_
        if Z.shape[1] == 0:
            self.features_, self.coef_, self.alpha_ = np.array([], int), np.array([]), np.nan
            return self
        full = self._path(Z, t, e)
        alphas = full.alphas_
        rng = np.random.default_rng(self.random_state)
        fold = rng.permutation(np.arange(len(t)) % self.cv)
        dev = np.zeros(len(alphas))
        cnt = np.zeros(len(alphas))
        for k in range(self.cv):
            tr, te = fold != k, fold == k
            if e[te].sum() < 1 or e[tr].sum() < 2:
                continue
            try:
                mk = self._path(Z[tr], t[tr], e[tr])
            except Exception:
                continue
            C = mk.coef_
            for i, a in enumerate(alphas):
                b = C[:, int(np.argmin(np.abs(mk.alphas_ - a)))]
                dev[i] += -2 * (cox_loglik(b, Z, t, e) - cox_loglik(b, Z[tr], t[tr], e[tr]))
                cnt[i] += 1
        dev = np.where(cnt > 0, dev / np.maximum(cnt, 1), np.inf)
        self.alpha_, self.dev_ = float(alphas[int(np.argmin(dev))]), dev
        j = int(np.argmin(np.abs(full.alphas_ - self.alpha_)))
        coef = full.coef_[:, j]
        keep = np.flatnonzero(np.abs(coef) > 0)
        if len(keep) == 0:
            keep = np.argsort(-np.abs(full.coef_[:, -1]))[:1]
        if len(keep) > self.max_features:
            keep = keep[np.argsort(-np.abs(coef[keep]))[: self.max_features]]
        self.features_, self.coef_ = keep, coef[keep]
        return self

    def predict(self, X):
        if len(self.features_) == 0:
            return np.zeros(len(X))
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return Z[:, self.features_] @ self.coef_


# --------------------------------------------------------------------- time-dependent ROC
def km_at(time, event, t_star, mask=None):
    """Kaplan-Meier survival at one horizon, for a subset of the rows."""
    t = time if mask is None else time[mask]
    d = event if mask is None else event[mask]
    ev = np.unique(t[(d > 0) & (t <= t_star)])
    if len(ev) == 0:
        return 1.0
    at = (t[:, None] >= ev[None, :]).sum(0)
    de = ((t[:, None] == ev[None, :]) & (d[:, None] > 0)).sum(0)
    return float(np.prod(1.0 - de / np.maximum(at, 1)))


def survival_roc_km(time, event, marker, t_star):
    """Heagerty's KM estimator of the time-dependent ROC (R survivalROC, method = 'KM')."""
    time = np.asarray(time, float)
    event = np.asarray(event, float)
    m = np.asarray(marker, float)
    St = km_at(time, event, t_star)
    if St <= 0 or St >= 1:
        return np.nan
    tp, fp = [], []
    for c in np.concatenate([[-np.inf], np.unique(m)]):
        sub = m > c
        pc = sub.mean()
        if pc == 0:
            tp.append(0.0)
            fp.append(0.0)
            continue
        Sc = km_at(time, event, t_star, sub)
        fp.append(Sc * pc / St)
        tp.append((1 - Sc) * pc / (1 - St))
    tp = np.clip(np.array(tp), 0, 1)
    fp = np.clip(np.array(fp), 0, 1)
    o = np.argsort(fp)
    fp, tp = np.concatenate([[0], fp[o], [1]]), np.concatenate([[0], tp[o], [1]])
    return float(np.trapezoid(tp, fp))
