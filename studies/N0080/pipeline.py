"""N0080 (doi:10.3390/ijms272210482): gene-wise z-score -> univariate Cox screen -> LASSO-Cox -> multivariable Cox.

Each learned step of the published pipeline is one object here:

  ZScoreImpute   median imputation and gene-wise z-score                      (L2, text 3.2)
  CoxScreen      univariate Cox p < 0.05, 187 -> 28 candidate genes           (L1, text 3.2)
  LassoCox       LASSO-Cox at a penalty, then an unpenalised multivariable    (the estimator; its
                 Cox refit of the non-zero genes                              `lam_mode` carries the L6 path)

`lam_mode="fixed"` uses the penalty chosen once in the whole cohort (lambda.1se = 0.070 in the paper);
`lam_mode="inner"` re-selects it by an inner K-fold cross-validation of the partial-likelihood deviance
with the one-standard-error rule, which is the authors' own corrected procedure (建模_03 `inner_lambda`).

`cox_univariate` is a vectorised Newton solver for the Efron partial likelihood of one covariate at a time;
it exists only for speed and agrees with lifelines.CoxPHFitter to ~1e-6 in both the hazard ratio and the
p value (checked in tests/test_n0080.py against the paper's Supplementary Table S10).
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

LAMS = (0.005, 0.008, 0.012, 0.02, 0.03, 0.045, 0.07, 0.10, 0.15)   # 建模_03_完全嵌套CV.py
LAM_PUBLISHED = 0.07                                                 # lambda.1se in the full cohort


# --------------------------------------------------------------------------- univariate Cox (Efron)
class _Risk:
    """Time-sorted risk-set structure, built once per (time, event) vector."""
    def __init__(self, t, e):
        t = np.asarray(t, float); e = np.asarray(e, int)
        o = np.argsort(t, kind="stable")
        self.o, self.t, self.e = o, t[o], e[o]
        self.n = len(o)
        ev = np.unique(self.t[self.e == 1])
        self.start = np.searchsorted(self.t, ev, "left")             # first row of the risk set
        self.groups = [np.flatnonzero((self.t == v) & (self.e == 1)) for v in ev]
        self.d = np.array([len(g) for g in self.groups])
        self.frac = [np.arange(k) / k for k in self.d]               # l/d of the Efron correction


def _efron(R, X, b):
    """log-likelihood, score and observed information of beta_j for every column j of X (n x p)."""
    Xs = X[R.o]
    eta = Xs * b                                                     # n x p
    eta -= eta.max(0, keepdims=True)
    r = np.exp(eta)
    S = np.cumsum(r[::-1], 0)[::-1]                                  # suffix sums
    G = np.cumsum((Xs * r)[::-1], 0)[::-1]
    H = np.cumsum((Xs * Xs * r)[::-1], 0)[::-1]
    ll = np.zeros(X.shape[1]); g1 = np.zeros(X.shape[1]); h1 = np.zeros(X.shape[1])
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


def cox_univariate(X, t, e, n_iter=30, tol=1e-9):
    """Per-column univariate Cox PH (Efron ties). Returns (beta, se, p, hazard ratio)."""
    X = np.asarray(X, float)
    R = _Risk(t, e)
    b = np.zeros(X.shape[1])
    ok = X.std(0) > 1e-9
    for _ in range(n_iter):
        _, g1, h1 = _efron(R, X, b)
        step = np.divide(g1, h1, out=np.zeros_like(g1), where=h1 > 1e-12)
        step = np.clip(step, -5.0, 5.0)
        b = b + np.where(ok, step, 0.0)
        if np.max(np.abs(step[ok])) < tol:
            break
    _, _, h1 = _efron(R, X, b)
    se = np.where(h1 > 1e-12, 1.0 / np.sqrt(np.maximum(h1, 1e-300)), np.inf)
    z = np.divide(b, se, out=np.zeros_like(b), where=np.isfinite(se))
    p = np.where(ok & np.isfinite(se), 2 * stats.norm.sf(np.abs(z)), 1.0)
    return b, se, p, np.exp(b)


# --------------------------------------------------------------------------- stages
class ZScoreImpute(BaseEstimator, TransformerMixin):
    """Median imputation and gene-wise z-score; the location and scale come from the fitted rows.

    Matches 建模_03 `prep`: nanmedian of the fitted rows for missing values, then mean and population
    standard deviation (ddof=0) of the fitted rows, floored at 1e-9.
    """
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        med = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isnan(med), 0.0, med)
        Z = np.where(np.isnan(X), self.med_, X)
        self.mu_ = Z.mean(0)
        self.sd_ = np.where(Z.std(0) < 1e-9, 1e-9, Z.std(0))
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return (np.where(np.isnan(X), self.med_, X) - self.mu_) / self.sd_


class CoxScreen(BaseEstimator, TransformerMixin):
    """Univariate Cox screen: keep the genes with p < alpha, ordered by p (ties kept in column order)."""
    def __init__(self, alpha=0.05, min_k=1):
        self.alpha, self.min_k = alpha, min_k

    def fit(self, X, y=None):
        t, e = np.asarray(y, float)[:, 0], np.asarray(y)[:, 1]
        _, _, p, hr = cox_univariate(np.asarray(X, float), t, e)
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
        return np.asarray(X, float)[:, self.mask_]


# --------------------------------------------------------------------------- estimator
def _lasso(X, t, e, lam):
    from lifelines import CoxPHFitter
    cols = ["g%d" % i for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols); df["T"] = t; df["E"] = e
    c = CoxPHFitter(penalizer=lam, l1_ratio=1.0)
    c.fit(df, "T", "E")
    return c, cols


def _deviance(model, cols, X, t, e):
    df = pd.DataFrame(X, columns=cols); df["T"] = t; df["E"] = e
    return -2 * model.score(df, scoring_method="log_likelihood")


class LassoCox(BaseEstimator):
    """LASSO-penalised Cox, then an unpenalised multivariable Cox on the genes with non-zero coefficients.

    lam_mode="fixed": the penalty given in `penalizer` (the paper's lambda.1se of the whole cohort).
    lam_mode="inner": the penalty re-selected inside the fitted rows by `inner_k`-fold cross-validation of
    the partial-likelihood deviance, taking the largest penalty within one standard error of the minimum
    that still leaves at least one non-zero gene (建模_03 `inner_lambda`).
    """
    def __init__(self, penalizer=LAM_PUBLISHED, lam_mode="fixed", lams=LAMS, inner_k=10, random_state=0):
        self.penalizer, self.lam_mode, self.lams, self.inner_k, self.random_state = \
            penalizer, lam_mode, list(lams), inner_k, random_state

    def _select_lambda(self, X, t, e):
        kf = KFold(self.inner_k, shuffle=True, random_state=self.random_state)
        dev = {l: [] for l in self.lams}
        for itr, iva in kf.split(X):
            for lam in self.lams:
                try:
                    m, cols = _lasso(X[itr], t[itr], e[itr], lam)
                    dev[lam].append(_deviance(m, cols, X[iva], t[iva], e[iva]))
                except Exception:
                    pass
        mean = {l: (np.mean(v) if v else np.inf) for l, v in dev.items()}
        se = {l: (np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.inf) for l, v in dev.items()}
        lam_min = min(mean, key=mean.get)
        thr = mean[lam_min] + se[lam_min]
        nz = {}
        for l in self.lams:
            try:
                m, _ = _lasso(X, t, e, l)
                nz[l] = int((np.abs(m.params_.values) > 1e-6).sum())
            except Exception:
                nz[l] = 0
        ok = [l for l in self.lams if mean[l] <= thr and nz.get(l, 0) >= 1]
        return (max(ok) if ok else lam_min), mean, nz

    def fit(self, X, y):
        from lifelines import CoxPHFitter
        X = np.asarray(X, float)
        t, e = np.asarray(y, float)[:, 0], np.asarray(y)[:, 1]
        self.n_in_ = X.shape[1]
        if X.shape[1] == 0:
            self.sel_, self.beta_, self.lam_ = np.array([], int), np.array([]), np.nan
            return self
        if self.lam_mode == "inner":
            self.lam_, self.inner_deviance_, self.inner_nonzero_ = self._select_lambda(X, t, e)
        elif self.lam_mode == "fixed":
            self.lam_ = float(self.penalizer)
        else:
            raise ValueError(self.lam_mode)
        try:
            m, _ = _lasso(X, t, e, self.lam_)
            sel = np.flatnonzero(np.abs(m.params_.values) > 1e-6)
        except Exception:
            sel = np.array([], int)
        if len(sel) == 0:
            self.sel_, self.beta_ = sel, np.array([])
            return self
        names = ["s%d" % i for i in range(len(sel))]
        df = pd.DataFrame(X[:, sel], columns=names); df["T"] = t; df["E"] = e
        try:
            f = CoxPHFitter(); f.fit(df, "T", "E")
            self.beta_ = f.params_.values.astype(float)
        except Exception:                      # a singular unpenalised refit falls back to the LASSO fit
            self.beta_ = m.params_.values[sel].astype(float)
        self.sel_ = sel
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if len(self.sel_) == 0:
            return np.zeros(len(X))
        return X[:, self.sel_] @ self.beta_
