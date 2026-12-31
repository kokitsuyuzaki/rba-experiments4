"""N0234 (doi:10.3389/fgene.2022.994208): the fitted steps of the eight-BMRG prognostic signature.

Working matrix: the 222 basement-membrane genes, tumour samples only. The 72 solid-tissue-normal samples are a
fixed reference panel held in `DiffExpress.normal`: they are never evaluated, carry no survival outcome and are
not rows of the matrix, so they cannot transmit a held-out patient's label (the same construction as
studies/N0051). Survival labels are a two-column array (OS time in days, event).

Steps, in the paper's order (Materials and methods > Selection of BM-related genes, > Construction and
verification of the risk signature):

  de     "the 'limma' R package was applied to identify differentially expressed BMRGs, with |log2 (fold
          change)| > 2 and p < 0.05 as filtering criteria", by "comparing the expression of 224 BMRGs from
          539 tumor and 72 normal tissues in the TCGA dataset" -> 33 genes                               (L2)
  ucox   "Based on the clinical data of KIRC cases in the TCGA, univariate Cox analysis was used to screen
          genes related to survival from BMRGs (p < 0.05)."                                              (L1)
  est    "the R package 'glmnet' was used to conduct LASSO Cox regression (using the penalty parameter
          estimated by 10-fold cross-validation) ... 13 BMRGs ... Multifactor Cox regression was also applied
          to analyze the 13 BMRGs, and we finally constructed a risk model from 8 BMRGs."

The text places the screens before any training restriction - "The entire TCGA dataset was randomly assigned to
a test set or a training set with a ratio of 1:1" is stated in the same paragraph, and the univariate Cox is
written against "the clinical data of KIRC cases in the TCGA", not against the training half.

The rule by which 13 BMRGs become 8 is not stated; `LassoMultiCox` keeps the covariates with a Wald P < 0.05 in
the multivariable Cox fit and refits on them, which is the usual reading of "Multifactor Cox regression was
also applied". That is recorded as an assumption in meta.yaml.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin

warnings.filterwarnings("ignore")
EPS = 1e-12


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


# --------------------------------------------------------------------------- fitted steps
class DiffExpress(BaseEstimator, TransformerMixin):
    """Tumour-versus-normal filter on the basement-membrane genes, against a fixed external normal panel."""

    def __init__(self, normal=None, alpha=0.05, lfc=2.0, min_k=3, adjust=False):
        self.normal, self.alpha, self.lfc, self.min_k, self.adjust = normal, alpha, lfc, min_k, adjust

    def fit(self, X, y=None):
        from rba4.steps import bh, limma_p
        T = np.asarray(X, float)
        N = np.asarray(self.normal, float)
        assert N.shape[1] == T.shape[1], (N.shape, T.shape)
        M = np.vstack([T, N])
        g = np.r_[np.ones(len(T)), np.zeros(len(N))]
        p = limma_p(M, g)
        q = bh(p) if self.adjust else p
        lfc = T.mean(0) - N.mean(0)
        self.p_, self.lfc_ = p, lfc
        m = (q < self.alpha) & (np.abs(lfc) > self.lfc)
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(T.shape[1], bool)
            m[np.argsort(-np.abs(lfc))[: self.min_k]] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class UniCox(BaseEstimator, TransformerMixin):
    """Univariate Cox screen, Wald P < alpha, one covariate at a time."""

    def __init__(self, alpha=0.05, min_k=3):
        self.alpha, self.min_k = alpha, min_k

    def fit(self, X, y):
        from lifelines import CoxPHFitter
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        p = np.ones(X.shape[1])
        hr = np.ones(X.shape[1])
        for j in range(X.shape[1]):
            if X[:, j].std() < 1e-9:
                continue
            df = pd.DataFrame({"g": X[:, j], "T": y[:, 0], "E": y[:, 1]})
            try:
                f = CoxPHFitter().fit(df, "T", "E")
                p[j] = float(f.summary.loc["g", "p"])
                hr[j] = float(f.summary.loc["g", "exp(coef)"])
            except Exception:
                pass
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


# --------------------------------------------------------------------------- the risk model
class LassoMultiCox(BaseEstimator, RegressorMixin):
    """LASSO-Cox at a cross-validated penalty, then a multivariable Cox reduced to the Wald-significant genes.

    predict() returns the risk score, which is the paper's
    "Risk score = beta_1 x Expression_1 + ... + beta_n x Expression_n".
    """

    def __init__(self, cv=10, n_alphas=50, p_keep=0.05, random_state=0, max_features=40):
        self.cv, self.n_alphas, self.p_keep = cv, n_alphas, p_keep
        self.random_state, self.max_features = random_state, max_features

    def _path(self, X, t, e):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        yy = np.array([(bool(a), b) for a, b in zip(e, t)], dtype=[("event", bool), ("time", float)])
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=self.n_alphas, alpha_min_ratio=0.01,
                                   fit_baseline_model=False)
        m.fit(X, yy)
        return m

    def fit(self, X, y):
        from lifelines import CoxPHFitter
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        t, e = y[:, 0], y[:, 1]
        self.mu_ = X.mean(0)
        self.sd_ = np.where(X.std(0) > 0, X.std(0), 1.0)
        Z = (X - self.mu_) / self.sd_
        self.n_in_ = X.shape[1]
        if Z.shape[1] == 0:
            self.lasso_, self.features_, self.coef_, self.alpha_ = np.array([], int), np.array([], int), np.array([]), np.nan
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
            for i, a in enumerate(alphas):
                b = mk.coef_[:, int(np.argmin(np.abs(mk.alphas_ - a)))]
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
        self.lasso_ = keep

        # multivariable Cox on the LASSO survivors, reduced to the Wald-significant covariates
        def multi(cols):
            df = pd.DataFrame(Z[:, cols], columns=[f"g{i}" for i in range(len(cols))])
            df["T"], df["E"] = t, e
            f = CoxPHFitter(penalizer=1e-6).fit(df, "T", "E")
            return f

        try:
            f = multi(keep)
            pv = f.summary["p"].to_numpy()
            sel = keep[pv < self.p_keep]
            if len(sel) == 0:
                sel = keep[np.argsort(pv)[:1]]
            f2 = multi(sel)
            self.features_, self.coef_ = sel, f2.params_.to_numpy(float)
            self.multi_p_ = f2.summary["p"].to_numpy(float)
        except Exception:                                 # a singular multivariable fit falls back to the LASSO
            self.features_, self.coef_ = keep, coef[keep]
            self.multi_p_ = np.full(len(keep), np.nan)
        return self

    def predict(self, X):
        if len(self.features_) == 0:
            return np.zeros(len(X))
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return Z[:, self.features_] @ self.coef_


# --------------------------------------------------------------------------- time-dependent ROC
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
