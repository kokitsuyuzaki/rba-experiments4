"""Fittable steps and estimators for P0040.

Column layout everywhere: X = [ n_cov clinical/molecular covariates | gene columns ].
y is the (n, 2) array [time, event] that rba4 uses for survival tasks.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold

__all__ = ["cox_score_p", "ScreenCox", "ZScoreGenes", "CoxnetCV", "CoxPH", "PCACox", "RSF", "bh"]

from rba4.steps import bh


# ---------------------------------------------------------------------------------------------------------------
# covariate-adjusted univariate Cox screening
# ---------------------------------------------------------------------------------------------------------------
def _null_beta(Z, time, event, n_iter=50, tol=1e-9):
    """Newton-Raphson for the Cox partial likelihood (Breslow ties) with covariates Z only."""
    o = np.argsort(time, kind="stable")
    Z, t, d = Z[o], time[o], event[o]
    # first index of the risk set {T >= t_k} for each distinct event time
    te = np.unique(t[d == 1])
    start = np.searchsorted(t, te, side="left")
    dk = np.array([(d[(t == x)] == 1).sum() for x in te], float)
    b = np.zeros(Z.shape[1])
    for _ in range(n_iter):
        th = np.exp(np.clip(Z @ b, -50, 50))
        rs = lambda A: np.cumsum(np.add.reduceat(A, start, axis=0)[::-1], 0)[::-1]
        S0 = rs(th[:, None])[:, 0]
        S1 = rs(th[:, None] * Z)
        S2 = rs(th[:, None, None] * Z[:, :, None] * Z[:, None, :])
        m = S1 / S0[:, None]
        U = (Z[d == 1].sum(0)) - (dk[:, None] * m).sum(0)
        I = (dk[:, None, None] * (S2 / S0[:, None, None] - m[:, :, None] * m[:, None, :])).sum(0)
        step = np.linalg.solve(I + 1e-10 * np.eye(len(b)), U)
        b = b + step
        if np.abs(step).max() < tol:
            break
    return b


def cox_score_p(G, Z, time, event, chunk=4000):
    """Rao score test p-value for adding each column of G to a Cox model already containing Z (Breslow ties).

    Equivalent to the score test of coxph(Surv(time, event) ~ Z + g) against coxph(~ Z), computed for blocks of
    `chunk` columns of G at a time; the nuisance coefficients are profiled out through the inverse information.
    """
    G = np.asarray(G, float); Z = np.asarray(Z, float)
    b = _null_beta(Z, np.asarray(time, float), np.asarray(event, float))
    return np.concatenate([_score_block(G[:, i:i + chunk], Z, time, event, b) for i in range(0, G.shape[1], chunk)])


def _score_block(G, Z, time, event, b):
    o = np.argsort(np.asarray(time, float), kind="stable")
    G, Z, t, d = G[o], Z[o], np.asarray(time, float)[o], np.asarray(event, float)[o]
    th = np.exp(np.clip(Z @ b, -50, 50))
    te = np.unique(t[d == 1]); start = np.searchsorted(t, te, side="left")
    dk = np.array([(d[(t == x)] == 1).sum() for x in te], float)

    def rsum(A):
        """Risk-set sums sum_{T_i >= t_k} A_i for every distinct event time, in one pass over the rows."""
        B = np.add.reduceat(A, start, axis=0)                       # sums of the blocks between the break points
        return np.cumsum(B[::-1], 0)[::-1]

    thG = th[:, None] * G
    S0 = rsum(th[:, None])[:, 0]
    S1g = rsum(thG); S2gg = rsum(thG * G)
    S1z = rsum(th[:, None] * Z)
    mg = S1g / S0[:, None]; mz = S1z / S0[:, None]
    U = (G[d == 1].sum(0)) - (dk[:, None] * mg).sum(0)
    Igg = (dk[:, None] * (S2gg / S0[:, None] - mg ** 2)).sum(0)
    q = Z.shape[1]
    Igz = np.empty((len(U), q))
    for j in range(q):
        S2 = rsum(thG * Z[:, j:j + 1])
        Igz[:, j] = (dk[:, None] * (S2 / S0[:, None] - mg * mz[:, j:j + 1])).sum(0)
    ZZ = th[:, None, None] * Z[:, :, None] * Z[:, None, :]
    S2zz = np.cumsum(np.add.reduceat(ZZ, start, axis=0)[::-1], 0)[::-1]
    Izz = (dk[:, None, None] * (S2zz / S0[:, None, None] - mz[:, :, None] * mz[:, None, :])).sum(0)
    W = np.linalg.solve(Izz + 1e-10 * np.eye(q), Igz.T).T
    V = Igg - (Igz * W).sum(1)
    chi = np.divide(U ** 2, V, out=np.zeros_like(U), where=V > 0)
    return stats.chi2.sf(chi, 1)


class ScreenCox(BaseEstimator, TransformerMixin):
    """Keep the n_cov covariate columns always; keep genes whose BH-adjusted score p-value is below `fdr`.

    `min_k` guards against a fold in which no gene passes: the best `min_k` genes are kept instead.
    """

    def __init__(self, n_cov=5, fdr=0.06, min_k=5):
        self.n_cov, self.fdr, self.min_k = n_cov, fdr, min_k

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        Z, G = X[:, :self.n_cov], X[:, self.n_cov:]
        p = cox_score_p(G, Z, y[:, 0], y[:, 1])
        q = bh(p)
        m = q < self.fdr
        if m.sum() < self.min_k:
            m = np.zeros(len(p), bool); m[np.argsort(p, kind="stable")[:self.min_k]] = True
        self.p_, self.q_ = p, q
        self.mask_ = np.concatenate([np.ones(self.n_cov, bool), m])
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class ZScoreGenes(BaseEstimator, TransformerMixin):
    """Per-gene z-score ('Expression values were log2-transformed and standardized (z-scores)'); covariates untouched."""

    def __init__(self, n_cov=5):
        self.n_cov = n_cov

    def fit(self, X, y=None):
        G = np.asarray(X, float)[:, self.n_cov:]
        self.mu_ = G.mean(0); s = G.std(0, ddof=1); self.sd_ = np.where(s > 0, s, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, float).copy()
        X[:, self.n_cov:] = (X[:, self.n_cov:] - self.mu_) / self.sd_
        return X


# ---------------------------------------------------------------------------------------------------------------
# estimators.  predict() returns the linear predictor / risk score; higher means higher risk.
# ---------------------------------------------------------------------------------------------------------------
def _surv(y):
    from sksurv.util import Surv
    y = np.asarray(y, float)
    return Surv.from_arrays(y[:, 1].astype(bool), y[:, 0])


class CoxnetCV(BaseEstimator):
    """Penalised Cox (glmnet parameterisation) with the shrinkage parameter chosen by k-fold CV on the fitting rows.

    l1_ratio 1 = LASSO, 0.5 = Elastic Net, ~0 = Ridge.  `cv` folds of the training rows are scored by the
    cross-validated partial likelihood deviance, the paper's "hyperparameter tuning ... within the cross-validation
    framework"; the model is then refitted on all fitting rows at the chosen value.
    """

    def __init__(self, l1_ratio=0.5, cv=5, n_alphas=50, random_state=0, max_iter=100000):
        self.l1_ratio, self.cv, self.n_alphas, self.random_state, self.max_iter = l1_ratio, cv, n_alphas, random_state, max_iter

    def _new(self, **kw):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        r = max(self.l1_ratio, 1e-8)
        return CoxnetSurvivalAnalysis(l1_ratio=r, max_iter=self.max_iter, fit_baseline_model=False, **kw)

    def fit(self, X, y):
        X = np.asarray(X, float); S = _surv(y)
        path = self._new(n_alphas=self.n_alphas, alpha_min_ratio=0.01).fit(X, S)
        alphas = np.asarray(path.alphas_)
        sc = np.full((self.cv, len(alphas)), np.nan)
        for f, (tr, te) in enumerate(KFold(self.cv, shuffle=True, random_state=self.random_state).split(X)):
            try:
                m = self._new(alphas=alphas).fit(X[tr], _surv(np.asarray(y, float)[tr]))
            except Exception:
                continue
            for j in range(len(alphas)):
                try:
                    r = m.predict(X[te], alpha=alphas[j])
                    sc[f, j] = _cindex(np.asarray(y, float)[te], r)
                except Exception:
                    pass
        mean = np.nanmean(sc, 0)
        self.alpha_ = alphas[int(np.nanargmax(mean))] if np.isfinite(mean).any() else alphas[-1]
        self.model_ = self._new(alphas=alphas).fit(X, S)
        self.coef_ = self.model_.coef_[:, list(alphas).index(self.alpha_)]
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float), alpha=self.alpha_)

    def survival_function(self, Xtr, ytr, Xte, times):
        return _breslow(np.asarray(ytr, float), self.predict(Xtr), self.predict(Xte), times)


class CoxPH(BaseEstimator):
    """Unpenalised Cox, for the baseline clinical model (ridge-stabilised when needed)."""

    def __init__(self, alpha=1e-6):
        self.alpha = alpha

    def fit(self, X, y):
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        self.model_ = CoxPHSurvivalAnalysis(alpha=self.alpha).fit(np.asarray(X, float), _surv(y))
        self.coef_ = self.model_.coef_
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float))

    def survival_function(self, Xtr, ytr, Xte, times):
        return _breslow(np.asarray(ytr, float), self.predict(Xtr), self.predict(Xte), times)


class PCACox(BaseEstimator):
    """PCA on the gene columns, components plus the covariates in an unpenalised Cox model."""

    def __init__(self, n_components=5, n_cov=5, alpha=1e-6):
        self.n_components, self.n_cov, self.alpha = n_components, n_cov, alpha

    def _tf(self, X):
        X = np.asarray(X, float)
        return np.hstack([X[:, :self.n_cov], (X[:, self.n_cov:] - self.mu_) @ self.V_])

    def fit(self, X, y):
        X = np.asarray(X, float); G = X[:, self.n_cov:]
        self.mu_ = G.mean(0)
        k = min(self.n_components, min(G.shape) - 1)
        self.V_ = np.linalg.svd(G - self.mu_, full_matrices=False)[2][:k].T
        self.inner_ = CoxPH(self.alpha).fit(self._tf(X), y)
        return self

    def predict(self, X):
        return self.inner_.predict(self._tf(X))

    def survival_function(self, Xtr, ytr, Xte, times):
        return _breslow(np.asarray(ytr, float), self.predict(Xtr), self.predict(Xte), times)


class RSF(BaseEstimator):
    def __init__(self, n_estimators=500, random_state=0, n_jobs=1, min_samples_leaf=3):
        self.n_estimators, self.random_state, self.n_jobs, self.min_samples_leaf = n_estimators, random_state, n_jobs, min_samples_leaf

    def fit(self, X, y):
        from sksurv.ensemble import RandomSurvivalForest
        self.model_ = RandomSurvivalForest(n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                                           random_state=self.random_state, n_jobs=self.n_jobs).fit(np.asarray(X, float), _surv(y))
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, float))

    def survival_function(self, Xtr, ytr, Xte, times):
        fs = self.model_.predict_survival_function(np.asarray(Xte, float))
        return np.array([f(np.clip(times, f.x[0], f.x[-1])) for f in fs])


# ---------------------------------------------------------------------------------------------------------------
def _cindex(y, risk):
    from lifelines.utils import concordance_index
    y = np.asarray(y, float)
    return concordance_index(y[:, 0], -np.asarray(risk, float), y[:, 1])


def _breslow(ytr, r_tr, r_te, times):
    """Breslow baseline cumulative hazard from the fitting rows -> S(t | x) for the test rows."""
    t, d = ytr[:, 0], ytr[:, 1]
    o = np.argsort(t, kind="stable"); t, d, w = t[o], d[o], np.exp(np.clip(np.asarray(r_tr, float)[o], -50, 50))
    te = np.unique(t[d == 1]); start = np.searchsorted(t, te, side="left")
    S0 = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])[start]
    dk = np.array([(d[t == x] == 1).sum() for x in te], float)
    H0 = np.cumsum(np.divide(dk, S0, out=np.zeros_like(dk), where=S0 > 0))
    Ht = np.interp(times, te, H0, left=0.0, right=H0[-1] if len(H0) else 0.0)
    return np.exp(-np.outer(np.exp(np.clip(np.asarray(r_te, float), -50, 50)), Ht))
