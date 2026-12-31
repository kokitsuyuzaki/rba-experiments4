"""N0051 (doi:10.3389/fimmu.2022.836576): the pyroptosis-related lncRNA risk signature.

Each row of the working matrix is [lncRNA expression | the 52 pyroptosis-related genes]; the co-expression
filter is the first fitted step and returns the lncRNA block alone. Survival labels are a two-column array
(time in days, event).

Steps, in the paper's order:
  coexp  "The corelation between PRGs and the lncRNAs was identified using Pearson's correlation analysis
          while keeping |Pearson R| > 0.4 and P < 0.001" (Methods)        -> 307 PR-lncRNAs
  de     "We conducted a differential expression analysis of PR-lncRNAs using the P < 0.05 and |log2FC| >= 1
          criterion" (Methods), tumour against solid-tissue normal        -> 209 PR-lncRNAs
  ucox   "using univariate Cox regression analysis, 71 pyroptosis-associated prognostic lncRNAs were filtered
          from the entire dataset" (Results)                              -> 71 candidates
then, inside the training set only, LASSO Cox with the penalty chosen by 10-fold cross-validation and a
multivariate Cox model picked by the lowest AIC, giving the five-lncRNA risk score.

The 50 solid-tissue-normal arrays are a fixed reference panel in every condition: they are never evaluated,
carry no survival outcome and are not rows of the matrix, so they cannot transmit a held-out patient's label.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin

EPS = 1e-12


def split(Z, n_prg):
    Z = np.asarray(Z, float); return Z[:, :Z.shape[1] - n_prg], Z[:, Z.shape[1] - n_prg:]


# ---------------------------------------------------------------- Cox partial likelihood (Breslow ties)
def _order(time, event):
    o = np.argsort(time, kind="stable"); return o


def _risk_index(ts):
    """Index, for each row of a descending-time ordering, of the last row sharing its event time."""
    uniq, first = np.unique(ts[::-1], return_index=True)
    last = len(ts) - 1 - first
    pos = np.searchsorted(-uniq[::-1], -ts, side="left")
    return last[::-1][pos]


def cox_loglik(beta, X, time, event):
    """Breslow partial log-likelihood only (no derivatives); O(n p)."""
    eta = X @ beta; eta = eta - eta.max()
    o = np.argsort(-time, kind="stable")
    ws = np.exp(eta[o]); es = event[o].astype(bool); ts = time[o]
    S0 = np.cumsum(ws)[_risk_index(ts)]
    return float(eta[o][es].sum() - np.log(np.maximum(S0[es], EPS)).sum())


def cox_negloglik_grad(beta, X, time, event):
    """Breslow partial log-likelihood, its gradient and Hessian for a linear risk score."""
    eta = X @ beta; eta = eta - eta.max()
    w = np.exp(eta)
    o = np.argsort(-time, kind="stable")                       # descending: cumulative sums give risk sets
    Xs, ws, es = X[o], w[o], event[o]; ts = time[o]
    cw = np.cumsum(ws)
    cwx = np.cumsum(ws[:, None] * Xs, 0)
    cwxx = np.cumsum(ws[:, None, None] * (Xs[:, :, None] * Xs[:, None, :]), 0)
    idx = _risk_index(ts)     # ties: rows sharing an event time share the risk set of the last of them
    S0, S1, S2 = cw[idx], cwx[idx], cwxx[idx]
    d = es.astype(bool)
    ll = float((eta[o][d]).sum() - np.log(np.maximum(S0[d], EPS)).sum())
    g = Xs[d].sum(0) - (S1[d] / np.maximum(S0[d], EPS)[:, None]).sum(0)
    m = S1[d] / np.maximum(S0[d], EPS)[:, None]
    H = -(S2[d] / np.maximum(S0[d], EPS)[:, None, None]).sum(0) + np.einsum("ij,ik->jk", m, m)
    return -ll, -g, -H


def cox_fit(X, time, event, max_iter=50, tol=1e-8, ridge=1e-8):
    X = np.asarray(X, float); b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        nll, g, H = cox_negloglik_grad(b, X, time, event)
        try: step = np.linalg.solve(H + ridge * np.eye(len(b)), -g)
        except np.linalg.LinAlgError: break
        if not np.all(np.isfinite(step)): break
        t = 1.0
        for _ in range(30):
            nb = b + t * step
            if -cox_loglik(nb, X, time, event) <= nll + 1e-12: break
            t /= 2
        if np.max(np.abs(t * step)) < tol: b = nb; break
        b = nb
    nll, g, H = cox_negloglik_grad(b, X, time, event)
    try: cov = np.linalg.inv(H + ridge * np.eye(len(b)))
    except np.linalg.LinAlgError: cov = np.full((len(b), len(b)), np.nan)
    return b, cov, -nll


def cox_univariate_p(X, time, event):
    """Wald P-value of a single-covariate Cox model, one per column."""
    p = np.ones(X.shape[1])
    for j in range(X.shape[1]):
        b, cov, _ = cox_fit(X[:, [j]], time, event)
        se = np.sqrt(cov[0, 0]) if np.isfinite(cov[0, 0]) and cov[0, 0] > 0 else np.nan
        if np.isfinite(se) and se > 0: p[j] = 2 * stats.norm.sf(abs(b[0] / se))
    return p


# ---------------------------------------------------------------- fitted steps
class CoExpress(BaseEstimator, TransformerMixin):
    """lncRNAs correlated with at least one pyroptosis-related gene; returns the lncRNA block alone."""
    def __init__(self, n_prg=52, r_min=0.4, alpha=1e-3): self.n_prg, self.r_min, self.alpha = n_prg, r_min, alpha
    def fit(self, X, y=None):
        L, P = split(X, self.n_prg); n = len(L)
        Lc = L - L.mean(0); Pc = P - P.mean(0)
        sl = np.sqrt((Lc ** 2).sum(0)); sp = np.sqrt((Pc ** 2).sum(0))
        R = (Lc.T @ Pc) / np.maximum(np.outer(sl, sp), EPS)
        R = np.clip(R, -1 + 1e-12, 1 - 1e-12)
        t = np.abs(R) * np.sqrt((n - 2) / (1 - R ** 2))
        pv = 2 * stats.t.sf(t, n - 2)
        self.mask_ = ((np.abs(R) > self.r_min) & (pv < self.alpha)).any(1)
        if self.mask_.sum() < 2: self.mask_ = np.abs(R).max(1) >= np.sort(np.abs(R).max(1))[-2]
        return self
    def get_support(self): return self.mask_
    def transform(self, X):
        L, _ = split(X, self.n_prg); return L[:, self.mask_]


class DiffExpress(BaseEstimator, TransformerMixin):
    """Tumour-versus-normal filter on the lncRNA block; the pyroptosis-gene block passes through unchanged.

    The paper filters by co-expression first and then by differential expression, but both are per-feature
    criteria that do not depend on which other features are present, so their intersection - and therefore the
    feature set - is the same in either order. This step is placed first only so that the fixed normal panel
    can keep the full, unfiltered set of lncRNA columns.
    """
    def __init__(self, normal=None, n_prg=52, alpha=0.05, lfc=1.0):
        self.normal, self.n_prg, self.alpha, self.lfc = normal, n_prg, alpha, lfc
    def fit(self, X, y=None):
        T, _ = split(X, self.n_prg); N = np.asarray(self.normal, float)
        assert N.shape[1] == T.shape[1], (N.shape, T.shape)
        with np.errstate(all="ignore"):
            pv = np.nan_to_num(stats.mannwhitneyu(T, N, method="asymptotic").pvalue, nan=1.0)
            lfc = np.log2(T.mean(0) + 1) - np.log2(N.mean(0) + 1)
        self.p_, self.lfc_ = pv, lfc
        self.mask_ = (pv < self.alpha) & (np.abs(lfc) >= self.lfc)
        if self.mask_.sum() < 2: self.mask_ = np.abs(lfc) >= np.sort(np.abs(lfc))[-2]
        return self
    def get_support(self): return self.mask_
    def transform(self, X):
        L, P = split(X, self.n_prg); return np.hstack([L[:, self.mask_], P])


class UniCox(BaseEstimator, TransformerMixin):
    """Univariate Cox screen, P < alpha."""
    def __init__(self, alpha=0.05, min_k=2): self.alpha, self.min_k = alpha, min_k
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.p_ = cox_univariate_p(X, y[:, 0], y[:, 1])
        m = self.p_ < self.alpha
        if m.sum() < self.min_k:
            m = np.zeros(len(self.p_), bool); m[np.argsort(self.p_)[: self.min_k]] = True
        self.mask_ = m; return self
    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, self.mask_]


# ---------------------------------------------------------------- the risk model
class CoxLassoAIC(BaseEstimator, RegressorMixin):
    """LASSO Cox with the penalty chosen by k-fold cross-validation of the partial likelihood, then a
    multivariate Cox model reduced by backward selection on the AIC. predict() returns the risk score."""
    def __init__(self, cv=10, n_alphas=50, random_state=0, max_features=30):
        self.cv, self.n_alphas, self.random_state, self.max_features = cv, n_alphas, random_state, max_features

    def _path(self, X, t, e):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        yy = np.array([(bool(a), b) for a, b in zip(e, t)], dtype=[("event", bool), ("time", float)])
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=self.n_alphas, alpha_min_ratio=0.01,
                                   fit_baseline_model=False)
        m.fit(X, yy); return m

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); t, e = y[:, 0], y[:, 1]
        self.mu_, self.sd_ = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        Z = (X - self.mu_) / self.sd_
        full = self._path(Z, t, e); alphas = full.alphas_
        rng = np.random.default_rng(self.random_state)
        fold = rng.permutation(np.arange(len(t)) % self.cv)
        dev = np.zeros(len(alphas)); cnt = np.zeros(len(alphas))
        for k in range(self.cv):
            tr, te = fold != k, fold == k
            if e[te].sum() < 1 or e[tr].sum() < 2: continue
            try: mk = self._path(Z[tr], t[tr], e[tr])
            except Exception: continue
            C = mk.coef_
            for i, a in enumerate(alphas):
                j = int(np.argmin(np.abs(mk.alphas_ - a)))
                b = C[:, j]
                # cv.glmnet's Cox deviance: full-data partial likelihood minus the leave-fold-out one
                dev[i] += -2 * (cox_loglik(b, Z, t, e) - cox_loglik(b, Z[tr], t[tr], e[tr])); cnt[i] += 1
        dev = np.where(cnt > 0, dev / np.maximum(cnt, 1), np.inf)
        self.alpha_ = float(alphas[int(np.argmin(dev))]); self.dev_ = dev
        j = int(np.argmin(np.abs(full.alphas_ - self.alpha_)))
        keep = np.flatnonzero(np.abs(full.coef_[:, j]) > 0)
        if len(keep) == 0: keep = np.argsort(-np.abs(full.coef_[:, -1]))[:1]
        if len(keep) > self.max_features:
            keep = keep[np.argsort(-np.abs(full.coef_[keep, j]))[: self.max_features]]
        # backward selection on the AIC
        cur = list(keep)
        b, _, ll = cox_fit(Z[:, cur], t, e); aic = -2 * ll + 2 * len(cur)
        improved = True
        while improved and len(cur) > 1:
            improved = False
            for drop in list(cur):
                trial = [c for c in cur if c != drop]
                bt, _, llt = cox_fit(Z[:, trial], t, e); a2 = -2 * llt + 2 * len(trial)
                if a2 < aic - 1e-9: cur, b, aic, improved = trial, bt, a2, True
        self.features_, self.coef_, self.aic_ = np.array(cur), b, aic
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return Z[:, self.features_] @ self.coef_


# ---------------------------------------------------------------- time-dependent ROC
def km_at(time, event, t_star, mask=None):
    """Kaplan-Meier survival at one horizon, for a subset of the rows; vectorised over the event times."""
    t = time if mask is None else time[mask]
    d = event if mask is None else event[mask]
    ev = np.unique(t[(d > 0) & (t <= t_star)])
    if len(ev) == 0: return 1.0
    at = (t[:, None] >= ev[None, :]).sum(0)
    de = ((t[:, None] == ev[None, :]) & (d[:, None] > 0)).sum(0)
    return float(np.prod(1.0 - de / np.maximum(at, 1)))


def km(time, event, grid=None):
    """Step function of the Kaplan-Meier estimate; kept for inspection."""
    t = np.asarray(time, float); d = np.asarray(event, float)
    o = np.argsort(t, kind="stable"); t, d = t[o], d[o]
    uniq = np.unique(t)
    S = np.array([km_at(t, d, u) for u in uniq])
    if grid is None: return uniq, S
    i = np.searchsorted(uniq, grid, side="right") - 1
    return np.where(i >= 0, S[np.clip(i, 0, len(S) - 1)], 1.0)


def survival_roc_km(time, event, marker, t_star):
    """Heagerty's KM estimator of the time-dependent ROC (R survivalROC, method = "KM")."""
    time = np.asarray(time, float); event = np.asarray(event, float); m = np.asarray(marker, float)
    St = km_at(time, event, t_star)
    if St <= 0 or St >= 1: return np.nan
    cuts = np.unique(m); tp, fp = [], []
    for c in np.concatenate([[-np.inf], cuts]):
        sub = m > c; pc = sub.mean()
        if pc == 0: tp.append(0.0); fp.append(0.0); continue
        Sc = km_at(time, event, t_star, sub)
        fp.append(Sc * pc / St)
        tp.append((1 - Sc) * pc / (1 - St))
    tp = np.clip(np.array(tp), 0, 1); fp = np.clip(np.array(fp), 0, 1)
    o = np.argsort(fp); fp, tp = fp[o], tp[o]
    fp = np.concatenate([[0], fp, [1]]); tp = np.concatenate([[0], tp, [1]])
    return float(np.trapezoid(tp, fp))
