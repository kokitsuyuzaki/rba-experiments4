"""Preprocessing steps that can be fitted on one set of samples and applied to another."""
import numpy as np
from scipy import stats
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["bh", "Select", "welch_p", "anova_p", "wilcoxon_p", "corr_p", "limma_p", "ProjPCA", "ProjNMF", "Tucker", "CP",
           "ComBat", "Oversample", "Log", "Keep"]

def bh(p):
    p = np.asarray(p, float); ok = np.isfinite(p); q = np.full(p.shape, np.nan); v = p[ok]; o = np.argsort(v); m = len(v)
    a = np.minimum.accumulate((v[o] * m / np.arange(1, m + 1))[::-1])[::-1]; r = np.empty(m); r[o] = np.minimum(a, 1); q[ok] = r
    return q

def _two(X, y):
    c = np.unique(y); assert len(c) == 2, "two classes required"
    return X[y == c[0]], X[y == c[1]]
def welch_p(X, y): return np.nan_to_num(stats.ttest_ind(*_two(X, y), equal_var=False).pvalue, nan=1.0)
def anova_p(X, y): return np.nan_to_num(stats.f_oneway(*[X[y == c] for c in np.unique(y)]).pvalue, nan=1.0)
def wilcoxon_p(X, y): return np.nan_to_num(stats.mannwhitneyu(*_two(X, y), method="asymptotic").pvalue, nan=1.0)
def corr_p(X, y):
    Xc = X - X.mean(0); yc = y - y.mean(); d = np.sqrt((Xc**2).sum(0) * (yc**2).sum()); r = np.divide(Xc.T @ yc, d, out=np.zeros(X.shape[1]), where=d > 0)
    r = np.clip(r, -1 + 1e-12, 1 - 1e-12); n = len(y); return 2 * stats.t.sf(np.abs(r) * np.sqrt((n - 2) / (1 - r**2)), n - 2)
def limma_p(X, y):
    """Two-group moderated t (Smyth 2004), empirical-Bayes variance shrinkage."""
    from scipy.special import digamma, polygamma
    a, b = _two(X, y); n1, n2 = len(a), len(b); d = n1 + n2 - 2
    s2 = (a.var(0, ddof=1) * (n1 - 1) + b.var(0, ddof=1) * (n2 - 1)) / d; ok = s2 > 0
    e = np.log(s2[ok]) - digamma(d / 2) + np.log(d / 2); t = e.var(ddof=1) - polygamma(1, d / 2)
    if t > 0:
        x = 0.5 + 1 / t
        for _ in range(50): x = x + polygamma(1, x) * (1 - polygamma(1, x) / t) / polygamma(2, x)
        d0, s0 = 2 * x, np.exp(e.mean() + digamma(x) - np.log(x))
        post, df = (d0 * s0 + d * s2) / (d0 + d), d0 + d
    else: post, df = np.full_like(s2, np.exp(e.mean())), np.inf
    tt = np.divide(a.mean(0) - b.mean(0), np.sqrt(post * (1 / n1 + 1 / n2)), out=np.zeros_like(s2), where=post > 0)
    return 2 * stats.t.sf(np.abs(tt), min(df, d * 1e6))

class Select(BaseEstimator, TransformerMixin):
    """Univariate selection by a p-value function; k best, or alpha (raw or BH), with optional |mean difference| cutoff."""
    def __init__(self, func=welch_p, k=None, alpha=None, adjust=False, min_diff=None, min_k=1):
        self.func, self.k, self.alpha, self.adjust, self.min_diff, self.min_k = func, k, alpha, adjust, min_diff, min_k
    def fit(self, X, y):
        X = np.asarray(X, float); p = self.func(X, np.asarray(y)); q = bh(p) if self.adjust else p; m = np.ones(len(p), bool)
        if self.alpha is not None: m &= q < self.alpha
        if self.min_diff is not None: a, b = _two(X, np.asarray(y)); m &= np.abs(a.mean(0) - b.mean(0)) >= self.min_diff
        o = np.argsort(p, kind="stable")
        if self.k is not None: t = np.zeros(len(p), bool); t[[i for i in o if m[i]][: self.k]] = True; m = t
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_: m = np.zeros(len(p), bool); m[o[: self.min_k]] = True
        self.p_, self.mask_ = p, m; return self
    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, self.mask_]

class Keep(BaseEstimator, TransformerMixin):
    """Generic feature filter: rule(X, y) -> boolean mask."""
    def __init__(self, rule): self.rule = rule
    def fit(self, X, y=None): self.mask_ = np.asarray(self.rule(np.asarray(X), y), bool); return self
    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X)[:, self.mask_]

class Log(BaseEstimator, TransformerMixin):
    """Fixed per-value transform; learns nothing."""
    def __init__(self, offset=1.0): self.offset = offset
    def fit(self, X, y=None): return self
    def transform(self, X): return np.log2(np.asarray(X, float) + self.offset)

class ProjPCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=2, scale=False): self.n_components, self.scale = n_components, scale
    def fit(self, X, y=None):
        X = np.asarray(X, float); self.mu_ = X.mean(0); s = X.std(0, ddof=1) if self.scale else np.ones(X.shape[1]); self.sd_ = np.where(s > 0, s, 1)
        u, d, vt = np.linalg.svd((X - self.mu_) / self.sd_, full_matrices=False); vt = vt[: self.n_components]
        self.V_ = (vt * np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])[:, None]).T; return self
    def transform(self, X): return ((np.asarray(X, float) - self.mu_) / self.sd_) @ self.V_

class ProjNMF(BaseEstimator, TransformerMixin):
    """X (samples x features) ~ W H; H learned on the fitting rows, W of any row by non-negative least squares."""
    def __init__(self, n_components=5, max_iter=500, random_state=0): self.n_components, self.max_iter, self.random_state = n_components, max_iter, random_state
    def fit(self, X, y=None):
        from sklearn.decomposition import NMF
        m = NMF(self.n_components, init="nndsvda", max_iter=self.max_iter, random_state=self.random_state).fit(np.asarray(X, float)); self.H_ = m.components_; return self
    def transform(self, X): return np.array([nnls(self.H_.T, x)[0] for x in np.asarray(X, float)])

def _unfold(T, m): return np.moveaxis(T, m, 0).reshape(T.shape[m], -1)

class Tucker(BaseEstimator, TransformerMixin):
    """HOOI on a tensor with samples in mode 0. New samples get least-squares coordinates in the span of the sample-mode core unfolding."""
    def __init__(self, ranks=(3, 3, 3), n_iter=100, tol=1e-8): self.ranks, self.n_iter, self.tol = ranks, n_iter, tol
    def fit(self, T, y=None):
        T = np.asarray(T, float); N = T.ndim; r = [min(a, b) for a, b in zip(self.ranks, T.shape)]
        U = [np.linalg.svd(_unfold(T, m), full_matrices=False)[0][:, : r[m]] for m in range(N)]; last = 0
        for _ in range(self.n_iter):
            for m in range(N):
                Y = T
                for j in range(N):
                    if j != m: Y = np.moveaxis(np.tensordot(U[j].T, Y, (1, j)), 0, j)
                U[m] = np.linalg.svd(_unfold(Y, m), full_matrices=False)[0][:, : r[m]]
            G = T
            for j in range(N): G = np.moveaxis(np.tensordot(U[j].T, G, (1, j)), 0, j)
            f = np.linalg.norm(G)
            if abs(f - last) <= self.tol * f: break
            last = f
        self.U_, self.G_ = U, G; self.fit_scores_ = U[0]; return self
    def transform(self, T):
        Y = np.asarray(T, float)
        for j in range(1, Y.ndim): Y = np.moveaxis(np.tensordot(self.U_[j].T, Y, (1, j)), 0, j)
        return np.linalg.lstsq(_unfold(self.G_, 0).T, _unfold(Y, 0).T, rcond=None)[0].T

class CP(BaseEstimator, TransformerMixin):
    """CP by ALS; non-sample factors fixed and sample loadings solved by least squares for any sample."""
    def __init__(self, rank=3, n_iter=500, random_state=0): self.rank, self.n_iter, self.random_state = rank, n_iter, random_state
    def fit(self, T, y=None):
        from tensorly.decomposition import parafac
        w, F = parafac(np.asarray(T, float), self.rank, n_iter_max=self.n_iter, init="svd", random_state=self.random_state, normalize_factors=False, tol=1e-9)
        self.F_ = [np.asarray(f) for f in F]; self.w_ = np.asarray(w); K = self.F_[1]
        for f in self.F_[2:]: K = np.einsum("ir,jr->ijr", K, f).reshape(-1, K.shape[1])
        self.K_ = K * self.w_; return self
    def transform(self, T): return np.linalg.lstsq(self.K_, _unfold(np.asarray(T, float), 0).T, rcond=None)[0].T

class ComBat(BaseEstimator, TransformerMixin):
    """Parametric ComBat (Johnson 2007). Rows are [batch, covariates..., features...]; n_cov design columns follow the batch code.
    Location/scale parameters come from the fitting rows; new rows need a batch seen in fitting."""
    def __init__(self, n_cov=0, tol=1e-4): self.n_cov, self.tol = n_cov, tol
    def fit(self, X, y=None):
        X = np.asarray(X, float); b, C, D = X[:, 0], X[:, 1:1 + self.n_cov], X[:, 1 + self.n_cov:]
        self.batches_ = np.unique(b); B = (b[:, None] == self.batches_).astype(float); nb = B.sum(0); M = np.hstack([B, C])
        beta = np.linalg.lstsq(M, D, rcond=None)[0]; k = len(nb); self.alpha_ = nb @ beta[:k] / len(b); self.beta_ = beta[k:]
        v = ((D - M @ beta) ** 2).mean(0); self.sd_ = np.sqrt(np.where(v > 0, v, 1)); Z = (D - self.alpha_ - C @ self.beta_) / self.sd_
        self.g_, self.d_ = [], []
        for i in range(k):
            z = Z[B[:, i] == 1]; n = len(z); gh = z.mean(0); dh = z.var(0, ddof=1) if n > 1 else np.ones(D.shape[1]); dh = np.where(dh > 0, dh, 1)
            gb, t2, m, s2 = gh.mean(), gh.var(ddof=1), dh.mean(), dh.var(ddof=1)
            g, d = gh, dh
            if n < 2 or not np.isfinite(s2) or s2 <= 0:
                # a batch with one row, or one whose scale estimate carries no spread across features, gives the
                # empirical-Bayes prior nothing to estimate from; its own estimates are used unshrunk instead
                self.g_.append(g); self.d_.append(d); continue
            a, c = (2 * s2 + m**2) / s2, (m * s2 + m**3) / s2
            for _ in range(500):
                g1 = (t2 * n * gh + d * gb) / (t2 * n + d); d1 = (0.5 * ((z - g1) ** 2).sum(0) + c) / (n / 2 + a - 1)
                e = max(np.abs((g1 - g) / np.where(g == 0, 1, g)).max(), np.abs((d1 - d) / d).max()); g, d = g1, d1
                if e < self.tol: break
            self.g_.append(g); self.d_.append(d)
        return self
    def transform(self, X):
        X = np.asarray(X, float); b, C, D = X[:, 0], X[:, 1:1 + self.n_cov], X[:, 1 + self.n_cov:]; i = np.searchsorted(self.batches_, b)
        assert np.all(self.batches_[np.minimum(i, len(self.batches_) - 1)] == b), "batch absent from fitting rows"
        base = self.alpha_ + C @ self.beta_; g, d = np.array(self.g_)[i], np.array(self.d_)[i]
        return ((D - base) / self.sd_ - g) / np.sqrt(d) * self.sd_ + base

class Oversample(BaseEstimator):
    """Random duplication, or a wrapper around an imblearn over-sampler; original rows come first."""
    def __init__(self, sampler=None, random_state=0): self.sampler, self.random_state = sampler, random_state
    def fit_resample(self, X, y):
        from sklearn.base import clone
        if self.sampler is not None: return clone(self.sampler).set_params(random_state=self.random_state).fit_resample(X, y)
        r = np.random.default_rng(self.random_state); c, n = np.unique(y, return_counts=True)
        i = np.concatenate([np.arange(len(y))] + [r.choice(np.flatnonzero(y == a), n.max() - m) for a, m in zip(c, n)]); return X[i], y[i]
