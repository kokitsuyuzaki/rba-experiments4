"""N0004 (doi:10.1016/j.csbj.2022.07.022): MSPJ and the comparison gene-selection methods as fittable steps.

Reimplemented from the paper and from the released R code
(https://github.com/libcell/MSPJ, chunks 01, 03-08), which is the E3 evidence for the order of operations.

MSPJ is "the overlap of DEGs from three methods": a resampling meta-analysis, SVM-RFE and a permutation test.

* Meta-analysis (`Chunk01::generateSubGroup` + `Chunk01::batchMeta`, called from Chunk03/04): 40 sub-datasets are
  drawn without replacement, each quantile-normalised, each required to keep at least three samples per group;
  for every gene the 40 standardised mean differences are pooled with `meta::metacont(sm="SMD")`, and a gene is
  called up-regulated when the lower limit of both the fixed- and the random-effect 95 % interval exceeds 0.5,
  down-regulated when both upper limits fall below -0.5.
* Permutation test (`Chunk06`): `coin::independence_test` with its default asymptotic null distribution, p < 0.05.
  The asymptotic two-sample linear statistic has a closed form, which is what `_perm_p` computes, so this
  component is exact and deterministic rather than simulated.
* SVM-RFE (`Chunk05`): `deg.svm <- top.features$FeatureName` is the *complete* ranked feature list, so in the
  released code the third list never removes anything and `deg.int` equals the meta-analysis list intersected
  with the permutation list. `svm_rfe_rank` below reproduces the ranking itself (multiple SVM-RFE, k = 5,
  halve.above = 1000, linear kernel, cost 10, features scaled inside each call) and is used once on the full data
  to check whether a top-30 % cut-off — the rank cut-off the paper states for rank-based lists — would change the
  ten genes that go to the classifier.

Both the selected gene set and its order matter: Chunk07 takes `deg.int[1:10]`, and `intersect` in R keeps the
order of its first argument, so the ten genes are the first ten of the meta-analysis list (up-regulated genes in
matrix row order, then down-regulated ones) that also pass the permutation test.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# --------------------------------------------------------------------------- helpers
def quantile_normalise(A):
    """preprocessCore::normalize.quantiles, given a samples x genes block (each sample to the same distribution)."""
    o = np.argsort(np.argsort(A, axis=1, kind="stable"), axis=1)
    return np.sort(A, axis=1).mean(0)[o]


def _perm_p(X, y):
    """coin::independence_test(gene ~ group) with the default asymptotic distribution, two-sided.

    T = sum of the values of one group; under permutation E[T] = n1*mean, Var[T] = n1*n2/(n(n-1)) * sum((x-mean)^2).
    """
    A = np.asarray(X, float); g = np.asarray(y) == np.unique(y)[0]
    n, n1 = len(g), int(g.sum()); n2 = n - n1
    m = A.mean(0); ss = ((A - m) ** 2).sum(0)
    T = A[g].sum(0); E = n1 * m
    V = n1 * n2 * ss / (n * (n - 1))
    z = np.divide(T - E, np.sqrt(V), out=np.zeros_like(m), where=V > 0)
    return 2 * stats.norm.sf(np.abs(z))


def _smd(ne, me, sde, nc, mc, sdc):
    """Hedges' g and its standard error exactly as the `meta` package computes them for sm='SMD'."""
    N = ne + nc
    sp = np.sqrt(((ne - 1) * sde ** 2 + (nc - 1) * sdc ** 2) / (N - 2))
    g = (1 - 3 / (4 * N - 9)) * np.divide(me - mc, sp, out=np.zeros_like(me), where=sp > 0)
    se = np.sqrt(1 / ne + 1 / nc + g ** 2 / (2 * (N - 3.94)))
    return g, se


def pool(TE, seTE):
    """Fixed-effect (inverse variance) and random-effect (DerSimonian-Laird) pooling over the sub-datasets.

    TE, seTE: (n_sets, n_genes). Returns the four interval limits, fixed then random.
    """
    w = 1 / seTE ** 2
    sw = w.sum(0)
    te_f = (w * TE).sum(0) / sw
    se_f = np.sqrt(1 / sw)
    k = TE.shape[0]
    Q = (w * (TE - te_f) ** 2).sum(0)
    tau2 = np.maximum(0.0, (Q - (k - 1)) / (sw - (w ** 2).sum(0) / sw))
    ws = 1 / (seTE ** 2 + tau2)
    te_r = (ws * TE).sum(0) / ws.sum(0)
    se_r = np.sqrt(1 / ws.sum(0))
    z = stats.norm.ppf(0.975)
    return (te_f - z * se_f, te_f + z * se_f, te_r - z * se_r, te_r + z * se_r)


def svm_rfe_rank(X, y, k=5, halve_above=1000, cost=10.0, random_state=0):
    """Chunk01::svmRFE. Returns the feature indices best first."""
    A = StandardScaler().fit_transform(np.asarray(X, float)); yy = np.asarray(y)
    n = A.shape[1]; surviving = np.arange(n); ranked = np.empty(n, int); pos = n
    rng = np.random.default_rng(random_state)
    while len(surviving) > 0:
        S = A[:, surviving]
        if k > 1 and len(surviving) > 1:
            fold = np.tile(np.arange(k), int(np.ceil(len(yy) / k)))[: len(yy)][rng.permutation(len(yy))]
            W = []
            for f in range(k):
                tr = fold != f
                if len(np.unique(yy[tr])) < 2:
                    continue
                m = SVC(kernel="linear", C=cost).fit(S[tr], yy[tr])
                W.append(np.asarray(m.coef_).ravel())
            W = np.array(W); W = W / np.sqrt((W ** 2).sum(1, keepdims=True))
            v = W ** 2; c = v.mean(0) / np.where(v.std(0, ddof=1) > 0, v.std(0, ddof=1), np.inf)
        else:
            m = SVC(kernel="linear", C=cost).fit(S, yy)
            c = np.asarray(m.coef_).ravel() ** 2
        order = np.argsort(c, kind="stable")
        ncut = int(round(len(surviving) / 2)) if len(surviving) > halve_above else 1
        drop = order[:ncut]
        ranked[pos - ncut:pos] = surviving[drop]; pos -= ncut
        surviving = np.delete(surviving, drop)
    return ranked


# --------------------------------------------------------------------------- selectors
class MSPJ(BaseEstimator, TransformerMixin):
    """The MSPJ gene list, cut to its first `top` genes, in the order Chunk07 takes them."""

    def __init__(self, top=10, n_sets=40, cutoff=0.5, size_min=None, alpha=0.05, order="pvalue", random_state=0):
        self.top, self.n_sets, self.cutoff, self.size_min, self.alpha, self.order, self.random_state = \
            top, n_sets, cutoff, size_min, alpha, order, random_state

    def fit(self, X, y):
        A = np.asarray(X, float); yy = np.asarray(y); n, p = A.shape
        cls = np.unique(yy); rng = np.random.default_rng(self.random_state)
        smin = self.size_min if self.size_min is not None else int((yy == cls[0]).sum())
        smin = max(8, min(smin, n))
        TE, SE = [], []
        tries = 0
        while len(TE) < self.n_sets and tries < self.n_sets * 20:
            tries += 1
            size = int(rng.integers(smin, n + 1))
            idx = rng.choice(n, size, replace=False)
            a, b = idx[yy[idx] == cls[1]], idx[yy[idx] == cls[0]]
            if len(a) < 3 or len(b) < 3:
                continue
            Q = quantile_normalise(A[idx])                         # each sub-dataset normalised on its own
            ea, eb = Q[yy[idx] == cls[1]], Q[yy[idx] == cls[0]]
            g, se = _smd(len(a), ea.mean(0), ea.std(0, ddof=1), len(b), eb.mean(0), eb.std(0, ddof=1))
            TE.append(g); SE.append(se)
        self.n_sets_used_ = len(TE)
        lo_f, hi_f, lo_r, hi_r = pool(np.array(TE), np.array(SE))
        up = (lo_r > self.cutoff) & (lo_f > self.cutoff)
        dn = (hi_r < -self.cutoff) & (hi_f < -self.cutoff) & ~up
        meta_order = np.concatenate([np.flatnonzero(up), np.flatnonzero(dn)])   # batchMeta: up genes, then down
        self.p_ = _perm_p(A, yy)
        perm = self.p_ < self.alpha
        order = np.array([i for i in meta_order if perm[i]], int)
        self.n_meta_, self.n_perm_, self.n_intersect_ = int(up.sum() + dn.sum()), int(perm.sum()), int(len(order))
        self.row_order_ = order
        if self.order == "pvalue":        # "The top 10 DEGs ... were ranked by the p-value" (section 3.3.2)
            order = order[np.argsort(self.p_[order], kind="stable")] if len(order) else order
        elif self.order != "row":         # "row" = deg.int[1:10] of the released Chunk07
            raise ValueError(self.order)
        self.order_ = order
        chosen = order[: self.top]
        if len(chosen) < 2:                                        # degenerate fold: fall back on the permutation p
            chosen = np.argsort(self.p_, kind="stable")[: self.top]
            self.fallback_ = True
        else:
            self.fallback_ = False
        self.chosen_ = chosen
        m = np.zeros(p, bool); m[chosen] = True; self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.chosen_]               # keep Chunk07's column order


class Univariate(BaseEstimator, TransformerMixin):
    """One of the comparison methods of Chunk08: the `top` genes of its own ranking."""

    def __init__(self, method="limma", top=10, alpha=0.01, random_state=0):
        self.method, self.top, self.alpha, self.random_state = method, top, alpha, random_state

    def fit(self, X, y):
        from rba4.steps import limma_p, welch_p, wilcoxon_p, bh
        A = np.asarray(X, float); yy = np.asarray(y); cls = np.unique(yy)
        if self.method == "limma":
            p = limma_p(A, yy); score = bh(p)
        elif self.method == "ttest":
            p = welch_p(A, yy); score = p
        elif self.method == "wilcoxon":
            p = wilcoxon_p(A, yy); score = p
        elif self.method == "snr":                                  # Chunk01::snr, |mu1-mu2|/(sd1+sd2)
            a, b = A[yy == cls[1]], A[yy == cls[0]]
            s = a.std(0, ddof=1) + b.std(0, ddof=1)
            score = -np.abs(np.divide(a.mean(0) - b.mean(0), s, out=np.zeros(A.shape[1]), where=s > 0))
            p = score
        elif self.method == "rf":
            # Chunk08 step 9: randomForest(mtry = 2, ntree = 1000, importance = TRUE), ranked by the importance.
            # The released ranking uses MeanDecreaseAccuracy; the impurity importance is used here instead,
            # because a permutation importance over 13,101 genes inside every fold is not affordable.
            from sklearn.ensemble import RandomForestClassifier
            rf = RandomForestClassifier(1000, max_features=2, random_state=self.random_state, n_jobs=1).fit(A, yy)
            score = -rf.feature_importances_; p = score
        else:
            raise ValueError(self.method)
        self.p_ = p
        self.chosen_ = np.argsort(score, kind="stable")[: self.top]
        m = np.zeros(A.shape[1], bool); m[self.chosen_] = True; self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.chosen_]


class E1071SVM(BaseEstimator, ClassifierMixin):
    """e1071::svm(kernel='radial', prob=TRUE): scale=TRUE, cost=1, gamma=1/ncol(x), Platt probabilities."""

    def __init__(self, random_state=0):
        self.random_state = random_state

    def fit(self, X, y):
        A = np.asarray(X, float)
        self.sc_ = StandardScaler().fit(A)
        self.est_ = SVC(kernel="rbf", C=1.0, gamma=1.0 / A.shape[1], probability=True,
                        random_state=self.random_state).fit(self.sc_.transform(A), np.asarray(y))
        self.classes_ = self.est_.classes_
        return self

    def predict(self, X):
        return self.est_.predict(self.sc_.transform(np.asarray(X, float)))

    def predict_proba(self, X):
        return self.est_.predict_proba(self.sc_.transform(np.asarray(X, float)))
