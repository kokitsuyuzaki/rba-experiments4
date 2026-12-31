"""Fitted steps of N0073, each with an out-of-sample extension.

Order of operations in the paper (Methods 2.7-2.11, Results 3.12):
  1. low-expression filtering and TMM normalisation over all 148 libraries        -> L2
     (not reproducible: GEO deposits no counts; replaced by a variance filter, see below)
  2. WGCNA signed network and module detection on the whole compartment matrix    -> L3
  3. the three modules carried forward are chosen by the correlation of their
     eigengenes with ordered developmental stage, that is, with the labels        -> L4
  4. Elastic Net multinomial logistic regression on the selected eigengenes
  5. the feature space that is reported is the best of five on the same repeated
     stratified 5-fold cross-validation that is reported                          -> L6

`VarGenes` stands in for step 1 as the fitted, all-sample, label-free filter; the gene count it
keeps is far below the paper's 24,653 and that reduction is recorded as a deviation.

`Wgcna` follows WGCNA's own definitions for the adjacency, the topological overlap and the
eigengene, and substitutes an average-linkage cut plus eigengene merging for `cutreeDynamic`,
which has no Python implementation here.  A held-out sample enters through the training
module's own principal direction: it is centred and scaled by the training rows' mean and
standard deviation and projected onto the training first right singular vector, so no held-out
sample contributes to the direction it is scored on.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["VarGenes", "Wgcna", "ModuleSelect", "DePanel"]


class VarGenes(BaseEstimator, TransformerMixin):
    """Keep the `k` genes with the largest variance among the fitting rows (no labels used)."""

    def __init__(self, k=4000):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        v = X.var(0)
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[np.argsort(-v, kind="stable")[: min(self.k, X.shape[1])]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


def _modules(X, power, min_size, merge_cut, max_modules):
    """WGCNA-style signed modules: adjacency -> topological overlap -> average linkage."""
    Z = np.asarray(X, np.float32)
    Zc = Z - Z.mean(0)
    sd = Zc.std(0)
    sd[sd == 0] = 1
    Zs = Zc / sd
    n = Z.shape[0]
    C = (Zs.T @ Zs) / max(1, n - 1)
    np.clip(C, -1, 1, out=C)
    A = np.power((1.0 + C) * 0.5, power, dtype=np.float32)
    np.fill_diagonal(A, 0.0)
    k = A.sum(0)
    L = A @ A
    denom = np.minimum.outer(k, k) + 1.0 - A
    TOM = (L + A) / np.maximum(denom, 1e-12)
    np.fill_diagonal(TOM, 1.0)
    D = 1.0 - TOM
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) * 0.5
    np.clip(D, 0, None, out=D)
    # WGCNA cuts an average-linkage tree with cutreeDynamic, which has no implementation here.
    # Average linkage on this topological-overlap distance chains into two blocks of >1,000
    # genes (checked: 2 modules of size >= 30 at every cut from 2 to 300 clusters), which is not
    # the module structure the paper describes - its named modules include royalblue and
    # orangered4, which are small modules far down WGCNA's size ranking.  Ward linkage at a
    # fixed cut reproduces that kind of structure (about 32 modules of 150-250 genes) and is
    # used instead.  The substitution is recorded in notes.md.
    lk = linkage(squareform(D.astype(np.float64), checks=False), method="ward")
    lab = fcluster(lk, max_modules, criterion="maxclust")
    big = [c for c in np.unique(lab) if (lab == c).sum() >= min_size]
    return lab, big


class Wgcna(BaseEstimator, TransformerMixin):
    """Signed WGCNA modules and their eigengenes, with a projection for held-out samples."""

    def __init__(self, power=9, min_size=30, merge_cut=0.25, k_genes=4000, max_modules=40):
        self.power, self.min_size = power, min_size
        self.merge_cut, self.k_genes, self.max_modules = merge_cut, k_genes, max_modules

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        lab, big = _modules(X, self.power, self.min_size, self.merge_cut, self.max_modules)
        mods = []
        for c in big:
            idx = np.flatnonzero(lab == c)
            mu = X[:, idx].mean(0)
            sd = X[:, idx].std(0)
            sd[sd == 0] = 1
            W = (X[:, idx] - mu) / sd
            u, s, vt = np.linalg.svd(W, full_matrices=False)
            v = vt[0]
            # WGCNA orients an eigengene so that it agrees with the module's average profile
            e = W @ v
            if np.corrcoef(e, W.mean(1))[0, 1] < 0:
                v = -v
            mods.append((idx, mu, sd, v))
        # merge modules whose eigengenes are nearly the same (WGCNA mergeCutHeight)
        E = np.column_stack([((X[:, i] - m) / s) @ v for i, m, s, v in mods])
        order = np.argsort([-len(i) for i, _, _, _ in mods])
        keep, taken = [], np.zeros(len(mods), bool)
        for a in order:
            if taken[a]:
                continue
            keep.append(a)
            taken[a] = True
            for b in order:
                if not taken[b] and np.corrcoef(E[:, a], E[:, b])[0, 1] >= 1 - self.merge_cut:
                    taken[b] = True
        self.modules_ = [mods[a] for a in sorted(keep)]
        self.sizes_ = [int(len(m[0])) for m in self.modules_]
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        if not self.modules_:
            return np.zeros((len(X), 1))
        return np.column_stack([((X[:, i] - m) / s) @ v for i, m, s, v in self.modules_])


class ModuleSelect(BaseEstimator, TransformerMixin):
    """Keep the modules whose eigengene correlates most strongly with ordered stage.

    This is the step that reads the labels: `fit` ranks the eigengenes by |Pearson r| against
    the numeric developmental order of the fitting samples and keeps the top `k`.
    """

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, float)
        t = np.asarray(y, float)
        r = np.array([abs(np.corrcoef(X[:, j], t)[0, 1]) if X[:, j].std() > 0 else 0.0
                      for j in range(X.shape[1])])
        r = np.nan_to_num(r)
        self.r_ = r
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[np.argsort(-r, kind="stable")[: min(self.k, X.shape[1])]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class DePanel(BaseEstimator, TransformerMixin):
    """The paper's DE-derived feature space: the union of the top genes of each stage contrast.

    `fit` runs a one-way F test across the fitting samples' stages and keeps the `k` genes with
    the smallest p-value, which is the label-reading counterpart of the eigengene space.
    """

    def __init__(self, k=100):
        self.k = k

    def fit(self, X, y):
        from scipy import stats
        X = np.asarray(X, float)
        y = np.asarray(y)
        groups = [X[y == c] for c in np.unique(y)]
        p = np.nan_to_num(stats.f_oneway(*groups).pvalue, nan=1.0)
        self.p_ = p
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[np.argsort(p, kind="stable")[: min(self.k, X.shape[1])]] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
