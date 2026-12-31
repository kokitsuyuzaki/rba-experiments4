"""N0034 (doi:10.1186/gb-2009-10-11-r127): GeneSpring GX 7.3 normalisation, filtering and class prediction.

Every row of the working matrix is the concatenation [signal | detection P-value] of the same 48,687 Hu6 V2
probes, so that the detection filter, which needs a per-array quantity the series matrix does not carry, can be
refitted on whichever rows a condition allows it to see. `Select1p5` is the last fitted step and returns the
signal columns alone.

Steps, in the paper's order:
  pergene  "per-gene normalization was applied by dividing each probe intensity by the median intensity value
            for all samples" (Methods: Normalization)
  detect   "transcripts that were present in at least two samples in the dataset were selected for statistical
            group comparison" (Methods: Supervised analysis), i.e. detection P < 0.01 in at least two samples
  select   "Significantly different transcripts (parametric Welch t-test, P < 0.01) changing by at least
            1.5-fold between the study groups were used as a starting point for the identification of
            classifiers using the K-nearest neighbors algorithm" (Methods: Class prediction)

GeneSpring's own ranking step, which cut that starting point down to the 37 classifiers of Table 5, is not
described in the paper and is not reproduced; `Select1p5(k=...)` optionally keeps only the k most significant
probes so that the paper's probe count can be matched as a sensitivity analysis.
"""
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin

FLOOR = 10.0          # "data transformation was corrected for low signal, with intensity values < 10 set to 10"


def split(Z):
    Z = np.asarray(Z, float); p = Z.shape[1] // 2
    return Z[:, :p], Z[:, p:]


def join(S, D): return np.hstack([S, D])


class PerGeneMedian(BaseEstimator, TransformerMixin):
    """Divide each probe by the median of that probe over the fitting rows (or over a fixed reference set)."""
    def __init__(self, reference=None): self.reference = reference
    def fit(self, X, y=None):
        S, _ = split(X)
        m = np.median(np.asarray(self.reference, float), 0) if self.reference is not None else np.median(S, 0)
        self.med_ = np.where(m > 0, m, 1.0); return self
    def transform(self, X):
        S, D = split(X); return join(S / self.med_, D)


class DetectFilter(BaseEstimator, TransformerMixin):
    """Keep probes with detection P < threshold in at least `min_samples` of the fitting rows."""
    def __init__(self, threshold=0.01, min_samples=2, reference=None):
        self.threshold, self.min_samples, self.reference = threshold, min_samples, reference
    def fit(self, X, y=None):
        _, D = split(X)
        R = np.asarray(self.reference, float) if self.reference is not None else D
        self.mask_ = (R < self.threshold).sum(0) >= self.min_samples; return self
    def get_support(self): return self.mask_
    def transform(self, X):
        S, D = split(X); return join(S[:, self.mask_], D[:, self.mask_])


class Select1p5(BaseEstimator, TransformerMixin):
    """Welch t-test P < alpha and at least `fold`-fold difference of the group means; returns the signal only."""
    def __init__(self, alpha=0.01, fold=1.5, k=None, fixed=None, min_k=2):
        self.alpha, self.fold, self.k, self.fixed, self.min_k = alpha, fold, k, fixed, min_k
    def fit(self, X, y=None):
        S, _ = split(X)
        if self.fixed is not None:
            self.p_ = np.ones(S.shape[1]); self.mask_ = np.asarray(self.fixed, bool); return self
        y = np.asarray(y); c = np.unique(y); assert len(c) == 2, c
        a, b = S[y == c[1]], S[y == c[0]]
        with np.errstate(all="ignore"):
            p = np.nan_to_num(stats.ttest_ind(a, b, equal_var=False).pvalue, nan=1.0)
            r = a.mean(0) / np.maximum(b.mean(0), 1e-12)
            fold = np.maximum(r, 1.0 / np.maximum(r, 1e-12))
        m = (p < self.alpha) & (fold >= self.fold)
        o = np.argsort(p, kind="stable")
        if self.k is not None:
            t = np.zeros(len(p), bool); t[[i for i in o if m[i]][: self.k]] = True; m = t
        if m.sum() < self.min_k: m = np.zeros(len(p), bool); m[o[: self.min_k]] = True
        self.p_, self.fold_, self.mask_ = p, fold, m; return self
    def get_support(self): return self.mask_
    def transform(self, X):
        S, _ = split(X); return S[:, self.mask_]
