"""N0061 (doi:10.1002/1878-0261.70046): the TCGAbiolinks processing chain as fittable steps.

The released code (github.com/ELELAB/ALL_markers) runs, in this order and once on all 378 samples:

    TCGAanalyze_Preprocessing(cor.cut = 0.6)              drop samples whose mean Spearman correlation is low
    TCGAanalyze_Normalization(geneInfoHT, "gcContent")    GC within-lane, upper-quartile between-lane,
                                                          then quantile normalisation across samples
    TCGAanalyze_Filtering("quantile", qnt.cut = 0.25)     keep genes whose mean exceeds the 25th percentile
    voom()                                                per-sample log2 counts per million
    ComBat(batch = year of diagnosis, mod = ~subtype)      TCGAbatch_Correction_updated

and only afterwards splits off the 96-sample test set. Every class here reproduces one of those functions
exactly as the installed TCGAbiolinks 2.38.0 / EDASeq 2.44.0 code computes it, and separates what each step
takes from other samples:

* `GCQuantNorm.fit` stores two things and nothing else: the mean of the per-sample upper quartiles
  (EDASeq's `betweenLaneNormalization(which="upper")` divides each lane's upper quartile by that mean) and the
  reference vector of order statistics of `.quantileNormalization` (the mean, across the fitting samples, of
  the j-th smallest value). The GC within-lane step uses only the sample's own counts and the fixed GC
  annotation, so it is left in place in every condition. A sample outside the fit is mapped onto the stored
  reference by its own ranks.
* `QuantileFilter.fit` stores the gene mask; the threshold is the 25th percentile of the gene means of the
  fitting samples.
* `Voom` is `limma::voom()$E`, i.e. log2((count + 0.5) / (library size + 1) * 1e6): the library size is the
  sample's own, so nothing crosses between samples.
* `ComBatYear` is parametric ComBat. With `supervised=True` the design matrix is `model.matrix(~subtype)`, the
  authors' own call, so the subtype of every sample in the fit enters the location/scale parameters, and the
  sample's own subtype enters its standardisation. There is no honest version of that for a sample whose
  subtype is unknown, so the corrected form of this step is `supervised=False` (design `~1`) fitted on the
  training samples: the corrected condition changes both the fitting set and the design, and the extra
  condition `E_combat_unsupervised` separates the two.

Every matrix here carries the sample's row number in column 0, which lets `ComBatYear` look up the year of
diagnosis of a row it is only transforming. Columns 1: are the genes.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["GCQuantNorm", "QuantileFilter", "Voom", "ComBatYear", "spearman_outliers", "gc_bins"]


def gc_bins(gc, num_bins=10):
    """R: cut(gc, breaks = quantile(gc, probs = seq(0, 1, length.out = num.bins + 1))); NA -> first level."""
    br = np.quantile(gc, np.linspace(0, 1, num_bins + 1))
    b = np.searchsorted(br, gc, side="left") - 1          # (br[i], br[i+1]] -> i
    b[gc <= br[0]] = 0                                     # the minimum is NA in R and is put in level 1
    return np.clip(b, 0, num_bins - 1)


def _upper(v):
    """R quantile(v, 0.75), type 7, on a vector that may contain -inf."""
    return np.quantile(v, 0.75)


def _gcq_upper(counts, bins, num_bins=10):
    """EDASeq .gcQuant(which='upper') for one lane: exp(log(x) - UQ(log(x_bin)) + UQ(log(x_lane)))."""
    with np.errstate(divide="ignore"):
        lg = np.log(counts)
    ref = _upper(lg)
    out = np.empty_like(lg)
    for b in range(num_bins):
        m = bins == b
        out[m] = lg[m] - _upper(lg[m]) + ref
    return np.exp(out)


class GCQuantNorm(BaseEstimator, TransformerMixin):
    """TCGAanalyze_Normalization(method='gcContent'), with the two cross-sample statistics fitted separately."""

    def __init__(self, gc=None, num_bins=10):
        self.gc, self.num_bins = gc, num_bins

    def _lane(self, x):
        """One sample: GC within-lane normalised counts (unrounded) and their upper quartile after rounding."""
        q = _gcq_upper(np.floor(x), self.bins_, self.num_bins)
        n1 = np.round(q)
        return q, n1

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.bins_ = gc_bins(np.asarray(self.gc, float), self.num_bins)
        uq, lanes = [], []
        for row in X[:, 1:]:
            q, n1 = self._lane(row)
            uq.append(_upper(n1)); lanes.append((q, n1))
        self.mean_uq_ = float(np.mean(uq))
        Z = np.stack([self._combine(q, n1, u) for (q, n1), u in zip(lanes, uq)])
        self.reference_ = np.sort(Z, axis=1).mean(0)       # .quantileNormalization: mean j-th order statistic
        return self

    def _combine(self, q, n1, u):
        s = u / self.mean_uq_
        retval = n1 / s
        return np.floor(np.exp(np.log(q + 0.1) + np.log(retval + 0.1) - np.log(n1 + 0.1)) - 0.1)

    def transform(self, X):
        X = np.asarray(X, float)
        out = np.empty_like(X)
        out[:, 0] = X[:, 0]
        for i, row in enumerate(X[:, 1:]):
            q, n1 = self._lane(row)
            z = self._combine(q, n1, _upper(n1))
            o = np.argsort(z, kind="stable")               # R `order`: stable, ties in position order
            r = np.empty_like(z); r[o] = self.reference_
            out[i, 1:] = np.floor(r)
        return out


class QuantileFilter(BaseEstimator, TransformerMixin):
    """TCGAanalyze_Filtering(method='quantile', qnt.cut): keep genes whose mean exceeds that quantile."""

    def __init__(self, qnt_cut=0.25):
        self.qnt_cut = qnt_cut

    def fit(self, X, y=None):
        m = np.asarray(X, float)[:, 1:].mean(0)
        self.threshold_ = float(np.quantile(m, self.qnt_cut))
        self.mask_ = m > self.threshold_
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([X[:, :1], X[:, 1:][:, self.mask_]])


class Voom(BaseEstimator, TransformerMixin):
    """limma::voom()$E - log2 counts per million from the sample's own library size. Learns nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        lib = X[:, 1:].sum(1, keepdims=True)
        return np.hstack([X[:, :1], np.log2((X[:, 1:] + 0.5) / (lib + 1) * 1e6)])


class ComBatYear(BaseEstimator, TransformerMixin):
    """Parametric ComBat (sva::ComBat, par.prior=TRUE) with year of diagnosis as the batch.

    batch: an array over every sample, looked up by the row number in column 0.
    labels: an array over every sample; used only when supervised=True.
    """

    def __init__(self, batch=None, labels=None, supervised=True, tol=1e-4):
        self.batch, self.labels, self.supervised, self.tol = batch, labels, supervised, tol

    def _design(self, idx):
        if not self.supervised:
            return np.ones((len(idx), 1))
        lab = np.asarray(self.labels)[idx]
        cls = np.unique(np.asarray(self.labels))
        return np.hstack([np.ones((len(idx), 1))] + [(lab == c).astype(float)[:, None] for c in cls[1:]])

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        idx = X[:, 0].astype(int)
        D = X[:, 1:]
        b = np.asarray(self.batch)[idx]
        self.batches_ = np.unique(b)
        B = (b[:, None] == self.batches_).astype(float)
        nb = B.sum(0)
        C = self._design(idx)
        M = np.hstack([B, C[:, 1:]])                        # batch dummies then the design without its intercept
        beta = np.linalg.lstsq(M, D, rcond=None)[0]
        k = len(nb)
        self.alpha_ = nb @ beta[:k] / len(b)
        self.beta_ = beta[k:]
        v = ((D - M @ beta) ** 2).mean(0)
        self.sd_ = np.sqrt(np.where(v > 0, v, 1))
        Z = (D - self.alpha_ - C[:, 1:] @ self.beta_) / self.sd_
        self.g_, self.d_ = [], []
        for i in range(k):
            z = Z[B[:, i] == 1]
            n = len(z)
            gh = z.mean(0)
            dh = z.var(0, ddof=1) if n > 1 else np.ones(D.shape[1])
            dh = np.where(dh > 0, dh, 1)
            gb, t2, m, s2 = gh.mean(), gh.var(ddof=1), dh.mean(), dh.var(ddof=1)
            a, c = (2 * s2 + m ** 2) / s2, (m * s2 + m ** 3) / s2
            g, d = gh, dh
            for _ in range(500):
                g1 = (t2 * n * gh + d * gb) / (t2 * n + d)
                d1 = (0.5 * ((z - g1) ** 2).sum(0) + c) / (n / 2 + a - 1)
                e = max(np.abs((g1 - g) / np.where(g == 0, 1, g)).max(), np.abs((d1 - d) / d).max())
                g, d = g1, d1
                if e < self.tol:
                    break
            self.g_.append(g); self.d_.append(d)
        self.g_, self.d_ = np.array(self.g_), np.array(self.d_)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        idx = X[:, 0].astype(int)
        D = X[:, 1:]
        b = np.asarray(self.batch)[idx]
        j = np.searchsorted(self.batches_, b)
        assert np.all(self.batches_[np.minimum(j, len(self.batches_) - 1)] == b), "batch absent from the fit"
        base = self.alpha_ + self._design(idx)[:, 1:] @ self.beta_
        out = ((D - base) / self.sd_ - self.g_[j]) / np.sqrt(self.d_[j]) * self.sd_ + base
        return np.hstack([X[:, :1], out])


def spearman_outliers(counts, cor_cut=0.6):
    """TCGAanalyze_Preprocessing: mean Spearman correlation of each sample with all samples, itself included."""
    from scipy.stats import rankdata
    R = rankdata(counts, axis=0)
    R = (R - R.mean(0)) / R.std(0)
    c = (R.T @ R) / len(R)
    m = c.mean(1)
    return m, m < cor_cut
