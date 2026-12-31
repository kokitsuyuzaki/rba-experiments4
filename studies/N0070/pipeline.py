"""The fitted steps of N0070, each able to be fitted on one set of arrays and applied to another.

The paper's chain for the eutopic task is

    RMA over all arrays  ->  limma DEGs x disulfidptosis genes  ->  caret correlation filter  ->  80/20 split

so three stages are fitted before the split that the reported numbers come from.  Each is a separate
``rba4.Stage`` here so that C_<step>/K_<step> can say which of them the result belongs to:

    qnorm    L2  the cross-array half of RMA: quantile normalisation and median-polish summarisation
    degs     L1  limma moderated t at P < 0.05 and |log2FC| > 0.2 inside the disulfidptosis universe
    corfilt  L2  caret::findCorrelation at r > 0.7, unsupervised but all-sample

The row space handed to the stages is not expression but a two-column key, ``[platform, row]``; the
heavy probe-level arrays are memory-mapped once and indexed by ``row``.  ``Qnorm.transform`` turns that
key into a genes matrix.  This keeps the leaking and the corrected arms bit-identical apart from which
arrays each ``fit`` sees, which is the whole point of the comparison.
"""
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

D = Path("/data/rba4/processed/N0070")
TAGS = ["hgu133a2", "hgu133plus2"]
_CACHE = {}


def block(tag):
    """Memory-mapped sorted PM values, tie-group structure and per-probe group ids of one platform."""
    if tag not in _CACHE:
        srt = np.load(D / f"sorted_{tag}.npy", mmap_mode="r")
        ranks = np.load(D / f"ranks_{tag}.npy")
        ps = np.array(open(D / f"probe_probeset_{tag}.txt").read().split())
        starts, lens, gid = [], [], []
        for i in range(srt.shape[0]):
            v = np.asarray(srt[i])
            new = np.empty(len(v), bool); new[0] = True; np.not_equal(v[1:], v[:-1], out=new[1:])
            s = np.flatnonzero(new)
            g = np.cumsum(new) - 1
            starts.append(s.astype(np.int64))
            lens.append(np.diff(np.append(s, len(v))).astype(np.float64))
            gid.append(g[ranks[i]].astype(np.int64))
        _CACHE[tag] = dict(srt=srt, starts=starts, lens=lens, gid=np.array(gid), ps=ps)
    return _CACHE[tag]


def median_polish(M, eps=0.01, maxiter=10):
    """Tukey median polish of ``M`` (probes x arrays), in affy's orientation and iteration order:
    the probe medians are swept first.  Median polish is order dependent, and sweeping the arrays
    first leaves a systematic ~0.03 log2 offset against ``affy::rma``; this order leaves ~1e-4.

    Returns (overall, row effects = probe affinities, column effects = chip effects).
    """
    M = np.array(M, float, copy=True)
    r = np.zeros(M.shape[0]); c = np.zeros(M.shape[1]); t = 0.0
    oldsum = 0.0
    for _ in range(maxiter):
        d = np.median(M, axis=1); M -= d[:, None]; r += d
        delta = np.median(c); c -= delta; t += delta
        d = np.median(M, axis=0); M -= d[None, :]; c += d
        delta = np.median(r); r -= delta; t += delta
        newsum = np.abs(M).sum()
        if newsum == 0 or abs(newsum - oldsum) < eps * newsum:
            break
        oldsum = newsum
    return t, r, c


class Qnorm(BaseEstimator, TransformerMixin):
    """The cross-array half of RMA, fitted on the rows given to ``fit`` and applied to every row.

    ``fit``   computes, per platform, the quantile reference (the mean of the sorted background-corrected
              PM vectors of the fitting arrays, affy's reference) and then, per probeset, the probe
              affinities of a median polish over the fitting arrays.
    ``transform`` quantile-normalises every array against that reference -- ties resolved by averaging the
              reference over the tie run, as preprocessing's normalize.quantiles does -- takes log2, and
              gives each array the chip effect ``median_j(y_ij - overall - affinity_j)``.

    The same chip-effect rule is used for fitting and for held-out arrays, so the only thing that changes
    between conditions A and B is which arrays the reference and the affinities were estimated from.
    ``collapse="mean"``: probesets of one gene are averaged, which the paper does not specify.
    """

    def __init__(self, collapse="mean"):
        self.collapse = collapse

    def _gene_map(self):
        import pandas as pd
        t = pd.read_csv(D / "probeset_symbol.tsv", sep="\t")
        return t

    def fit(self, X, y=None):
        X = np.asarray(X, int)
        t = self._gene_map()
        self.probesets_ = list(t.probeset)
        self.genes_ = sorted(set(t.symbol))
        self.ps_gene_ = dict(zip(t.probeset, t.symbol))
        self.ref_, self.aff_ = {}, {}
        for code, tag in enumerate(TAGS):
            rows = X[X[:, 0] == code, 1]
            b = block(tag)
            if len(rows) == 0:
                self.ref_[tag] = None; self.aff_[tag] = None; continue
            self.ref_[tag] = np.asarray(b["srt"][rows]).mean(0, dtype=np.float64)
            Y = self._qn(tag, rows, self.ref_[tag])          # fitting arrays x selected probes, log2
            aff = {}
            for p in self.probesets_:
                m = b["ps"] == p
                t0, affinity, _ = median_polish(Y[:, m].T)     # probes x arrays
                aff[p] = (t0, affinity)
            self.aff_[tag] = aff
        return self

    def _qn(self, tag, rows, ref):
        b = block(tag)
        out = np.empty((len(rows), b["gid"].shape[1]))
        for k, i in enumerate(rows):
            gm = np.add.reduceat(ref, b["starts"][i]) / b["lens"][i]
            out[k] = gm[b["gid"][i]]
        return np.log2(np.maximum(out, 1e-9))

    def transform(self, X):
        X = np.asarray(X, int)
        G = np.full((len(X), len(self.genes_)), np.nan)
        gi = {g: k for k, g in enumerate(self.genes_)}
        for code, tag in enumerate(TAGS):
            sel = np.flatnonzero(X[:, 0] == code)
            if not len(sel):
                continue
            ref, aff = self.ref_[tag], self.aff_[tag]
            if ref is None:                      # platform absent from the fitting rows
                raise ValueError(f"platform {tag} absent from the arrays this step was fitted on")
            b = block(tag)
            Y = self._qn(tag, X[sel, 1], ref)
            vals = {}
            for p in self.probesets_:
                m = b["ps"] == p
                t0, c = aff[p]
                vals.setdefault(self.ps_gene_[p], []).append(np.median(Y[:, m] - t0 - c[None, :], axis=1) + t0)
            for g, v in vals.items():
                G[sel, gi[g]] = np.mean(v, axis=0) if self.collapse == "mean" else np.max(v, axis=0)
        return G


def find_correlation(C, cutoff=0.7):
    """A transcription of ``caret:::findCorrelation_exact``, which is what ``caret::findCorrelation``
    dispatches to for fewer than 100 columns -- 20 here.  Checked against the installed caret on random
    correlation matrices by tests/test_N0070.py.

    caret takes absolute values, orders the variables by decreasing mean absolute correlation, then walks
    the ordered pairs; for a pair over the cutoff it compares the mean of the working matrix's row i with
    the mean of the working matrix with row j removed (``mn2 <- mean(x2[-j, ], na.rm = TRUE)``, the whole
    remaining matrix, which is caret's own code and not a per-variable mean) and flags one of the two.

    Returns the boolean keep mask, in the original column order.
    """
    C = np.abs(np.asarray(C, float))
    n = C.shape[0]
    if n == 1:
        return np.ones(1, bool)
    tmp = C.copy(); np.fill_diagonal(tmp, np.nan)
    order = np.argsort(-np.nanmean(tmp, axis=0), kind="stable")
    x = C[np.ix_(order, order)]
    x2 = x.copy(); np.fill_diagonal(x2, np.nan)
    drop = np.zeros(n, bool)
    for i in range(n - 1):
        if not np.any(x2[~np.isnan(x2)] > cutoff):
            break
        if drop[i]:
            continue
        for j in range(i + 1, n):
            if drop[i] or drop[j]:
                continue
            if x[i, j] > cutoff:
                mn1 = np.nanmean(x2[i, :])
                mn2 = np.nanmean(np.delete(x2, j, axis=0))
                k = i if mn1 > mn2 else j
                drop[k] = True
                x2[k, :] = np.nan; x2[:, k] = np.nan
    keep = np.ones(n, bool)
    keep[order[drop]] = False
    return keep


class CorFilter(BaseEstimator, TransformerMixin):
    """The paper's correlation matrix step: "If a pair-wise correlation was > 0.7, the DEGs with greater
    absolute correlation were removed by using the caret package in R". Unsupervised, but all-sample."""

    def __init__(self, cutoff=0.7):
        self.cutoff = cutoff

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        C = np.corrcoef(X, rowvar=False)
        C = np.nan_to_num(C, nan=0.0)
        self.mask_ = find_correlation(C, self.cutoff) if X.shape[1] > 1 else np.ones(X.shape[1], bool)
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
