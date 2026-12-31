"""N0464 (doi:10.3390/genes17070830): the paper's processing chain as steps that can be fitted on one set of
samples and applied to another.

The paper's order of operations, all of it on the merged 168-sample training cohort and all of it before the
5-fold cross-validation whose mean AUC is the reported figure:

    ComBat(batch = series, mod = ~ AS/Control)     Methods 2.1: the grouping variable is a covariate
    limma moderated t, |log2FC| > 0.5, BH < 0.05   Methods 2.3: 1349 DEGs
    cv.glmnet lambda.1se on the DEGs               Methods 2.6: 16 candidate genes
    randomForest MeanDecreaseGini, top 8 of 16     Methods 2.6: seven hub genes after one is dropped
    glm on the hub genes                           Methods 2.7, evaluated by 5-fold CV

Every class here keeps the sample's row number in column 0 so that `ComBatMerge` can look up the series of a
row it is only transforming; columns 1: are the genes. `HubGenes.transform` consumes the index column, so the
estimator never sees it.

What each step takes from samples outside its fitting set
--------------------------------------------------------
* `ComBatMerge` is parametric ComBat (sva::ComBat, par.prior = TRUE). Two things are confounded in the paper's
  call and this class separates them with `supervised`:
    - the *scope* of the fit: the location/scale parameters come from whichever rows are given to `fit`;
    - the *content of the design*: with `supervised=True` the design matrix is model.matrix(~ AS/Control), so
      the outcome label of every fitting row enters the batch-effect estimate, and the sample's own label
      enters its own standardisation. There is no honest version of that for a sample whose label is unknown,
      so the corrected form of this step is `supervised=False` (design ~1).
  Conditions E_all_unsup and E_K_combat_unsup in run.py hold the scope at all 168 samples and drop only the
  label from the design, which is what tells the two apart.
* `LimmaDEG` stores a gene mask: the moderated-t p-values, their BH adjustment and the log fold change all
  come from the fitting rows and their labels.
* `HubGenes` stores the column numbers of the hub genes; the LASSO path, its lambda.1se cross-validation and
  the random-forest Gini ranking all come from the fitting rows and their labels.

Nothing here is a per-sample transform, so nothing is left outside the conditions: the series matrices are
deposited already log2-transformed and normalised by their submitters, which is the input the paper reads.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["ComBatMerge", "LimmaDEG", "HubGenes", "DropIndex", "limma_table"]

RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"
LASSO_RF = str(Path(__file__).resolve().parent / "lasso_rf.R")
TMP = Path("/data/rba4/tmp/N0464")


class ComBatMerge(BaseEstimator, TransformerMixin):
    """Parametric ComBat over the two series, with the AS/Control label optionally in the design matrix.

    batch:  the series of every sample, looked up by the row number in column 0.
    labels: the AS/Control label of every sample; used only when supervised=True.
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
        assert len(self.batches_) > 1, "ComBat needs more than one series among the fitting rows"
        B = (b[:, None] == self.batches_).astype(float)
        nb = B.sum(0)
        C = self._design(idx)
        M = np.hstack([B, C[:, 1:]])                       # batch dummies, then the design without its intercept
        beta = np.linalg.lstsq(M, D, rcond=None)[0]
        k = len(nb)
        self.alpha_ = nb @ beta[:k] / len(b)
        self.beta_ = beta[k:]
        v = ((D - M @ beta) ** 2).mean(0)
        self.sd_ = np.sqrt(np.where(v > 0, v, 1))
        Z = (D - self.alpha_ - C[:, 1:] @ self.beta_) / self.sd_
        g_, d_ = [], []
        for i in range(k):
            z = Z[B[:, i] == 1]
            n = len(z)
            gh = z.mean(0)
            dh = z.var(0, ddof=1) if n > 1 else np.ones(D.shape[1])
            dh = np.where(dh > 0, dh, 1)
            gb, t2, m, s2 = gh.mean(), gh.var(ddof=1), dh.mean(), dh.var(ddof=1)
            g, d = gh, dh
            if n > 1 and np.isfinite(s2) and s2 > 0:
                a, c = (2 * s2 + m ** 2) / s2, (m * s2 + m ** 3) / s2
                for _ in range(500):
                    g1 = (t2 * n * gh + d * gb) / (t2 * n + d)
                    d1 = (0.5 * ((z - g1) ** 2).sum(0) + c) / (n / 2 + a - 1)
                    e = max(np.abs((g1 - g) / np.where(g == 0, 1, g)).max(), np.abs((d1 - d) / d).max())
                    g, d = g1, d1
                    if e < self.tol:
                        break
            g_.append(g); d_.append(d)
        self.g_, self.d_ = np.array(g_), np.array(d_)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        idx = X[:, 0].astype(int)
        D = X[:, 1:]
        b = np.asarray(self.batch)[idx]
        j = np.searchsorted(self.batches_, b)
        assert np.all(self.batches_[np.minimum(j, len(self.batches_) - 1)] == b), "series absent from the fit"
        base = self.alpha_ + self._design(idx)[:, 1:] @ self.beta_
        out = ((D - base) / self.sd_ - self.g_[j]) / np.sqrt(self.d_[j]) * self.sd_ + base
        return np.hstack([X[:, :1], out])


def limma_table(X, y, classes=None):
    """Moderated-t p-value, BH q-value and log2 fold change (first class minus second) for every column."""
    from rba4.steps import bh, limma_p
    X = np.asarray(X, float)
    y = np.asarray(y)
    cls = np.unique(y) if classes is None else np.asarray(classes)
    p = limma_p(X, y)
    lfc = X[y == cls[0]].mean(0) - X[y == cls[1]].mean(0)
    return p, bh(p), lfc


class LimmaDEG(BaseEstimator, TransformerMixin):
    """Methods 2.3: |log2FC| > 0.5 and Benjamini-Hochberg FDR < 0.05, on the moderated t of limma.

    `classes` fixes which label is the numerator of the fold change, so that the sign of log2FC does not depend
    on the labels present in a particular fold. `min_k` guards a fold in which nothing passes.
    """

    def __init__(self, lfc=0.5, fdr=0.05, classes=None, min_k=20):
        self.lfc, self.fdr, self.classes, self.min_k = lfc, fdr, classes, min_k

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        p, q, lfc = limma_table(X[:, 1:], y, self.classes)
        m = (q < self.fdr) & (np.abs(lfc) > self.lfc)
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(len(p), bool)
            m[np.argsort(p, kind="stable")[: self.min_k]] = True
        self.p_, self.q_, self.lfc_, self.mask_ = p, q, lfc, m
        self.n_up_ = int(((q < self.fdr) & (lfc > self.lfc)).sum())
        self.n_down_ = int(((q < self.fdr) & (lfc < -self.lfc)).sum())
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([X[:, :1], X[:, 1:][:, self.mask_]])


class HubGenes(BaseEstimator, TransformerMixin):
    """cv.glmnet(lambda.1se) then randomForest MeanDecreaseGini, both in R; keeps the top `n_hub` genes.

    transform consumes the index column, so what leaves this stage is the hub-gene matrix the glm is fitted on.
    """

    def __init__(self, n_hub=7, random_state=0):
        self.n_hub, self.random_state = n_hub, random_state

    def fit(self, X, y=None):
        X = np.asarray(X, float)[:, 1:]
        y = np.asarray(y)
        cls = np.unique(y)
        TMP.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=TMP))
        try:
            X.flatten(order="F").tofile(d / "x.bin")
            (d / "x.dim").write_text(f"{X.shape[0]}\n{X.shape[1]}\n")
            (d / "y").write_text("\n".join(str(int(v == cls[-1])) for v in y) + "\n")
            r = subprocess.run([RSCRIPT, LASSO_RF, str(d), str(int(self.random_state)), str(int(self.n_hub))],
                               capture_output=True, text=True)
            assert (d / "hub").exists(), r.stderr[-3000:]
            cand = np.array([int(v) for v in (d / "candidates").read_text().split()]) - 1
            hub = np.array([int(v) for v in (d / "hub").read_text().split()]) - 1
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.n_candidates_ = int(len(cand))
        self.candidates_ = cand
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[hub] = True
        self.hub_ = np.sort(hub)
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, 1:][:, self.mask_]


class DropIndex(BaseEstimator, TransformerMixin):
    """Remove the sample-index column. Learns nothing; used by the baseline condition D."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, 1:]
