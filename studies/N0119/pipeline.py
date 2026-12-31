"""N0119 (doi:10.1016/j.xcrm.2021.100323): the organisers' preprocessing and team 1's sub-challenge 1 model.

Fitted steps, in the order the paper gives them:

  RMA            quantile reference and probe affinities over the CEL files (L2). Not a Stage here: it is
                 an out-of-core computation, so two matrices are precomputed by rma.R / transpose.py -
                 one fitted on all 735 arrays, one on the 367 training arrays with the held-out arrays
                 extended against the training probe affinities.
  RemoveBatch    limma removeBatchEffect over the Detroit batches (L2)
  BatchZ         team 1's standardisation of each gene within each microarray experiment batch (L2)
  SvdRank        team 1's gene ranking by singular value decomposition, stated to be computed "across the
                 training samples", so it carries leak="" and is fitted inside the training set in every
                 condition - the step this paper handles correctly

The first column of the matrix seen by RemoveBatch and BatchZ is the batch code, as `rba4.steps.ComBat`
expects; SvdRank drops it before the ridge regression.
"""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

N_GENES_TEAM1 = 6000          # "~6000 genes were selected based on the described ranking"


class RemoveBatch(BaseEstimator, TransformerMixin):
    """limma removeBatchEffect with batch only: each gene's per-batch mean is replaced by the mean over
    the fitting rows. Batch means come from the fitting rows, so any row with a known batch can be
    adjusted. Column 0 carries the batch code and is passed through."""
    def fit(self, X, y=None):
        X = np.asarray(X, float); b, D = X[:, 0], X[:, 1:]
        self.batches_ = np.unique(b)
        self.grand_ = D.mean(0)
        self.mean_ = {float(k): D[b == k].mean(0) for k in self.batches_}
        return self

    def transform(self, X):
        X = np.asarray(X, float); b, D = X[:, 0], X[:, 1:].copy()
        for k in np.unique(b):
            m = self.mean_.get(float(k))
            assert m is not None, f"batch {k} absent from the fitting rows"
            D[b == k] += self.grand_ - m
        return np.column_stack([b, D])


class BatchZ(BaseEstimator, TransformerMixin):
    """Each gene standardised within each batch, with the location and scale of the fitting rows."""
    def fit(self, X, y=None):
        X = np.asarray(X, float); b, D = X[:, 0], X[:, 1:]
        self.p_ = {}
        for k in np.unique(b):
            d = D[b == k]
            s = d.std(0, ddof=0)
            self.p_[float(k)] = (d.mean(0), np.where(s < 1e-9, 1.0, s))
        return self

    def transform(self, X):
        X = np.asarray(X, float); b, D = X[:, 0], X[:, 1:].copy()
        for k in np.unique(b):
            mu, sd = self.p_[float(k)]
            D[b == k] = (D[b == k] - mu) / sd
        return np.column_stack([b, D])


class SvdRank(BaseEstimator, TransformerMixin):
    """Team 1's gene ranking. The top `k` genes are kept and the batch column is dropped.

    The paper says the genes were ranked by their "dot products with singular vectors that correspond to
    large singular values". The dot product of gene g with the k-th left singular vector is exactly
    d_k * V[g, k], so the score here is the squared length of the gene's projection onto the leading
    singular vectors, sum_k (d_k V[g,k])^2.

    Which vectors count as corresponding to "large" singular values is not stated. The default rule is
    the usual one: the components whose squared singular value is above the average, which needs nothing
    tuned. Restricting the sum matters - summed over all components the score degenerates to the gene's
    total variance, which after the per-batch standardisation is the same for every gene. Both the form
    of the score and the rule for `n_components` are assumptions of this audit; they are applied
    identically in every condition and are fitted inside the training set in every condition, so they
    move the level of the result and not the contrast between conditions.
    """
    def __init__(self, k=N_GENES_TEAM1, n_components=None):
        self.k, self.n_components = k, n_components

    def fit(self, X, y=None):
        D = np.asarray(X, float)[:, 1:]
        Z = D - D.mean(0)
        _, d, Vt = np.linalg.svd(Z, full_matrices=False)
        nc = self.n_components or max(1, int((d ** 2 > (d ** 2).mean()).sum()))
        self.n_components_ = nc = min(nc, len(d))
        d, Vt = d[:nc], Vt[:nc]
        score = ((d[:, None] * Vt) ** 2).sum(0)
        k = min(self.k, D.shape[1])
        m = np.zeros(D.shape[1], bool)
        m[np.argsort(-score, kind="stable")[:k]] = True
        self.score_, self.mask_ = score, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, 1:][:, self.mask_]
