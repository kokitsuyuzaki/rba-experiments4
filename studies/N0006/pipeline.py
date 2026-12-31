"""N0006 (doi:10.3389/fimmu.2023.1251067): the two fitted steps of the diagnostic classifier.

Order, from "Diagnostic classifiers": "SMOTE ... was applied on each dataset in order to overcome the class
imbalance between POS and NEG samples. The gene-expression values were discretized separately for each dataset
in three intervals that reflect the low, medium and high expression state of each gene; an equal width binning
discretization process was followed. Each classifier was assessed according to the different cross-validation
procedures followed in the respective studies (i.e., 5-fold ...)". Both steps therefore act on the whole dataset
before the folds are drawn, which is condition A.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class EqualWidthBin(BaseEstimator, TransformerMixin):
    """Weka's unsupervised Discretize filter with three equal-width bins: cut points from the fitting rows only."""

    def __init__(self, n_bins=3):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        A = np.asarray(X, float)
        self.lo_, self.hi_ = A.min(0), A.max(0)
        return self

    def transform(self, X):
        A = np.asarray(X, float)
        w = (self.hi_ - self.lo_) / self.n_bins
        w = np.where(w > 0, w, 1.0)
        b = np.floor((A - self.lo_) / w)
        return np.clip(b, 0, self.n_bins - 1)
