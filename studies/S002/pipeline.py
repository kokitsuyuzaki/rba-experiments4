"""S002 pipeline pieces: the cohort builder and a ComBat whose batch set may shrink inside a fold.

`rba4.steps.ComBat` is parametric ComBat (Johnson 2007), the same estimator the released code calls through
`neurocombat_sklearn.CombatModel`; on the structural cohort of this paper the two agree to 5e-7 of a standard
deviation (studies/S002/fidelity.json). Its `transform` requires every row's batch to have been present when it
was fitted. When a stage is fitted inside an outer training set that can fail for a site that happens to miss
the split, so `ComBatSite` leaves such a row's batch adjustment at the null value (gamma=0, delta=1) instead of
raising, and counts it. `check_site_coverage` in run.py verifies independently how often that happens.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from rba4.steps import ComBat


class ComBatSite(ComBat):
    """ComBat with batch = scanning site, covariates = sex (discrete) and age (continuous).

    Row layout, as rba4.steps.ComBat expects it: [site, sex, age, features...], so n_cov = 2.
    """

    def __init__(self, n_cov=2, tol=1e-4):
        super().__init__(n_cov=n_cov, tol=tol)

    def transform(self, X):
        X = np.asarray(X, float)
        b, C, D = X[:, 0], X[:, 1:1 + self.n_cov], X[:, 1 + self.n_cov:]
        known = np.isin(b, self.batches_)
        i = np.searchsorted(self.batches_, np.where(known, b, self.batches_[0]))
        base = self.alpha_ + C @ self.beta_
        g, d = np.array(self.g_)[i], np.array(self.d_)[i]
        g[~known] = 0.0                      # a site absent from the fitting rows gets no batch adjustment
        d[~known] = 1.0
        self.n_unseen_ = int((~known).sum())
        return ((D - base) / self.sd_ - g) / np.sqrt(d) * self.sd_ + base


class Passthrough(BaseEstimator, TransformerMixin):
    """Drops the site/covariate columns without harmonising, for the no-ComBat reference condition."""

    def __init__(self, n_cov=2): self.n_cov = n_cov
    def fit(self, X, y=None): return self
    def transform(self, X): return np.asarray(X, float)[:, 1 + self.n_cov:]


def cohort(d, pos, neg=(0,), seed=0, balance=True):
    """One evaluation cohort: rows with SDx in `pos` labelled 1, rows with SDx in `neg` labelled 0.

    `balance` reproduces section 2.5 of the paper ("we randomly selected ROI dataset samples in the majority
    group to equal the number of minority ROI dataset samples ... randomly chosen ... at each of the 1000
    iterations"): the majority class is sub-sampled, with this seed, to the size of the minority class. The
    sub-sample is drawn once per seed and is shared by every condition, so A and B always score the same rows.
    """
    sel = d[d.SDx.isin(list(pos) + list(neg))].copy()
    sel["y"] = sel.SDx.isin(list(pos)).astype(int)
    if balance:
        n = sel.y.value_counts()
        big, small = int(n.idxmax()), int(n.idxmin())
        keep = sel[sel.y == small].index.to_numpy()
        take = sel[sel.y == big].sample(n=int(n[small]), random_state=seed).index.to_numpy()
        sel = sel.loc[np.sort(np.concatenate([keep, take]))]
    F = sel.iloc[:, 4:-1].to_numpy(float)
    X = np.column_stack([sel.Site.to_numpy(float), sel.Sex.to_numpy(float), sel.Age.to_numpy(float), F])
    return X, sel.y.to_numpy(int), sel.index.to_numpy(), sel.Site.to_numpy(int)
