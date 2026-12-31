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

    def fit(self, X, y=None):
        """As rba4.steps.ComBat, but a batch of one row gets no empirical-Bayes shrinkage.

        With a single row in a batch the within-batch variance estimate is the constant 1 for every feature, so
        its variance across features is zero and the prior parameters a = (2 s2 + m^2)/s2 and c = (m s2 + m^3)/s2
        divide by zero; the iteration then returns NaN. Parametric ComBat has nothing to shrink towards in that
        case, so the unshrunk estimates are used: gamma = the batch's standardised mean, delta = 1. Those are the
        values the iteration converges to as the prior variance goes to zero. How many such batches there were is
        kept in `n_singleton_batches_`.
        """
        X = np.asarray(X, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            super().fit(X)
        b, C, D = X[:, 0], X[:, 1:1 + self.n_cov], X[:, 1 + self.n_cov:]
        Z = (D - self.alpha_ - C @ self.beta_) / self.sd_
        self.n_singleton_batches_ = 0
        for i, s in enumerate(self.batches_):
            m = b == s
            if m.sum() <= 1 or not np.all(np.isfinite(self.g_[i])) or not np.all(np.isfinite(self.d_[i])):
                self.g_[i] = Z[m].mean(0)
                self.d_[i] = np.ones(D.shape[1])
                self.n_singleton_batches_ += 1
        return self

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


def cohort(d, pos, neg=(0,), seed=0, balance=True, min_group=0):
    """One evaluation cohort: rows with SDx in `pos` labelled 1, rows with SDx in `neg` labelled 0.

    `balance` reproduces section 2.5 of the paper ("we randomly selected ROI dataset samples in the majority
    group to equal the number of minority ROI dataset samples ... randomly chosen ... at each of the 1000
    iterations"): the majority class is sub-sampled, with this seed, to the size of the minority class. The
    sub-sample is drawn once per seed and is shared by every condition, so A and B always score the same rows.

    `min_group` is the released cohort filter of enigma_data.partition (lines 98-99: keep only label-by-site
    groups with more than nine members), which the paper does not mention. It is applied to the unbalanced
    selection, so the surviving set of participants does not depend on the seed. min_group=0 disables it and
    keeps the paper's own cohort; min_group=10 is the released rule and is what makes ComBat well posed when a
    site would otherwise contribute one or two participants.
    """
    sel = d[d.SDx.isin(list(pos) + list(neg))].copy()
    sel["y"] = sel.SDx.isin(list(pos)).astype(int)
    if min_group:
        g = sel.y.astype(str) + "_" + sel.Site.astype(str)
        sel = sel[g.isin(g.value_counts().loc[lambda x: x >= min_group].index)]
    if balance:
        n = sel.y.value_counts()
        big, small = int(n.idxmax()), int(n.idxmin())
        keep = sel[sel.y == small].index.to_numpy()
        take = sel[sel.y == big].sample(n=int(n[small]), random_state=seed).index.to_numpy()
        sel = sel.loc[np.sort(np.concatenate([keep, take]))]
    F = sel.iloc[:, 4:-1].to_numpy(float)
    X = np.column_stack([sel.Site.to_numpy(float), sel.Sex.to_numpy(float), sel.Age.to_numpy(float), F])
    return X, sel.y.to_numpy(int), sel.index.to_numpy(), sel.Site.to_numpy(int)
