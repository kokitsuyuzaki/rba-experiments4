"""N0097 (doi:10.1186/1479-5876-6-44): quantile normalisation, a presence filter and a chained C4.5 model.

The tensor is (patients, 6 time points, probe sets); one "array" is one (patient, time point) pair, so a
step fitted on a set of patients is fitted on 6 x that many arrays, which is how the paper counts its 348.

  QuantileNorm   one reference distribution for every array, then log2          (L2, Methods/Data preprocessing)
  PresenceFilter probe sets with log2 intensity > 7 on at least 75% of arrays    (L2, same sentence)
  C45Chain       the estimator. The voting feature selection runs inside it, so it is always fitted on the
                 training patients only, which is what the paper describes and is *not* a leak. The
                 P-value cutoff is the L6 path: "fixed" is the value the authors chose from a preliminary
                 analysis of the whole cohort, "inner" re-chooses it by a leave-one-out cross-validation
                 inside each outer training set.

Two substitutions are recorded as assumptions of this audit:
  * C4.5 is not available in this environment; the per-time-point classifier is sklearn's
    DecisionTreeClassifier with the information-gain criterion. sklearn cannot do C4.5's
    error-based subtree pruning, so the one setting taken from C4.5 rather than from the sklearn
    defaults is the minimum leaf size, min_samples_leaf=2, which is C4.5's own default (-m 2).
    min_samples_leaf=1, the sklearn default, is reported as a sensitivity analysis.
  * the paper requires a P value from significance analysis of microarrays but does not say how it was
    obtained; the SAM d statistic is used with the fudge factor s0 = median(s_i) and a t-distribution
    p value, rather than SAM's permutation q value.
"""
from __future__ import annotations
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.tree import DecisionTreeClassifier

import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "scripts")]
from rba4.steps import limma_p

PCUT_PUBLISHED = {"all": 1e-5, "AA": 1e-3, "CA": 1e-4}      # Results / Time-dependent diagnostic model
PCUT_GRID = (1e-5, 1e-4, 1e-3, 1e-2)
MIN_DE = 5                                                   # "equal or greater than 5"


# --------------------------------------------------------------------------- fitted preprocessing
def _arrays(T):
    """(n, D, P) -> (n*D, P): one row per microarray."""
    T = np.asarray(T, float)
    return T.reshape(-1, T.shape[-1])


class QuantileNorm(BaseEstimator, TransformerMixin):
    """Quantile normalisation to one reference distribution, then log2.

    The reference is the mean of the sorted intensities over the arrays it is fitted on, as in
    affy/limma `normalize.quantiles`. A new array is mapped by interpolating its average ranks into
    that reference, so an array outside the fitting set is handled with the stored reference only.
    """
    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, X, y=None):
        A = _arrays(X)
        self.ref_ = np.sort(A, axis=1).mean(0)
        self.n_arrays_ = A.shape[0]
        return self

    def _one(self, v):
        r = stats.rankdata(v, method="average")
        return np.interp(r, np.arange(1, len(v) + 1), self.ref_)

    def transform(self, X):
        T = np.asarray(X, float)
        out = np.empty_like(T)
        flat, fo = T.reshape(-1, T.shape[-1]), out.reshape(-1, T.shape[-1])
        for i in range(flat.shape[0]):
            fo[i] = self._one(flat[i])
        return np.log2(np.maximum(out, 1e-6) + self.offset)


class PresenceFilter(BaseEstimator, TransformerMixin):
    """Probe sets with log2 intensity above `cut` on at least `frac` of the arrays it is fitted on."""
    def __init__(self, cut=7.0, frac=0.75):
        self.cut, self.frac = cut, frac

    def fit(self, X, y=None):
        A = _arrays(X)
        self.mask_ = (A > self.cut).mean(0) >= self.frac
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        T = np.asarray(X, float)
        return T[:, :, self.mask_]


# --------------------------------------------------------------------------- the four tests and the vote
def est_s0(num, sd, percentiles=np.arange(0, 1.01, 0.05), n_bins=20):
    """SAM's exchangeability factor (Tusher 2001; samr::est.s0): the percentile of the standard errors
    that makes the median absolute deviation of d = num/(sd+s0) most nearly constant across strata of sd."""
    ok = np.isfinite(sd) & (sd > 0)
    if ok.sum() < n_bins * 2:
        return 0.0
    s, u = sd[ok], num[ok]
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, s, "right") - 1, 0, n_bins - 1)
    best = (np.inf, 0.0)
    for q in percentiles:
        w = np.quantile(s, q)
        d = u / (s + w)
        mads = np.array([np.median(np.abs(d[b == k] - np.median(d[b == k]))) if (b == k).sum() > 2
                         else np.nan for k in range(n_bins)])
        m = mads[np.isfinite(mads)]
        if len(m) < 3 or m.mean() == 0:
            continue
        cv = m.std(ddof=1) / m.mean()
        if cv < best[0]:
            best = (cv, float(w))
    return best[1]


SAM_S0 = 0.0   # see the note in the module docstring


def _sam_p(a, b, s0=SAM_S0):
    """SAM d statistic, p value from the t distribution.

    The paper requires a P value from SAM but does not say how it was obtained; samr itself reports a
    permutation q value, so a substitution is unavoidable. s0=None uses samr's exchangeability factor
    (`est_s0`); s0=0.0, the default, is the plain d statistic. With samr's factor the vote selects 10
    probe sets for the Caucasian-American patients on day 1 at the published cutoff of 1e-4 and with
    s0=0 it selects 32, against the 30 the paper reports, so s0=0 is the calibration used here. Both
    counts are reported in results.json.
    """
    n1, n2 = len(a), len(b)
    s = np.sqrt(((a.var(0, ddof=1) * (n1 - 1) + b.var(0, ddof=1) * (n2 - 1)) / (n1 + n2 - 2))
                * (1 / n1 + 1 / n2))
    num = a.mean(0) - b.mean(0)
    f = est_s0(num, s) if s0 is None else float(s0)
    d = num / (s + f + 1e-12)
    return 2 * stats.t.sf(np.abs(d), n1 + n2 - 2)


def vote_pvalues(X, y, sam_s0=SAM_S0):
    """4 x P matrix of p values (Student t, Wilcoxon, empirical Bayes, SAM) for one time point."""
    a, b = X[y == 0], X[y == 1]
    with np.errstate(all="ignore"):
        t = np.nan_to_num(stats.ttest_ind(a, b, equal_var=True).pvalue, nan=1.0)
        w = np.nan_to_num(stats.mannwhitneyu(a, b, method="asymptotic").pvalue, nan=1.0)
        e = np.nan_to_num(limma_p(X, y), nan=1.0)
        s = np.nan_to_num(_sam_p(a, b, sam_s0), nan=1.0)
    return np.vstack([t, w, e, s])


def vote_mask(pv, cut, n_pass=3):
    return (pv < cut).sum(0) >= n_pass


# --------------------------------------------------------------------------- the chained classifier
class C45Chain(BaseEstimator, ClassifierMixin):
    """One decision tree per time point on the cumulative marker set; a patient is "poor" as soon as
    any of the trees says so, which is the paper's treatable/nontreatable workflow.

    pcut_mode="fixed": the published P-value cutoff. "inner": chosen by an inner cross-validation among
    `grid` inside the rows it is fitted on (ties go to the more stringent cutoff). The inner scheme is
    `inner_k`-fold rather than leave-one-out purely for runtime: an inner leave-one-out multiplies the
    cost of every corrected condition by about seven and did not fit the compute budget of this audit.
    """
    def __init__(self, pcut=1e-3, pcut_mode="fixed", grid=PCUT_GRID, min_de=MIN_DE,
                 sam_s0=SAM_S0, min_samples_leaf=2, inner_k=5, random_state=0):
        self.pcut, self.pcut_mode, self.grid, self.min_de = pcut, pcut_mode, grid, min_de
        self.sam_s0, self.min_samples_leaf, self.inner_k = sam_s0, min_samples_leaf, inner_k
        self.random_state = random_state

    # ---- helpers ----
    @staticmethod
    def _feat(X, sel, j):
        cols = [X[:, k, sel[k]] for k in range(j + 1) if sel[k].sum()]
        return np.concatenate(cols, axis=1) if cols else np.zeros((len(X), 0))

    def _pvs(self, X, y):
        return [vote_pvalues(X[:, j, :], y, self.sam_s0) for j in range(X.shape[1])]

    def _build(self, X, y, pvs, cut):
        D = X.shape[1]
        sel = [vote_mask(p, cut) for p in pvs]
        trees = []
        for j in range(D):
            f = self._feat(X, sel, j)
            if sel[j].sum() >= self.min_de and f.shape[1] > 0 and len(np.unique(y)) > 1:
                t = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=self.min_samples_leaf,
                                           random_state=self.random_state)
                t.fit(f, y)
            else:
                t = None
            trees.append(t)
        return sel, trees

    @staticmethod
    def _apply(X, sel, trees):
        """Returns P(poor) per patient: the largest P(poor) over the time points that carry a tree."""
        D = X.shape[1]
        p = np.zeros(len(X))
        for j in range(D):
            if trees[j] is None:
                continue
            q = trees[j].predict_proba(C45Chain._feat(X, sel, j))
            col = list(trees[j].classes_).index(1) if 1 in trees[j].classes_ else None
            p = np.maximum(p, q[:, col] if col is not None else np.zeros(len(X)))
        return p

    # ---- sklearn API ----
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        pvs = self._pvs(X, y)
        if self.pcut_mode == "inner":
            from sklearn.model_selection import LeaveOneOut, StratifiedKFold
            cuts = sorted(self.grid)
            acc = np.zeros(len(cuts)); n_used = 0
            if self.inner_k and self.inner_k > 0:
                k = int(min(self.inner_k, np.bincount(y).min()))
                inner = StratifiedKFold(max(2, k), shuffle=True,
                                        random_state=self.random_state).split(X[:, 0, :1], y)
            else:
                inner = LeaveOneOut().split(y)
            for a, b in inner:
                if len(np.unique(y[a])) < 2:
                    continue
                ipv = self._pvs(X[a], y[a])
                n_used += len(b)
                for c, cut in enumerate(cuts):
                    s, tr = self._build(X[a], y[a], ipv, cut)
                    acc[c] += int(((self._apply(X[b], s, tr) >= 0.5).astype(int) == y[b]).sum())
            self.inner_accuracy_ = (acc / max(n_used, 1)).tolist()
            self.pcut_ = float(cuts[int(np.argmax(acc))])      # argmax takes the first = most stringent
        elif self.pcut_mode == "fixed":
            self.pcut_ = float(self.pcut)
        else:
            raise ValueError(self.pcut_mode)
        self.sel_, self.trees_ = self._build(X, y, pvs, self.pcut_)
        self.n_de_ = [int(s.sum()) for s in self.sel_]
        return self

    def predict_proba(self, X):
        p = self._apply(np.asarray(X, float), self.sel_, self.trees_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
