"""N0223 — the paper's metric, its candidate-pool chain, and the stages the conditions move.

The paper's metric is the time-dependent ROC of Heagerty, Lumley and Pepe (2000) as computed by the R
package it names:

  "the time-dependent receiver operational feature curves (ROC) were carried out with the 'survival ROC'
   R package to verify the sensitivity and specificity of the signature in all cohorts"
  (Materials and methods > Construction and validation of the immune-related eRNAs prognostic signature)

`td_auc` below is survivalROC's method = "KM": the Kaplan-Meier estimator of the joint distribution of the
marker and the event time, which needs no smoothing parameter and is what the cited paper's default
`survivalROC.C`/`survivalROC(..., method="KM")` computes. Uno's inverse-probability-weighted estimator from
scikit-survival is reported alongside as a cross-check, never as the primary.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["km_surv", "td_auc", "uno_auc", "cox_score_p", "PoolDE", "Pool", "CoxScreen", "LassoCox",
           "RiskScore"]


def cox_score_p(X, time, event):
    """Two-sided p of the Cox score (log-rank) test for each column of X, all columns at once.

    For a single covariate the score statistic at beta = 0 is
        U = sum over event times of ( x_of_the_failure - mean of x over the risk set )
        I = sum over event times of ( variance of x over the risk set )
    with Breslow handling of ties, and U / sqrt(I) is asymptotically standard normal. This is the statistic
    `coxph`'s `Score (logrank) test` reports, and for a screen at p < 0.05 it agrees with the Wald p of a
    fitted model to well inside the threshold while costing one pass over the risk sets instead of one
    Newton solve per gene. With 16 events in 504 patients the exact-fit alternative is unaffordable at
    60,660 genes x 20 repetitions x 6 conditions.
    """
    from scipy import stats
    X = np.asarray(X, float)
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    order = np.argsort(-time, kind="stable")        # descending: risk sets grow as we walk
    Xs, ts, es = X[order], time[order], event[order]
    n, p = Xs.shape
    csum = np.cumsum(Xs, 0)
    csum2 = np.cumsum(Xs ** 2, 0)
    U = np.zeros(p)
    I = np.zeros(p)
    i = 0
    while i < n:
        j = i
        while j < n and ts[j] == ts[i]:
            j += 1
        d = es[i:j].sum()
        if d:
            m = j                                    # risk set = rows 0 .. j-1 (time >= ts[i])
            s1 = csum[m - 1]
            s2 = csum2[m - 1]
            mean = s1 / m
            var = s2 / m - mean ** 2
            U += Xs[i:j][es[i:j] == 1].sum(0) - d * mean
            I += d * var
        i = j
    z = np.divide(U, np.sqrt(I), out=np.zeros(p), where=I > 0)
    return 2 * stats.norm.sf(np.abs(z))


# ---------------------------------------------------------------- Kaplan-Meier and the paper's AUC

def km_surv(time: np.ndarray, event: np.ndarray, at: float) -> float:
    """Kaplan-Meier estimate of P(T > at)."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    order = np.argsort(time, kind="stable")
    t, e = time[order], event[order]
    n = len(t)
    s, at_risk, i = 1.0, n, 0
    while i < n and t[i] <= at:
        j = i
        while j < n and t[j] == t[i]:
            j += 1
        d = e[i:j].sum()
        if d:
            s *= 1.0 - d / at_risk
        at_risk -= j - i
        i = j
        if at_risk <= 0:
            break
    return float(s)


def td_auc(time: np.ndarray, event: np.ndarray, marker: np.ndarray, at: float) -> float:
    """Cumulative/dynamic time-dependent AUC at `at`, survivalROC's method='KM'.

    With F(c) = P(M <= c), S(t) the overall KM survival and S_c(t) the KM survival of {M <= c},
        TP(c) = [ (1 - S(t)) - F(c) (1 - S_c(t)) ] / (1 - S(t))
        FP(c) = [ S(t)       - F(c)   S_c(t)     ] /      S(t)
    and the AUC is the trapezoid area under (FP, TP). Returns nan when the risk set gives no contrast.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    marker = np.asarray(marker, float)
    ok = np.isfinite(marker)
    time, event, marker = time[ok], event[ok], marker[ok]
    if len(marker) < 3 or np.ptp(marker) == 0:
        return float("nan")
    s_all = km_surv(time, event, at)
    if not (0.0 < s_all < 1.0):
        return float("nan")

    cuts = np.unique(marker)
    tp = [1.0]
    fp = [1.0]
    for c in cuts:
        sub = marker <= c
        f_c = sub.mean()
        s_c = km_surv(time[sub], event[sub], at) if sub.sum() else 1.0
        tp.append(((1.0 - s_all) - f_c * (1.0 - s_c)) / (1.0 - s_all))
        fp.append((s_all - f_c * s_c) / s_all)
    tp.append(0.0)
    fp.append(0.0)
    tp = np.clip(np.asarray(tp), 0.0, 1.0)
    fp = np.clip(np.asarray(fp), 0.0, 1.0)
    # The points are already in threshold order, which walks the curve monotonically from (1, 1) at a
    # threshold below the smallest marker to (0, 0) above the largest. Integrate along that path and do not
    # re-sort by fp: a perfectly separating marker puts several cutoffs at the same fp, and re-sorting would
    # join the wrong pair of them and cut the corner off the curve.
    return float(abs(np.trapezoid(tp, fp)))


def uno_auc(tr_time, tr_event, time, event, marker, at: float) -> float:
    """scikit-survival cumulative_dynamic_auc, as an independent cross-check of td_auc."""
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
    try:
        a, _ = cumulative_dynamic_auc(
            Surv.from_arrays(np.asarray(tr_event, bool), np.asarray(tr_time, float)),
            Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float)),
            np.asarray(marker, float), np.asarray([at], float))
        return float(a[0])
    except (ValueError, ZeroDivisionError):
        return float("nan")


# ---------------------------------------------------------------- the candidate-pool chain
#
# The matrix handed to rba4 is the 504-patient survival cohort, so that conditions A and B score exactly the
# same samples and `paired_ci` can check it. But two of the paper's steps are fitted on samples that are not
# in that cohort at all: the 59 normals (no survival time) and the tumours the cohort excludes (the 8
# metastatic samples and the second vial of a doubly-sampled patient). Those rows are never held out, so
# they carry no information about any test patient's outcome and they belong in the fitting set of both
# arms. Each stage therefore holds them as `aux_X` and fits on
#
#       the rows rba4 gives it  ( all 504 in condition A, the 252 training patients in condition B )
#   +   aux_X                   ( always )
#
# which is exactly the paper's order in A and a clean in-training fit in B.
#
#   PoolDE     tumour-versus-normal differential expression, |log2FC| > 1, BH FDR < 0.05. Supervised, but by
#              the tumour/normal label, not by the outcome.
#   PoolCorr   Pearson correlation of each universe gene against the surviving differentially expressed
#              immune genes, |R| > 0.4 and p < 0.001; a universe gene is kept if it has at least one
#              partner. Uses expression only.
#   CoxScreen  univariate Cox score test on the outcome, p < 0.05. The paper already confines this to the
#              training half, so it is not one of the leaking stages; it is given leak="" and rba4 fits it
#              on the training rows in every condition.
#   LassoCox   LASSO-Cox, lambda by inner k-fold CV on the training rows. Likewise not a leaking stage.


class _AuxStage(BaseEstimator, TransformerMixin):
    """Base for a stage whose fitting set is a chosen block of rows plus the never-held-out auxiliary rows.

    scope = "fit" fits on the rows rba4 hands the stage, which inside a fold are the training rows;
    scope = "all" fits on every row of the evaluation cohort, which is the paper's order of operations.
    Either way the auxiliary rows -- the normals and the tumours the survival cohort excludes -- are added,
    because they are never held out and the differential-expression step cannot run without the normals.
    """

    def _rows(self, X):
        base = np.asarray(self.all_X if self.scope == "all" else X, float)
        if self.aux_X is None or len(self.aux_X) == 0:
            return base, np.ones(len(base), bool)
        both = np.vstack([base, np.asarray(self.aux_X, float)])
        is_tumour = np.concatenate([np.ones(len(base), bool), np.asarray(self.aux_is_tumour, bool)])
        return both, is_tumour


class PoolDE(_AuxStage):
    """Differential expression, tumour versus normal, over the fitting rows plus the auxiliary rows."""

    def __init__(self, universe=None, immune=None, aux_X=None, aux_is_tumour=None, all_X=None,
                 scope="fit", lfc=1.0, fdr=0.05):
        self.universe, self.immune = universe, immune
        self.aux_X, self.aux_is_tumour, self.all_X, self.scope = aux_X, aux_is_tumour, all_X, scope
        self.lfc, self.fdr = lfc, fdr

    def fit(self, X, y=None):
        from rba4.steps import bh, welch_p
        M, tum = self._rows(X)
        lab = tum.astype(int)
        self.n_fit_rows_, self.n_normal_ = int(len(M)), int((~tum).sum())
        if self.n_normal_ == 0 or tum.sum() == 0:
            raise ValueError("the differential-expression step needs both tumour and normal rows")
        p = welch_p(M, lab)
        q = bh(p)
        lfc = M[lab == 1].mean(0) - M[lab == 0].mean(0)      # the deposited values are already log2
        deg = (np.abs(lfc) > self.lfc) & (q < self.fdr)
        self.n_deg_ = int(deg.sum())
        self.de_immune_ = deg & np.asarray(self.immune, bool)
        self.n_de_immune_ = int(self.de_immune_.sum())
        self.mask_ = np.ones(M.shape[1], bool)               # narrows nothing by itself
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)


class Pool(_AuxStage):
    """The paper's whole pre-split candidate pool: differential expression, then correlation.

    The two sub-steps have independent scopes, so one condition can move either of them into the fold on
    its own. They are one stage rather than two because the correlation's partner genes are exactly what
    the differential-expression step just produced, and a stage cloned by rba4 cannot read another stage's
    fit; `de_scope` therefore says where the differential expression is computed and `scope` where the
    correlation is, and both are refitted here from scratch on the rows that scope names.

      de_scope / scope = "all"  ->  every sample, the paper's order of operations
      de_scope / scope = "fit"  ->  only the rows rba4 hands the stage, i.e. the outer training rows
    """

    def __init__(self, universe=None, immune=None, aux_X=None, aux_is_tumour=None, all_X=None,
                 scope="fit", de_scope="fit", r=0.4, alpha=0.001, min_k=5, lfc=1.0, fdr=0.05):
        self.universe, self.immune = universe, immune
        self.aux_X, self.aux_is_tumour, self.all_X = aux_X, aux_is_tumour, all_X
        self.scope, self.de_scope = scope, de_scope
        self.r, self.alpha, self.min_k, self.lfc, self.fdr = r, alpha, min_k, lfc, fdr

    def fit(self, X, y=None):
        from scipy import stats
        de = PoolDE(universe=self.universe, immune=self.immune, aux_X=self.aux_X,
                    aux_is_tumour=self.aux_is_tumour, all_X=self.all_X, scope=self.de_scope,
                    lfc=self.lfc, fdr=self.fdr).fit(X)
        self.n_deg_, self.n_de_immune_ = de.n_deg_, de.n_de_immune_
        self.n_de_rows_ = de.n_fit_rows_
        M, tum = self._rows(X)
        M = M[tum]                                            # the paper correlates within tumour samples
        self.n_corr_rows_ = int(len(M))
        uni = np.flatnonzero(np.asarray(self.universe, bool))
        partners = np.flatnonzero(de.de_immune_)
        n = len(M)
        if len(partners) == 0 or n < 5:
            m = np.zeros(M.shape[1], bool)
            m[uni[: self.min_k]] = True
            self.mask_, self.pairs_ = m, 0
            return self
        A = M[:, uni].astype(np.float32)
        B = M[:, partners].astype(np.float32)
        za = (A - A.mean(0)) / np.where(A.std(0) > 0, A.std(0), 1)
        zb = (B - B.mean(0)) / np.where(B.std(0) > 0, B.std(0), 1)
        R = (za.T @ zb) / n
        t = np.abs(R) * np.sqrt((n - 2) / np.clip(1 - R ** 2, 1e-12, None))
        p = 2 * stats.t.sf(t, n - 2)
        hit = (np.abs(R) > self.r) & (p < self.alpha)
        self.pairs_ = int(hit.sum())
        keep = uni[hit.any(1)]
        m = np.zeros(M.shape[1], bool)
        m[keep] = True
        if m.sum() < self.min_k:                              # never hand the next stage an empty matrix
            best = uni[np.argsort(-np.abs(R).max(1))[: self.min_k]]
            m[best] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class CoxScreen(BaseEstimator, TransformerMixin):
    """Univariate Cox score test on the outcome; keep p < alpha. y is (time, event), two columns."""

    def __init__(self, alpha=0.05, min_k=2, max_k=None):
        self.alpha, self.min_k, self.max_k = alpha, min_k, max_k

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        p = cox_score_p(X, y[:, 0], y[:, 1])
        m = p < self.alpha
        if self.max_k is not None and m.sum() > self.max_k:
            m = np.zeros_like(m)
            m[np.argsort(p, kind="stable")[: self.max_k]] = True
        if m.sum() < self.min_k:
            m = np.zeros_like(m)
            m[np.argsort(p, kind="stable")[: self.min_k]] = True
        self.p_, self.mask_ = p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class LassoCox(BaseEstimator):
    """LASSO-Cox; lambda by inner k-fold CV on the fitting rows, glmnet's lambda.min rule on the C-index."""

    def __init__(self, k=10, n_alphas=60, random_state=0):
        self.k, self.n_alphas, self.random_state = k, n_alphas, random_state

    def fit(self, X, y):
        from sklearn.model_selection import KFold
        from lifelines.utils import concordance_index
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.util import Surv
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        sy = Surv.from_arrays(y[:, 1].astype(bool), y[:, 0])
        self.coef_ = np.zeros(X.shape[1])
        self.alpha_ = float("nan")
        self.n_nonzero_ = 0
        try:
            full = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=self.n_alphas, alpha_min_ratio=0.05,
                                          fit_baseline_model=False).fit(X, sy)
        except Exception:
            return self
        alphas = np.asarray(full.alphas_, float)
        acc = np.zeros(len(alphas))
        cnt = np.zeros(len(alphas))
        n_ev = int((y[:, 1] == 1).sum())
        folds = KFold(int(np.clip(n_ev, 2, self.k)), shuffle=True, random_state=self.random_state)
        for tr, te in folds.split(X):
            if (y[tr, 1] == 1).sum() < 2 or (y[te, 1] == 1).sum() < 1:
                continue
            try:
                m = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=alphas, fit_baseline_model=False).fit(X[tr], sy[tr])
            except Exception:
                continue
            for i, a in enumerate(alphas):
                try:
                    r = m.predict(X[te], alpha=a)
                except Exception:
                    continue
                if np.ptp(r) == 0:
                    continue
                acc[i] += concordance_index(y[te, 0], -r, y[te, 1])
                cnt[i] += 1
        score = np.where(cnt > 0, acc / np.maximum(cnt, 1), -np.inf)
        if not np.isfinite(score).any():
            return self
        best = int(np.argmax(score))
        self.alpha_ = float(alphas[best])
        self.coef_ = np.asarray(full.coef_[:, best]).ravel()
        self.n_nonzero_ = int((self.coef_ != 0).sum())
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_


class RiskScore(BaseEstimator):
    """A fixed linear risk score: the paper's own published coefficients."""

    def __init__(self, coef=None):
        self.coef = coef

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X, float) @ np.asarray(self.coef, float)
