"""N0263 - the paper's machine-learning combination framework, as fittable objects.

The paper names ten algorithms - stepwise Cox, random survival forest (RSF), elastic network (Enet),
supervised principal components (SuperPC), partial least squares regression for Cox (plsRcox),
CoxBoost, survival support vector machine (survival-SVM), Lasso, Ridge and generalised boosted
regression modelling (GBM) - and evaluates "101 machine learning combination algorithms" built from
them, where stepwise Cox, RSF, Lasso and CoxBoost can also act as a first-stage variable screen.

Each algorithm here is a model with `fit(X, time, event)` and `risk(X)`; a `Combo` is an optional
first-stage screen followed by a second-stage model, which is what the framework describes.  Every
combination is therefore fittable inside a fold, which is what conditions B/C require.

Five of the paper's R packages (CoxBoost, plsRcox, superpc, gbm, survivalsvm) are not installed in
this environment and four are CRAN-archive only, so the algorithms come from scikit-survival or are
implemented here on the Cox primitives in coxfast.py.  Recorded as fidelity F3 in meta.yaml.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator

import pandas as pd

from coxfast import cox_newton, score_test

warnings.filterwarnings("ignore")

__all__ = ["Combo", "CoxFilter", "COMBOS", "ALGORITHMS", "SCREENERS", "surv_y", "N_COMBOS"]


def surv_y(time, event):
    return np.array([(bool(e), float(t)) for t, e in zip(time, event)],
                    dtype=[("event", bool), ("time", float)])


def _cv_folds(n, event, k, seed):
    """k folds that each contain at least one event, so a C-index is defined on every one."""
    from sklearn.model_selection import StratifiedKFold
    ev = np.asarray(event, int)
    k = int(min(k, max(2, ev.sum())))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.arange(n), ev))


class _Base(BaseEstimator):
    def support(self):
        return np.arange(self.p_)


# ------------------------------------------------------------------ algorithms

class Coxnet(_Base):
    """glmnet-style penalised Cox: Ridge (a=0), Enet (0<a<1), Lasso (a=1).

    The lambda is chosen by 10-fold cross-validation on the fitting rows, as the paper states.
    """

    def __init__(self, alpha=1.0, random_state=0):
        self.alpha, self.random_state = alpha, random_state

    def fit(self, X, time, event):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from coxfast import cindex
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        y = surv_y(time, event)
        a = float(min(max(self.alpha, 1e-3), 1.0))
        path = CoxnetSurvivalAnalysis(l1_ratio=a, n_alphas=30, alpha_min_ratio=0.02,
                                      max_iter=10000).fit(X, y)
        lams = list(path.alphas_[:: max(1, len(path.alphas_) // 8)])
        best, bl = -np.inf, lams[len(lams) // 2]
        for lam in lams:
            sc = []
            for tr, te in _cv_folds(len(X), event, 10, self.random_state):
                try:
                    m = CoxnetSurvivalAnalysis(l1_ratio=a, alphas=[lam], max_iter=10000).fit(X[tr], y[tr])
                    sc.append(cindex(time[te], event[te], np.ravel(m.predict(X[te]))))
                except Exception:
                    pass
            if sc and np.mean(sc) > best:
                best, bl = float(np.mean(sc)), lam
        self.lam_ = bl
        self.m_ = CoxnetSurvivalAnalysis(l1_ratio=a, alphas=[bl], max_iter=10000).fit(X, y)
        self.coef_ = np.ravel(self.m_.coef_)
        return self

    def risk(self, X):
        return np.ravel(np.asarray(X, float) @ self.coef_)

    def support(self):
        s = np.flatnonzero(np.abs(self.coef_) > 1e-10)
        return s if len(s) >= 2 else np.argsort(-np.abs(self.coef_))[:2]


class StepCox(_Base):
    """Stepwise Cox by AIC, direction both / forward / backward (the `survival` package's step())."""

    def __init__(self, direction="both", max_steps=40, random_state=0):
        self.direction, self.max_steps, self.random_state = direction, max_steps, random_state

    def fit(self, X, time, event):
        X = np.asarray(X, float)
        n, p = X.shape
        self.p_ = p
        cache = {}

        def aic(cols):
            key = tuple(cols)
            if key not in cache:
                if not cols:
                    cache[key] = (np.inf, None)
                else:
                    b, ll, _ = cox_newton(X[:, list(cols)], time, event)
                    cache[key] = (2 * len(cols) - 2 * ll, b)
            return cache[key]

        cur = list(range(p)) if self.direction == "backward" else []
        best = aic(tuple(sorted(cur)))[0] if cur else np.inf
        for _ in range(self.max_steps):
            cands = []
            if self.direction in ("forward", "both"):
                cands += [tuple(sorted(cur + [j])) for j in range(p) if j not in cur]
            if self.direction in ("backward", "both"):
                cands += [tuple(sorted(c for c in cur if c != j)) for j in cur]
            scored = [(aic(c)[0], c) for c in cands if c]
            scored = [s for s in scored if np.isfinite(s[0])]
            if not scored:
                break
            v, c = min(scored, key=lambda t: t[0])
            if v >= best - 1e-8:
                break
            best, cur = v, list(c)
        if not cur:
            z, _ = score_test(X, time, event)
            cur = list(np.argsort(-np.abs(z))[: min(p, 5)])
        self.sel_ = sorted(cur)
        self.beta_ = aic(tuple(self.sel_))[1]
        self.coef_ = np.zeros(p)
        if self.beta_ is not None:
            self.coef_[self.sel_] = self.beta_
        return self

    def risk(self, X):
        return np.asarray(X, float) @ self.coef_

    def support(self):
        return np.asarray(self.sel_)


class RSF(_Base):
    def __init__(self, n_estimators=300, random_state=0):
        self.n_estimators, self.random_state = n_estimators, random_state

    def fit(self, X, time, event):
        from sksurv.ensemble import RandomSurvivalForest
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        self.m_ = RandomSurvivalForest(
            n_estimators=self.n_estimators, max_features=max(1, int(np.sqrt(self.p_))),
            min_samples_leaf=15, random_state=self.random_state, n_jobs=1).fit(X, surv_y(time, event))
        self._train = (X, np.asarray(time, float), np.asarray(event, int))
        self.imp_ = None            # permutation importance is only needed when RSF is a screen
        return self

    def _imp(self):
        """Permutation effect on the training C-index; computed on demand, then kept."""
        from coxfast import cindex
        if self.imp_ is not None:
            return self.imp_
        X, time, event = self._train
        rng = np.random.default_rng(self.random_state)
        base = cindex(time, event, self.m_.predict(X))
        out = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            Z = X.copy()
            Z[:, j] = Z[rng.permutation(len(Z)), j]
            out[j] = base - cindex(time, event, self.m_.predict(Z))
        self.imp_ = out
        return out

    def risk(self, X):
        return self.m_.predict(np.asarray(X, float))

    def support(self):
        k = max(2, int(np.ceil(0.5 * self.p_)))
        return np.sort(np.argsort(-self._imp())[:k])


class CoxBoost(_Base):
    """Componentwise likelihood-based boosting for Cox, the method CoxBoost fits."""

    def __init__(self, n_estimators=200, learning_rate=0.1, random_state=0):
        self.n_estimators, self.learning_rate, self.random_state = n_estimators, learning_rate, random_state

    def fit(self, X, time, event):
        from sksurv.ensemble import ComponentwiseGradientBoostingSurvivalAnalysis
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        self.m_ = ComponentwiseGradientBoostingSurvivalAnalysis(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            random_state=self.random_state).fit(X, surv_y(time, event))
        c = np.ravel(self.m_.coef_)
        self.coef_ = c[1:] if len(c) == self.p_ + 1 else c
        return self

    def risk(self, X):
        return self.m_.predict(np.asarray(X, float))

    def support(self):
        s = np.flatnonzero(np.abs(self.coef_) > 1e-10)
        return s if len(s) >= 2 else np.argsort(-np.abs(self.coef_))[:2]


class GBMSurv(_Base):
    def __init__(self, n_estimators=150, learning_rate=0.05, max_depth=3, random_state=0):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.random_state = max_depth, random_state

    def fit(self, X, time, event):
        from sksurv.ensemble import GradientBoostingSurvivalAnalysis
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        self.m_ = GradientBoostingSurvivalAnalysis(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, subsample=0.8,
            random_state=self.random_state).fit(X, surv_y(time, event))
        return self

    def risk(self, X):
        return self.m_.predict(np.asarray(X, float))


class SurvSVM(_Base):
    def __init__(self, alpha=1.0, random_state=0):
        self.alpha, self.random_state = alpha, random_state

    def fit(self, X, time, event):
        from sksurv.svm import FastSurvivalSVM
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        self.m_ = FastSurvivalSVM(alpha=self.alpha, max_iter=100, tol=1e-5,
                                  random_state=self.random_state).fit(X, surv_y(time, event))
        return self

    def risk(self, X):
        # With the default rank_ratio=1.0 FastSurvivalSVM optimises the ranking objective and its
        # predict() is already a risk: higher means shorter survival.  (Only the regression
        # objective, rank_ratio < 1, returns something ordered like survival time.)  Verified on
        # synthetic data with known coefficients: corr(predict, true risk) = +0.99, and the C-index
        # is 0.79 taking predict as the risk against 0.21 taking its negative.
        return self.m_.predict(np.asarray(X, float))


class SuperPC(_Base):
    """Supervised principal components (Bair & Tibshirani), the `superpc` package's method.

    Genes are ranked by their univariate Cox score statistic on the fitting rows, those above a
    threshold are kept, the leading principal components of that block are taken, and a Cox model is
    fitted on the components.  Threshold and component count are chosen by 10-fold cross-validation
    on the fitting rows, which is what superpc.cv does.  This is the second stage of the paper's own
    winning combination, so it is implemented in full.
    """

    def __init__(self, max_components=3, n_thresholds=6, random_state=0):
        self.max_components, self.n_thresholds, self.random_state = max_components, n_thresholds, random_state

    @staticmethod
    def _block(X, scores, thr, ncomp):
        keep = np.flatnonzero(scores >= thr)
        if len(keep) < max(2, ncomp):
            keep = np.sort(np.argsort(-scores)[: max(2, ncomp)])
        B = X[:, keep]
        mu = B.mean(0)
        _, _, Vt = np.linalg.svd(B - mu, full_matrices=False)
        return keep, mu, Vt[:ncomp].T

    def fit(self, X, time, event):
        from coxfast import cindex
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        z, _ = score_test(X, time, event)
        s = np.abs(z)
        self.scores_ = s
        qs = np.unique(np.quantile(s, np.linspace(0.0, 0.8, self.n_thresholds)))
        ncs = range(1, min(self.max_components, self.p_) + 1)
        folds = _cv_folds(len(X), event, 10, self.random_state)
        pre = []
        for tr, te in folds:
            ztr, _ = score_test(X[tr], time[tr], event[tr])
            pre.append((tr, te, np.abs(ztr)))
        best, bp = -np.inf, (qs[0], 1)
        for thr in qs:
            for nc in ncs:
                sc = []
                for tr, te, str_ in pre:
                    try:
                        keep, mu, V = self._block(X[tr], str_, thr, nc)
                        b, _, _ = cox_newton((X[tr][:, keep] - mu) @ V, time[tr], event[tr])
                        sc.append(cindex(time[te], event[te], ((X[te][:, keep] - mu) @ V) @ b))
                    except Exception:
                        pass
                if sc and np.mean(sc) > best:
                    best, bp = float(np.mean(sc)), (thr, nc)
        self.thr_, self.ncomp_ = bp
        self.keep_, self.mu_, self.V_ = self._block(X, s, self.thr_, self.ncomp_)
        self.gamma_, _, _ = cox_newton((X[:, self.keep_] - self.mu_) @ self.V_, time, event)
        # gene-level coefficients implied by the loadings, comparable with Supplementary Table 2
        self.coef_ = np.zeros(self.p_)
        self.coef_[self.keep_] = self.V_ @ self.gamma_
        return self

    def risk(self, X):
        X = np.asarray(X, float)
        return ((X[:, self.keep_] - self.mu_) @ self.V_) @ self.gamma_

    def support(self):
        return self.keep_


class PlsRCox(_Base):
    """Partial least squares regression for Cox: PLS components on the null martingale residuals."""

    def __init__(self, n_components=2, random_state=0):
        self.n_components, self.random_state = n_components, random_state

    def fit(self, X, time, event):
        from sklearn.cross_decomposition import PLSRegression
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        o = np.argsort(time)
        d = np.zeros(len(X))
        ev = np.asarray(event, int)[o]
        at_risk = np.arange(len(X), 0, -1)
        inc = np.where(at_risk > 0, ev / at_risk, 0.0)
        H = np.cumsum(inc)
        d[o] = ev - H                                  # martingale residuals of the null model
        nc = max(1, min(self.n_components, self.p_, len(X) - 1))
        self.pls_ = PLSRegression(n_components=nc, scale=False).fit(X, d)
        Z = self.pls_.transform(X)
        self.gamma_, _, _ = cox_newton(Z, time, event)
        return self

    def risk(self, X):
        return self.pls_.transform(np.asarray(X, float)) @ self.gamma_


# ------------------------------------------------------------------ the combination grid

def ALGORITHMS():
    """Second-stage models.  Enet alpha runs 0.1..0.9 at 0.1, with Lasso (1.0) and Ridge (0.0) apart."""
    a = {"RSF": lambda s: RSF(random_state=s),
         "Lasso": lambda s: Coxnet(1.0, s),
         "Ridge": lambda s: Coxnet(0.0, s),
         "CoxBoost": lambda s: CoxBoost(random_state=s),
         "plsRcox": lambda s: PlsRCox(random_state=s),
         "SuperPC": lambda s: SuperPC(random_state=s),
         "GBM": lambda s: GBMSurv(random_state=s),
         "survival-SVM": lambda s: SurvSVM(random_state=s)}
    for x in range(1, 10):
        a[f"Enet[a=0.{x}]"] = (lambda v: (lambda s: Coxnet(v / 10, s)))(x)
    for d in ("both", "backward", "forward"):
        a[f"StepCox[{d}]"] = (lambda dd: (lambda s: StepCox(dd, random_state=s)))(d)
    return a


def SCREENERS():
    """First-stage variable screens: the four algorithms the framework says can select variables."""
    return {"StepCox[both]": lambda s: StepCox("both", random_state=s),
            "StepCox[backward]": lambda s: StepCox("backward", random_state=s),
            "StepCox[forward]": lambda s: StepCox("forward", random_state=s),
            "Lasso": lambda s: Coxnet(1.0, s),
            "CoxBoost": lambda s: CoxBoost(random_state=s),
            "RSF": lambda s: RSF(random_state=s)}


def COMBOS():
    """Named combinations: every model alone, plus every screen followed by every other model."""
    algs, screens = ALGORITHMS(), SCREENERS()
    out = {name: (None, name) for name in algs}
    for sname in screens:
        for mname in algs:
            if mname != sname:
                out[f"{sname} + {mname}"] = (sname, mname)
    return out


N_COMBOS = len(COMBOS())


class ScreenCache:
    """Memoised first-stage screens.

    Nineteen combinations share one screen, and the screen depends only on the fitting rows, so it
    is fitted once per (screen, rows, seed) instead of once per combination.  This changes nothing
    about what any condition sees - the cache key includes the exact row set - it only stops the
    same screen being refitted twenty times.
    """

    def __init__(self):
        self.store = {}

    def support(self, screen, X, time, event, seed, key):
        k = (screen, key, seed)
        if k not in self.store:
            s = np.asarray(SCREENERS()[screen](seed).fit(X, time, event).support())
            self.store[k] = np.sort(s) if len(s) >= 2 else None
        return self.store[k]


class Combo(_Base):
    """A first-stage screen (optional) followed by a second-stage model."""

    def __init__(self, name="RSF", random_state=0, cache=None, rows_key=None):
        self.name, self.random_state = name, random_state
        self.cache, self.rows_key = cache, rows_key

    def fit(self, X, time, event):
        X = np.asarray(X, float)
        self.p_ = X.shape[1]
        screen, model = COMBOS()[self.name]
        self.cols_ = np.arange(self.p_)
        if screen is not None:
            if self.cache is not None and self.rows_key is not None:
                s = self.cache.support(screen, X, time, event, self.random_state, self.rows_key)
            else:
                t = np.asarray(SCREENERS()[screen](self.random_state).fit(X, time, event).support())
                s = np.sort(t) if len(t) >= 2 else None
            if s is not None:
                self.cols_ = s
        self.m_ = ALGORITHMS()[model](self.random_state).fit(X[:, self.cols_], time, event)
        return self

    def risk(self, X):
        return np.ravel(self.m_.risk(np.asarray(X, float)[:, self.cols_]))

    def support(self):
        inner = getattr(self.m_, "support", None)
        try:
            return self.cols_[np.asarray(inner())]
        except Exception:
            return self.cols_


# ------------------------------------------------------------------ the audited selection step

class CoxFilter:
    """Univariate Cox screen on the gene pool: keep the genes with p < 0.05 in every cohort present.

    The paper's step 2, "we firstly performed univariate cox regression analysis on the DEGs in all
    cohorts ... After filtering, 42 prognostic genes were exploited into the downstream analysis".
    Read as an intersection - a gene has to be prognostic in each cohort - which is what takes 259
    genes down to 42; a single pooled regression over all rows keeps almost everything in a cohort
    this large, so it cannot be what the authors did (results.json records both readings).

    The leak is then automatic rather than special-cased: the screen keeps the genes significant in
    every cohort *represented in the fitting rows*.  Given all rows that is the three-cohort
    intersection, which is the published order; given the training rows it is TCGA alone.
    """

    def __init__(self, alpha=0.05, min_k=5, mode="intersect", k=42):
        self.alpha, self.min_k, self.mode, self.k = alpha, min_k, mode, k

    def fit(self, X, time, event, groups=None):
        X = np.asarray(X, float)
        if groups is None or self.mode == "pooled":
            _, p = score_test(X, time, event)
            self.p_ = p
            m = p < self.alpha
        else:
            g = np.asarray(groups)
            self.p_by_cohort_ = {}
            ms = []
            for c in pd.unique(g):
                i = np.flatnonzero(g == c)
                _, pc = score_test(X[i], np.asarray(time)[i], np.asarray(event)[i])
                self.p_by_cohort_[str(c)] = pc
                ms.append(pc < self.alpha)
            m = np.logical_and.reduce(ms)
            # a gene's standing is its worst p-value over the cohorts in view
            self.p_ = np.max(np.vstack([self.p_by_cohort_[k] for k in self.p_by_cohort_]), axis=0)
        self.n_passing_ = int(m.sum())
        if m.sum() < self.min_k:
            m = np.zeros_like(m)
            m[np.argsort(self.p_)[: self.min_k]] = True
        if self.k is not None and m.sum() > self.k:
            # The paper carries 42 prognostic genes forward.  Both arms keep that many, ranked by
            # the same statistic, so the only thing that differs between them is which samples the
            # ranking saw - not how many features the model gets.  n_passing_ records how many the
            # p < 0.05 rule alone would have kept, which is the dimension effect, reported apart.
            order = [i for i in np.argsort(self.p_, kind="stable") if m[i]][: self.k]
            m = np.zeros_like(m)
            m[order] = True
        self.mask_ = m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]
