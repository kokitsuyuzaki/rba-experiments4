"""N0280 — the paper's order of operations as rba4 Stages, with every fitted step movable in or out of the folds.

Layout of the matrix that travels through the pipeline:

    column 0            batch code (0 = TCGA-PAAD, 1 = GSE57495)
    column 1            metabolic subtype label, -1 until `Subtype` fills it in
    columns 2 .. 2+G    gene expression, G genes
    columns 2+G ..      GSVA metabolic pathway scores, appended by `Gsva` and filtered by `Subtype`

The named, fitted paths, which are the ones `run_conditions` moves:

    batch    ComBat location/scale correction across the two cohorts                     (L2)
    gsva     the cross-sample part of GSVA: the per-gene kernel CDF over the samples     (L2)
    subtype  the survival filter on the pathways, and the clustering into three subtypes (L1 + L3)
    genes    the limma contrast between subtypes and the univariate Cox screen           (L1)
    zscore   Z-score standardisation of the selected genes                               (L2)
    tuning   the choice of survival algorithm, made on the cross-validation that is then reported (L6)

`subtype` groups the pathway filter with the clustering because the filter exists only to choose the
clustering's input; `genes` groups the two supervised feature steps because the paper's Cox screen runs
on the limma output and nothing else consumes the limma output.  Both groupings are recorded in meta.yaml.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering

from rba4.steps import ComBat, bh, limma_p

B_COL, S_COL, P = 0, 1, 2          # batch column, subtype column, width of the prefix
TIMES = (365.0, 1095.0, 1825.0)    # 1, 3 and 5 years in days, the paper's three ROC horizons


# --------------------------------------------------------------------------------------- survival helpers

def _surv(y):
    s = np.empty(len(y), dtype=[("event", bool), ("time", float)])
    s["event"] = np.asarray(y)[:, 1] > 0.5
    s["time"] = np.asarray(y)[:, 0]
    return s


def logrank_p(X, y, cuts=None):
    """Log-rank p per column.

    `cuts=None` splits each column at its median among the fitting rows.  With a grid of quantiles the
    statistic is maximised over the grid and the *nominal* one-degree-of-freedom p of that maximum is
    returned, which is what `survminer::surv_cutpoint` reports and what this paper appears to have used:
    the median split makes 4 of the 40 metabolic pathways significant and the continuous Cox screen 6,
    where the maximally selected statistic makes 22, against the 27 of 41 the paper reports.  The grid
    choice is recorded in meta.yaml as an assumption; the p is not corrected for the maximisation, exactly
    as in the paper, and that is part of what is being reproduced rather than endorsed.
    """
    if cuts is not None:
        best = np.zeros(X.shape[1])
        for q in cuts:
            best = np.maximum(best, _lr_chi2(X > np.quantile(X, q, axis=0), y))
        return stats.chi2.sf(best, 1)
    return stats.chi2.sf(_lr_chi2(X > np.median(X, 0), y), 1)


def _lr_chi2(Gmask, y):
    """Log-rank chi-square per column for a boolean group indicator, vectorised over columns."""
    t, e = np.asarray(y)[:, 0], np.asarray(y)[:, 1] > 0.5
    G = np.asarray(Gmask, float)
    order = np.argsort(t, kind="stable")
    t, e, G = t[order], e[order], G[order]
    m = G.shape[1]
    ut = np.unique(t[e])
    O = np.zeros(m)
    E = np.zeros(m)
    V = np.zeros(m)
    for u in ut:
        at = t >= u
        d = (t == u) & e
        n, n1 = at.sum(), G[at].sum(0)
        dd, d1 = d.sum(), G[d].sum(0)
        if n <= 1 or dd == 0:
            continue
        O += d1
        E += dd * n1 / n
        V += dd * (n1 / n) * (1 - n1 / n) * (n - dd) / (n - 1)
    z2 = np.zeros(m)
    ok = V > 0
    z2[ok] = (O[ok] - E[ok]) ** 2 / V[ok]
    return z2


def cox_univariate(X, y, n_iter=20, tol=1e-7):
    """Wald p and coefficient of a one-covariate Cox model per column (Breslow ties), vectorised.

    Newton-Raphson on the Breslow partial likelihood, run on every column at once.  This is the paper's
    "univariate Cox regression analysis"; the Wald p is the one coxph reports.
    """
    X = np.asarray(X, float)
    t, e = np.asarray(y)[:, 0], np.asarray(y)[:, 1] > 0.5
    n, m = X.shape
    o = np.argsort(-t, kind="stable")                  # descending time: cumsum gives the risk set
    X, t, e = X[o], t[o], e[o]
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - X.mean(0)) / sd                           # scaled for conditioning; coefficient rescaled back
    ev = np.flatnonzero(e)
    if len(ev) == 0:
        return np.ones(m), np.zeros(m)
    # risk set boundaries: with ties in time, everyone with t >= t_i
    # `start[i]` = first row (in descending order) whose time is <= t_i, i.e. the risk set is rows [0 : end_i]
    end = np.searchsorted(-t, -t, side="right")        # rows 0 .. end_i-1 have time >= t_i
    b = np.zeros(m)
    for _ in range(n_iter):
        th = np.exp(np.clip(Z * b, -50, 50))           # n x m
        S0 = np.cumsum(th, 0)
        S1 = np.cumsum(th * Z, 0)
        S2 = np.cumsum(th * Z * Z, 0)
        i = end[ev] - 1
        s0, s1, s2 = S0[i], S1[i], S2[i]
        mu = s1 / s0
        U = (Z[ev] - mu).sum(0)
        I = (s2 / s0 - mu ** 2).sum(0)
        I = np.where(I > 1e-12, I, 1e-12)
        step = U / I
        b = b + np.clip(step, -5, 5)
        if np.abs(step).max() < tol:
            break
    se = 1 / np.sqrt(I)
    p = 2 * stats.norm.sf(np.abs(b) / se)
    return p, b / sd                                   # coefficient on the original scale


def auc_td(y, risk, times=TIMES, y_train=None):
    """Time-dependent cumulative/dynamic AUC at `times`, the paper's 1-, 3- and 5-year ROC values."""
    from sksurv.metrics import cumulative_dynamic_auc
    st = _surv(y)
    tr = _surv(y_train) if y_train is not None else st
    use = [t for t in times if t < min(st["time"].max(), tr["time"].max())]
    out = {}
    if use:
        a, mean = cumulative_dynamic_auc(tr, st, np.asarray(risk, float), np.asarray(use, float))
        for t, v in zip(use, np.atleast_1d(a)):
            out[f"auc_{int(round(t / 365))}y"] = float(v)
        out["auc_mean"] = float(mean)
    for t in times:
        out.setdefault(f"auc_{int(round(t / 365))}y", np.nan)
    return out


def evaluate_surv(y, risk, y_train=None, only=None):
    """metrics.evaluate(task='survival') gives only the C-index; the paper's own metric is the 1-year AUC.

    `only="cindex"` skips the time-dependent AUCs, for the inner loops of the paired bootstrap.
    """
    from lifelines.utils import concordance_index
    y = np.asarray(y, float)
    r = {"cindex": concordance_index(y[:, 0], -np.asarray(risk, float), y[:, 1] > 0.5)}
    if only != "cindex":
        r.update(auc_td(y, risk, y_train=y_train))
    return r


# ------------------------------------------------------------------------------------------- the stages

class BatchCorrect(BaseEstimator, TransformerMixin):
    """Parametric ComBat across the two cohorts, fitted on its own rows and applied to every row.

    The paper says only "Batch effects between datasets were corrected using the 'limma' and 'sva' packages",
    naming two packages that do different things and giving no design matrix, so the mechanism is E3 and the
    choice of ComBat (sva's own parametric correction) is recorded as an assumption in meta.yaml.  No outcome
    term is put in the design, because the paper gives no evidence of one.
    """

    def __init__(self, n_genes=0):
        self.n_genes = n_genes

    def _block(self, X):
        return np.c_[X[:, B_COL], X[:, P:P + self.n_genes]]

    def fit(self, X, y=None):
        self.c_ = ComBat(n_cov=0).fit(self._block(np.asarray(X, float)))
        return self

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y).transform(X)

    def transform(self, X):
        X = np.asarray(X, float)
        Z = self.c_.transform(self._block(X))
        return np.c_[X[:, :P], Z, X[:, P + self.n_genes:]]


_GSVA_CACHE: dict = {}


class Gsva(BaseEstimator, TransformerMixin):
    """GSVA pathway scores appended as extra columns.

    GSVA is not a per-sample transform: the expression-level statistic of gene i in sample j is a Gaussian
    kernel estimate of that gene's distribution *across the samples*, so every sample's score depends on the
    others.  Here the kernel is estimated on the fitting rows only and then applied to every row, which is
    the honest out-of-sample extension of the step; putting `gsva` in the leaky set restores the paper's
    behaviour of estimating it on all 240 samples at once.  GSVA's own C routine `matrix_density_R` already
    takes the density samples and the evaluation samples as two separate arguments, so this split is the
    package's own and not an invention of this audit.

    Steps 2 and 3 (the per-sample rank of the kernel statistic and the Kuiper-style random walk over each
    gene set) use nothing from other samples and are applied identically in every condition.

    All three steps are checked against GSVA 2.4.9 by `tests/test_N0280.py`: the bandwidth is the package's
    sd/4, the ranks are its `ties.method = "last"`, and the walk reproduces `gsvaScores` to 5e-16.
    """

    def __init__(self, n_genes=0, sets=None, bw_div=4.0, chunk=400):
        self.n_genes, self.sets, self.bw_div, self.chunk = n_genes, sets, bw_div, chunk

    def fit(self, X, y=None):
        G = np.asarray(X, float)[:, P:P + self.n_genes]
        self.ref_ = G
        s = G.std(0, ddof=1)
        self.h_ = np.where(s > 0, s, 1.0) / self.bw_div
        self.names_ = list(self.sets or {})
        self.idx_ = [np.asarray(v, int) for v in (self.sets or {}).values()]
        self.key_ = hashlib.sha1(np.ascontiguousarray(G).view(np.uint8)).hexdigest()
        return self

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y).transform(X)

    def _ecdf(self, Q):
        """F_i(q) = mean over fitting rows k of Phi((q - ref_ki) / h_i), per gene i.

        GSVA's `matrix_density_R` returns the logit of this quantity; the logit is monotone per element,
        so the per-sample ranks taken next are identical and the CDF is kept here instead.
        """
        from scipy.special import ndtr
        hf = self.h_.astype(np.float32)
        Qh = (Q / self.h_).astype(np.float32)
        Rh = (self.ref_ / self.h_).astype(np.float32)
        out = np.zeros(Q.shape, np.float32)
        buf = np.empty_like(Qh)
        for k in range(len(Rh)):
            np.subtract(Qh, Rh[k], out=buf)
            out += ndtr(buf)
        out /= len(Rh)
        return out

    @staticmethod
    def _rank_last(F):
        """Per-sample ranks of the kernel statistic, R's rank(ties.method = "last")."""
        n, p = F.shape
        j = np.arange(p)
        r = np.empty((n, p), np.int32)
        for i in range(n):
            o = np.lexsort((-j, F[i]))                 # ascending value, ties by descending index
            r[i, o] = np.arange(1, p + 1)
        return r

    def _walk(self, r):
        """GSVA's dense random walk: genes ordered by decreasing rank, weighted by |p/2 - rank|."""
        n, p = r.shape
        w = np.abs(p / 2 - r).astype(np.float64)
        o = np.argsort(-r, 1, kind="stable")
        ws = np.take_along_axis(w, o, 1)
        S = np.empty((n, len(self.idx_)))
        for j, gi in enumerate(self.idx_):
            ind = np.zeros((n, p), bool)
            ind[:, gi] = True
            ind = np.take_along_axis(ind, o, 1)
            hit = np.cumsum(ws * ind, 1)
            tot = hit[:, -1:]
            hit = hit / np.where(tot > 0, tot, 1.0)
            miss = np.cumsum(~ind, 1) / max(p - len(gi), 1)
            dv = hit - miss
            S[:, j] = dv.max(1) + dv.min(1)            # GSVA's default maxDiff = TRUE
        return S

    def scores(self, Q):
        return self._walk(self._rank_last(self._ecdf(np.asarray(Q, float))))

    def transform(self, X):
        X = np.asarray(X, float)
        Q = X[:, P:P + self.n_genes]
        ck = (self.key_, hashlib.sha1(np.ascontiguousarray(Q).view(np.uint8)).hexdigest())
        S = _GSVA_CACHE.get(ck)
        if S is None:
            S = self.scores(Q)
            if len(_GSVA_CACHE) > 24:
                _GSVA_CACHE.clear()
            _GSVA_CACHE[ck] = S
        return np.c_[X[:, :P + self.n_genes], S]


class Subtype(BaseEstimator, TransformerMixin):
    """The survival filter on the pathways and the clustering into three metabolic subtypes.

    Both halves are fitted on the same rows: the pathways are kept when a median split of the pathway score
    separates survival at log-rank P < 0.05 among the fitting rows, and the clustering is Ward agglomerative
    with k fixed at the paper's three.  A row outside the fitting set is given the label of the nearest
    cluster centroid, which is the out-of-sample extension the plan asks for.  The subtype is *not* the
    prediction target: the target is overall survival, an outcome external to the pipeline.  The subtype
    only decides which genes the next stage contrasts.
    """

    CUTS = np.arange(0.20, 0.801, 0.02)

    def __init__(self, n_genes=0, k=3, alpha=0.05, min_paths=3, cuts="maxsel"):
        self.n_genes, self.k, self.alpha, self.min_paths, self.cuts = n_genes, k, alpha, min_paths, cuts

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        Pw = X[:, P + self.n_genes:]
        p = logrank_p(Pw, y, self.CUTS if self.cuts == "maxsel" else None)
        m = p < self.alpha
        if m.sum() < self.min_paths:
            m = np.zeros(len(p), bool)
            m[np.argsort(p)[: self.min_paths]] = True
        self.mask_ = m
        self.p_ = p
        Z = Pw[:, m]
        self.mu_, s = Z.mean(0), Z.std(0, ddof=1)
        self.sd_ = np.where(s > 0, s, 1.0)
        W = (Z - self.mu_) / self.sd_
        lab = AgglomerativeClustering(n_clusters=self.k, linkage="ward").fit_predict(W)
        self.cent_ = np.array([W[lab == c].mean(0) for c in range(self.k)])
        return self

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y).transform(X)

    def transform(self, X):
        X = np.asarray(X, float)
        W = (X[:, P + self.n_genes:][:, self.mask_] - self.mu_) / self.sd_
        d = ((W[:, None, :] - self.cent_[None, :, :]) ** 2).sum(2)
        out = X[:, :P + self.n_genes].copy()
        out[:, S_COL] = d.argmin(1)
        return out


class GeneScreen(BaseEstimator, TransformerMixin):
    """The paper's two supervised feature steps: limma between subtypes, then a univariate Cox screen.

    limma: moderated t on each pair of subtypes, BH-adjusted, kept at adjusted P < 0.05 and |logFC| > 1,
    unioned over the three contrasts, as the paper describes for its 627 DEGs.

    Cox: "Prognostic genes were identified by univariate Cox regression analysis from the TCGA-PAAD and
    GSE57495 cohorts.  ...  After their intersection, a total of 47 bad genes and 12 good genes were
    selected for subsequent modeling."  The screen is therefore run separately inside each cohort and the
    two significant sets intersected, with the sign of the coefficient required to agree.  Note what that
    does: the survival labels of GSE57495, the cohort the paper then calls external validation, take part
    in choosing the features.  Confining this stage to the fold moves both halves at once.
    """

    def __init__(self, n_genes=0, alpha_deg=0.05, lfc=1.0, alpha_cox=0.05, min_k=5, intersect=True):
        self.n_genes, self.alpha_deg, self.lfc = n_genes, alpha_deg, lfc
        self.alpha_cox, self.min_k, self.intersect = alpha_cox, min_k, intersect

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        G = X[:, P:P + self.n_genes]
        lab = X[:, S_COL].astype(int)
        bat = X[:, B_COL].astype(int)

        deg = np.zeros(G.shape[1], bool)
        for a in range(self.k_cl(lab)):
            for b in range(a + 1, self.k_cl(lab)):
                ia, ib = lab == a, lab == b
                if ia.sum() < 3 or ib.sum() < 3:
                    continue
                sub = np.r_[np.flatnonzero(ia), np.flatnonzero(ib)]
                pv = limma_p(G[sub], lab[sub])
                lf = G[ia].mean(0) - G[ib].mean(0)
                deg |= (bh(pv) < self.alpha_deg) & (np.abs(lf) > self.lfc)
        if deg.sum() < self.min_k:                     # keep the stage defined when the contrast finds nothing
            pv = limma_p(G[np.isin(lab, [0, 1])], lab[np.isin(lab, [0, 1])]) if (lab == 0).any() and (lab == 1).any() else np.ones(G.shape[1])
            deg = np.zeros(G.shape[1], bool)
            deg[np.argsort(pv)[: self.min_k]] = True
        self.deg_ = deg

        idx = np.flatnonzero(deg)
        sets = []
        for bcode in np.unique(bat):
            r = bat == bcode
            if r.sum() < 10 or (y[r][:, 1] > 0.5).sum() < 3:
                continue
            pv, co = cox_univariate(G[np.ix_(r, idx)], y[r])
            sets.append({int(i): np.sign(c) for i, c, q in zip(idx, co, pv) if q < self.alpha_cox})
        if self.intersect and len(sets) > 1:
            keys = set.intersection(*[set(s) for s in sets])
            keys = {i for i in keys if len({s[i] for s in sets}) == 1}
        elif sets:
            keys = set().union(*[set(s) for s in sets])
        else:
            keys = set()
        if len(keys) < self.min_k:                     # never hand the model an empty matrix
            pv, _ = cox_univariate(G[:, idx], y)
            keys = set(idx[np.argsort(pv)[: self.min_k]].tolist())
            self.fallback_ = True
        else:
            self.fallback_ = False
        self.mask_ = np.zeros(G.shape[1], bool)
        self.mask_[sorted(keys)] = True
        return self

    @staticmethod
    def k_cl(lab):
        return int(lab.max()) + 1 if len(lab) else 0

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y).transform(X)

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, P:P + self.n_genes][:, self.mask_]


class ZScore(BaseEstimator, TransformerMixin):
    """"Expression data were Z-score normalized" — column mean and SD of the fitting rows."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mu_ = X.mean(0)
        s = X.std(0, ddof=1)
        self.sd_ = np.where(s > 0, s, 1.0)
        return self

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y).transform(X)

    def transform(self, X):
        return (np.asarray(X, float) - self.mu_) / self.sd_


# --------------------------------------------------------------------------------------------- the model

class SurvModel(BaseEstimator):
    """One of the paper's ten survival algorithms, behind a common fit/predict that takes y as (time, event).

    `kind` is the thing the paper chose on the cross-validation it then reported ("Random forest (RSF)
    achieved the highest C-index (0.804)"), so it is the grid that condition `tuning` moves.
    """

    KINDS = ("rsf", "lasso", "ridge", "gbm")

    def __init__(self, kind="rsf", random_state=0, n_estimators=500, alpha=0.05):
        self.kind, self.random_state, self.n_estimators, self.alpha = kind, random_state, n_estimators, alpha

    def _make(self):
        if self.kind == "rsf":
            from sksurv.ensemble import RandomSurvivalForest
            return RandomSurvivalForest(n_estimators=self.n_estimators, min_samples_leaf=5,
                                        random_state=self.random_state, n_jobs=1)
        if self.kind == "gbm":
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis
            return GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.1, max_depth=3,
                                                    random_state=self.random_state)
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        return CoxnetSurvivalAnalysis(l1_ratio=1.0 if self.kind == "lasso" else 1e-4,
                                      alphas=[self.alpha], fit_baseline_model=False)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.m_ = self._make()
        try:
            self.m_.fit(X, _surv(y))
            self.ok_ = True
        except Exception:                               # a degenerate fold: fall back to a constant risk
            self.ok_ = False
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if not self.ok_:
            return np.zeros(len(X))
        r = np.asarray(self.m_.predict(X), float).ravel()
        return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------------------------- results bookkeeping

def summarise_surv(runs, y_all):
    import pandas as pd
    out = []
    for r in runs:
        for k, v in evaluate_surv(r["y"], r["score"], y_train=y_all).items():
            out.append((r["condition"], r["seed"], k, v))
    return pd.DataFrame(out, columns=["condition", "seed", "metric", "value"])


def record_surv(study_id, runs, y_all, dataset="", model="", ids=None):
    """metrics.record, but with the survival metrics this paper actually reports."""
    from rba4.metrics import ROOT, save_predictions
    t = summarise_surv(runs, y_all)
    t.insert(0, "study_id", study_id)
    t.insert(1, "dataset", dataset)
    t.insert(2, "model", model)
    t["task"] = "survival"
    f = ROOT / "results/reproduction" / f"{study_id}_metrics.tsv"
    f.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, sep="\t", index=False, float_format="%.6g")
    save_predictions(study_id, runs, ids)
    return t


def paired_ci_surv(runs, metric, y_all, a="A", b="B", n=1000, seed=0):
    """rba4.metrics.paired_ci, for the survival metrics of this study; same sample-level paired draws."""
    d = {(r["condition"], r["seed"]): r for r in runs}
    seeds = sorted({s for c, s in d if c == a})

    def aligned(r):
        o = np.argsort(r["index"], kind="stable")
        return r["index"][o], np.asarray(r["y"], float)[o], np.asarray(r["score"], float)[o]

    A = [aligned(d[a, s]) for s in seeds]
    Bb = [aligned(d[b, s]) for s in seeds]
    for x, z in zip(A, Bb):
        assert np.array_equal(x[0], z[0]), "A and B evaluate different samples"
    val = lambda R, i: evaluate_surv(R[1][i], R[2][i], y_train=y_all,
                                     only="cindex" if metric == "cindex" else None)[metric]
    point = float(np.mean([val(x, slice(None)) - val(z, slice(None)) for x, z in zip(A, Bb)]))
    g = np.random.default_rng(seed)
    bs = []
    for t in range(n):
        j = t % len(seeds)
        m = len(A[j][0])
        i = g.integers(0, m, m)
        try:
            v = val(A[j], i) - val(Bb[j], i)
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(v):
            bs.append(v)
    v = np.array(bs)
    return point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def load():
    """The matrix that goes into the first fitted step, plus the gene-set index and the labels."""
    from pathlib import Path
    D = Path("/data/rba4/processed/N0280")
    X = np.load(D / "X.npy").astype(float)
    genes = np.load(D / "genes.npy", allow_pickle=True)
    y = np.load(D / "y.npy")
    batch = np.load(D / "batch.npy")
    ids = np.load(D / "ids.npy", allow_pickle=True)
    raw = json.loads((D / "sets.json").read_text())
    pos = {g: i for i, g in enumerate(genes)}
    sets = {k: [pos[g] for g in v if g in pos] for k, v in raw.items()}
    M = np.c_[batch.astype(float), np.full(len(batch), -1.0), X]
    return M, y, genes, ids, sets, batch
