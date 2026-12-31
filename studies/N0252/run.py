"""N0252: ComBat fitted across all nine LC/MS batches, while the split is *by batch*.

Conditions
  A0        the published analysis: the deposited (already ComBat-corrected) matrix, d0 COV+ patients
            of batches 1-6 as the training set and of batches 7-9 as the test set, correlation-based
            feature selection on the training set, ElasticNet(alpha=10, l1_ratio=0).  AUC on the test
            set is the published number.
  A         the published order on the pre-ComBat batches 1-8 table: ComBat fitted on every sample of
            the table, held-out batches included; outer folds hold out two whole batches.
  B         ComBat fitted on the outer training rows only.  A batch that is held out whole has no
            location/scale parameters, so it is left unharmonised (gamma = 0, delta = 1): the honest
            inductive map, and the only one available when a single new sample arrives alone.
  B_self    ComBat fitted on the outer training rows plus the 389 samples of the table that are never
            evaluated (longitudinal draws, COV- controls, re-injections).  Every batch, held out or
            not, therefore gets parameters estimated from its own samples, and no label and no
            evaluated held-out row enters the fit.  This is the other defensible correction.
  C_combat / K_combat  there is one leaking stage, so these coincide with B and A; both are written
            out under their own names so the per-step table is complete.
  D         the paper's own baseline: age and BMI only.

A, B, B_self, C_combat, K_combat and D share folds, seeds, features, model and search budget.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.linear_model import ElasticNet
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci
from rba4.steps import ComBat

D = Path("/data/rba4/processed/N0252")
META = ["batch", "severe", "d0_covpos", "subject", "age", "bmi"]
ALPHA, L1 = 10.0, 0.0          # STAR Methods: "model hyperparameters were set to alpha=10.0 and rho=0.0"
TOPFRAC = 0.33                 # "taking the top 33% most correlated metabolites"
SEEDS = range(20)
NJOBS = 4


class CorrSelect(BaseEstimator, TransformerMixin):
    """helper.featureSelection(mode='corr'): the top fraction of metabolites by |Pearson r| with y."""
    def __init__(self, frac=0.33):
        self.frac = frac

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        k = int(self.frac * X.shape[1])
        r = np.abs([stats.pearsonr(X[:, j], y)[0] if X[:, j].std() > 0 else 0.0 for j in range(X.shape[1])])
        r = np.nan_to_num(r)
        m = np.zeros(X.shape[1], bool); m[np.argsort(-r, kind="stable")[:k]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class ENet(BaseEstimator, ClassifierMixin):
    """helper.trainElasticNet: sklearn ElasticNet on 0/1 labels; the regression output is the score."""
    def __init__(self, alpha=10.0, l1_ratio=0.0):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m_ = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, fit_intercept=True,
                             max_iter=10000).fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def decision_function(self, X):
        return self.m_.predict(np.asarray(X, float))

    def predict(self, X):
        return (self.decision_function(X) > 0.5).astype(int)


class ComBatCtx(ComBat):
    """ComBat over [batch | features] with two additions.

    context  rows that are never evaluated and are always part of the fit (the authors corrected
             every sample of the run together, not only the modelled ones).
    A batch absent from the fitting rows keeps gamma = 0 and delta = 1, i.e. it passes through
    unchanged, instead of raising.  With a by-batch split that is the whole question.
    """
    def __init__(self, context=None, n_cov=0, tol=1e-4):
        super().__init__(n_cov=n_cov, tol=tol)
        self.context = context

    def fit(self, X, y=None):
        Z = np.asarray(X, float)
        if self.context is not None and len(self.context):
            Z = np.vstack([Z, np.asarray(self.context, float)])
        return super().fit(Z, None)

    def transform(self, X):
        X = np.asarray(X, float)
        b, C, Dm = X[:, 0], X[:, 1:1 + self.n_cov], X[:, 1 + self.n_cov:]
        i = np.searchsorted(self.batches_, b)
        seen = (i < len(self.batches_)) & (self.batches_[np.minimum(i, len(self.batches_) - 1)] == b)
        g = np.zeros_like(Dm); d = np.ones_like(Dm)
        g[seen] = np.array(self.g_)[i[seen]]; d[seen] = np.array(self.d_)[i[seen]]
        base = self.alpha_ + C @ self.beta_
        self.unseen_ = int((~seen).sum())
        return ((Dm - base) / self.sd_ - g) / np.sqrt(d) * self.sd_ + base


def published_split(dep):
    """Condition A0 on the deposited matrix: batches 1-6 train, 7-9 test, exactly as the paper."""
    e = dep[dep.d0_covpos == 1]
    X = e.drop(columns=[c for c in META if c in e.columns]).to_numpy(float)
    y = e.severe.to_numpy(int); b = e.batch.to_numpy(int)
    tr, te = b <= 6, b >= 7
    out = {}
    for name, frac in (("A0", TOPFRAC), ("A0_all_features", 1.0)):
        s = CorrSelect(frac).fit(X[tr], y[tr])
        m = ENet(ALPHA, L1).fit(s.transform(X[tr]), y[tr])
        out[name] = dict(n_train=int(tr.sum()), n_test=int(te.sum()), n_severe_test=int(y[te].sum()),
                         n_features=int(s.mask_.sum()),
                         auc_test=float(roc_auc_score(y[te], m.decision_function(s.transform(X[te])))),
                         auc_train=float(roc_auc_score(y[tr], m.decision_function(s.transform(X[tr])))))
    return out


def main():
    dep = pd.read_pickle(D / "deposit.pkl")
    pre = pd.read_pickle(D / "prebatch.pkl")
    a0 = published_split(dep)

    ev = pre[pre.d0_covpos == 1]
    ctx = pre[pre.d0_covpos == 0]
    feats = [c for c in pre.columns if c not in META]
    Xe = np.hstack([ev.batch.to_numpy(float)[:, None], ev[feats].to_numpy(float)])
    Xc = np.hstack([ctx.batch.to_numpy(float)[:, None], ctx[feats].to_numpy(float)])
    y = ev.severe.to_numpy(int); groups = ev.batch.to_numpy(int); ids = np.array(ev.index)

    def pipe(context):
        return Pipe([Stage("combat", ComBatCtx(context=context), leak="L2"),
                     Stage("select", CorrSelect(TOPFRAC), leak="")], ENet(ALPHA, L1))

    CONDS = {                       # (pipeline, stages fitted on every row of Xe)
        "A":        (pipe(Xc), ("combat",)),
        "K_combat": (pipe(Xc), ("combat",)),
        "B":        (pipe(None), ()),
        "C_combat": (pipe(None), ()),
        "B_self":   (pipe(Xc), ()),
    }
    runs = []
    for seed in SEEDS:
        folds = splits(y, "group", 4, seed, groups)
        for name, (p, leaky) in CONDS.items():
            r = oof(p, Xe, y, folds, leaky, seed=seed, nested=False, n_jobs=NJOBS)
            r.update(condition=name, seed=seed); runs.append(r)
        # D: the paper's own age/BMI baseline, same folds and samples
        base = ev[["age", "bmi"]].to_numpy(float)
        ok = np.isfinite(base).all(1)
        bf = [(t[np.isin(t, np.flatnonzero(ok))], v[np.isin(v, np.flatnonzero(ok))]) for t, v in folds]
        rd = oof(Pipe([], ENet(1.0, 0.0)), np.nan_to_num(base), y, bf, (), seed=seed, nested=False)
        rd.update(condition="D", seed=seed); runs.append(rd)

    record("N0252", [r for r in runs if r["condition"] != "D"], "binary",
           dataset="covid_19_analysis QTof-B1-8 pre-ComBat, d0 COV+ patients", model="ElasticNet", ids=ids)
    t = pd.read_csv(ROOT / "results/reproduction/N0252_metrics.tsv", sep="\t")
    dsum = pd.DataFrame([(r["condition"], r["seed"], k, v) for r in runs if r["condition"] == "D"
                         for k, v in evaluate(r["y"], r["score"], r["pred"]).items()],
                        columns=["condition", "seed", "metric", "value"])
    for c in ("study_id", "dataset", "model", "task"):
        dsum[c] = {"study_id": "N0252", "dataset": "age+BMI baseline", "model": "ElasticNet", "task": "binary"}[c]
    pd.concat([t, dsum[t.columns]]).to_csv(ROOT / "results/reproduction/N0252_metrics.tsv",
                                           sep="\t", index=False, float_format="%.6g")

    mean = lambda c, m: float(np.mean([evaluate(r["y"], r["score"], r["pred"])[m]
                                       for r in runs if r["condition"] == c]))
    out = dict(
        published_value=0.72,
        published_claim="On the test set, we saw strong predictive performance (AUC = 0.72)",
        A0=a0,
        evaluated=dict(n=len(y), n_severe=int(y.sum()), batches=sorted(set(groups.tolist())),
                       n_context_rows=int(len(ctx)), n_metabolites=len(feats)),
        auroc={c: mean(c, "auroc") for c in list(CONDS) + ["D"]},
        accuracy={c: mean(c, "accuracy") for c in list(CONDS) + ["D"]},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m, a="A", b="B"))) for m in ("auroc", "accuracy")},
        ci_A_vs_B_self={m: list(map(float, paired_ci(runs, m, a="A", b="B_self"))) for m in ("auroc", "accuracy")},
        ci_B_self_vs_B={m: list(map(float, paired_ci(runs, m, a="B_self", b="B"))) for m in ("auroc", "accuracy")},
        n_selected_median={c: float(np.median([len(s) for r in runs if r["condition"] == c
                                               for s in r["selected"] if s is not None])) for c in CONDS},
        prepare_report=json.loads((D / "prepare_report.json").read_text()),
    )
    (ROOT / "studies/N0252/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
