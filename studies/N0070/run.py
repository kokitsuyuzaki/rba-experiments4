"""N0070: the paper's eutopic diagnosis model with its three pre-split fitted steps, and the same model
with each of them confined to the derivation set.

Conditions (rba4.run_conditions over the stages qnorm / degs / corfilt):

    A            all three fitted on all 125 arrays, then the 80/20 split -- the paper's order
    B            all three fitted inside the 80% derivation set
    C_<step>     A with that one step moved inside the derivation set
    K_<step>     B with that one step put back on all samples
    A_pub        A, but the feature set frozen to the ten genes the paper itself reports after its
                 correlation filter (Supplement Figure 1A).  This is the arm whose AUC is compared with
                 Table 2, because rerunning the paper's stated filter here does not return its ten genes.

Hyperparameter search is inside the estimator (LogisticRegressionCV, RFECV), so it is fitted on the
derivation rows in every condition -- which is what the paper describes ("Model training and
hyperparameter tuning were conducted on the derivation set (80%)") and is therefore not one of the
leaking steps.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from rba4 import Pipe, Stage, oof, run_conditions, record, paired_ci, splits, ROOT as RROOT
from rba4.steps import Select, limma_p
from pipeline import Qnorm, CorFilter, D

PRIMARY_MODEL = "LASSO"
SEEDS = range(20)
K = 0            # holdout: one split per seed
TEST_SIZE = 0.2


class PubSelect(BaseEstimator, TransformerMixin):
    """The feature set the paper reports, held fixed: not fitted on anything."""

    def __init__(self, genes=(), all_genes=()):
        self.genes, self.all_genes = genes, all_genes

    def fit(self, X, y=None):
        self.mask_ = np.array([g in set(self.genes) for g in self.all_genes])
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


def models():
    """The paper's four algorithms.  Every one of them does its own tuning on the rows it is fitted on."""
    return {
        "LASSO": make_pipeline(StandardScaler(),
                               LogisticRegressionCV(penalty="l1", solver="liblinear", cv=10,
                                                    scoring="roc_auc", max_iter=5000)),
        "BLR": make_pipeline(StandardScaler(), LogisticRegression(penalty=None, max_iter=5000)),
        "SVM-RFE": make_pipeline(StandardScaler(),
                                 RFECV(SVC(kernel="linear"), cv=10, scoring="accuracy", min_features_to_select=1)),
        # n_jobs=1: xgboost otherwise opens one thread per core inside each joblib worker, which on a
        # shared machine costs far more in contention than it saves on a 100 x 9 matrix
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=0, n_jobs=1, nthread=1),
    }


def build(est, genes=None, all_genes=None):
    """qnorm -> degs -> corfilt -> estimator, or qnorm -> frozen gene set -> estimator for A_pub."""
    if genes is None:
        stages = [Stage("qnorm", Qnorm(), leak="L2"),
                  Stage("degs", Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1), leak="L1"),
                  Stage("corfilt", CorFilter(0.7), leak="L2")]
    else:
        stages = [Stage("qnorm", Qnorm(), leak="L2"),
                  Stage("pub", PubSelect(genes, all_genes), leak="")]
    return Pipe(stages=stages, est=est)


def selection_report(X, y, all_genes):
    """What the two selection steps keep on all 125 arrays, and inside each seed's derivation set."""
    out = {"all": {}, "folds": []}
    pipe = build(None)
    q = Qnorm().fit(X); G = q.transform(X)
    s = Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1).fit(G, y)
    deg = np.array(all_genes)[s.get_support()]
    c = CorFilter(0.7).fit(G[:, s.get_support()])
    out["all"] = {"degs": sorted(map(str, deg)),
                  "after_corfilter": sorted(map(str, deg[c.get_support()]))}
    for seed in SEEDS:
        (tr, te), = splits(y, "holdout", seed=seed, test_size=TEST_SIZE)
        q = Qnorm().fit(X[tr]); G = q.transform(X)
        s = Select(func=limma_p, alpha=0.05, min_diff=0.2, min_k=1).fit(G[tr], y[tr])
        d = np.array(all_genes)[s.get_support()]
        c = CorFilter(0.7).fit(G[np.ix_(tr, s.get_support())])
        out["folds"].append({"seed": seed, "degs": sorted(map(str, d)),
                             "after_corfilter": sorted(map(str, d[c.get_support()]))})
    def jac(a, b):
        a, b = set(a), set(b)
        return len(a & b) / len(a | b) if a | b else 1.0
    out["jaccard_degs"] = [jac(out["all"]["degs"], f["degs"]) for f in out["folds"]]
    out["jaccard_after_corfilter"] = [jac(out["all"]["after_corfilter"], f["after_corfilter"])
                                      for f in out["folds"]]
    return out


def runs_from_predictions(model):
    """Rebuild the per-condition run dicts paired_ci needs from the saved out-of-fold predictions."""
    f = RROOT / "results/predictions" / ("N0070.tsv.gz" if model == PRIMARY_MODEL else f"N0070_{model}.tsv.gz")
    d = pd.read_csv(f, sep="\t")
    out = []
    for (cond, seed), g in d.groupby(["condition", "seed"]):
        out.append(dict(index=g["index"].values, y=g.y.values, score=g.score.values,
                        pred=g.pred.values, fold=g.fold.values, condition=cond, seed=int(seed)))
    return out


def main():
    meta = pd.read_csv(D / "samples.tsv", sep="\t")
    rows = np.concatenate([np.arange((meta.platform == c).sum()) for c in (0, 1)])
    X = np.column_stack([meta.platform.values, rows])
    # 0 = endometriosis, 1 = control.  evaluate() takes np.unique(y)[1] as the positive class, so
    # sensitivity and specificity come out on the control class -- which is the coding Table 2's own
    # arithmetic implies (sensitivity 0.75 = 6/8 over 8 positives in a 25-sample test set drawn from
    # 85 EMs and 40 controls, so its "positive" is the smaller, control, group).
    y = (meta.label.values == "control").astype(int)
    ids = meta["sample"].values
    all_genes = sorted(pd.read_csv(D / "probeset_symbol.tsv", sep="\t").symbol.unique())
    pub10 = json.load(open(D / "prepare_report.json"))["checkpoints"]["supp_fig1A_after_correlation_filter"]

    here = Path(__file__).resolve().parent
    want = sys.argv[1:] or list(models())

    if "--assemble" not in want:
        sel = selection_report(X, y, all_genes)
        print("all-sample DEGs", len(sel["all"]["degs"]), "| after filter", len(sel["all"]["after_corfilter"]))
        (here / "_frag_selection.json").write_text(json.dumps(sel))

        for name, est in models().items():
            if name not in want:
                continue
            runs = run_conditions(build(est), X, y, "holdout", k=K, seeds=SEEDS,
                                  test_size=TEST_SIZE, n_jobs=2)
            pub = build(est, pub10, all_genes)
            for seed in SEEDS:
                f = splits(y, "holdout", seed=seed, test_size=TEST_SIZE)
                r = oof(pub, X, y, f, leaky={"qnorm"}, seed=seed)
                runs.append({**r, "condition": "A_pub", "seed": seed})
            # the primary model's predictions are the ones the repository's checks read
            t = record("N0070", runs, task="binary", dataset="GSE25628+GSE51981_eutopic", model=name,
                       ids=ids, suffix="" if name == PRIMARY_MODEL else f"_{name}", append=True)
            g = t.groupby(["condition", "metric"]).value.mean().unstack()
            print(name, {c: round(float(v), 4) for c, v in g["auroc"].items()}, flush=True)

    sel = json.loads((here / "_frag_selection.json").read_text())
    res = {"cohort": {"n": int(len(y)), "EMs": int((y == 0).sum()), "control": int((y == 1).sum()),
                      "datasets": meta.dataset.value_counts().to_dict()},
           "selection": sel,
           "n_selected_all_samples": len(sel["all"]["after_corfilter"]),
           "n_degs_all_samples": len(sel["all"]["degs"]),
           "n_selected_per_fold": [len(f["after_corfilter"]) for f in sel["folds"]],
           "n_degs_per_fold": [len(f["degs"]) for f in sel["folds"]],
           "jaccard_all_vs_fold_degs": float(np.mean(sel["jaccard_degs"])),
           "jaccard_all_vs_fold_selected": float(np.mean(sel["jaccard_after_corfilter"])),
           "published_ten_genes": pub10,
           "primary": {"model": PRIMARY_MODEL, "metric": "auroc", "published_value": 0.846},
           "conditions": {}, "ci": {}}
    # The per-condition means come from the metrics file and the paired intervals are recomputed from
    # the saved out-of-fold predictions, so the summary can be rebuilt without rerunning any model.
    tsv = pd.read_csv(RROOT / "results/reproduction/N0070_metrics.tsv", sep="\t")
    for name in models():
        sub = tsv[tsv.model == name]
        if not len(sub):
            continue
        g = sub.groupby(["condition", "metric"]).value.mean().unstack()
        res["conditions"][name] = {c: {m: float(v) for m, v in row.items() if not np.isnan(v)}
                                   for c, row in g.iterrows()}
        runs = runs_from_predictions(name)
        res["ci"][name] = {f"A_vs_{o}": {m: [float(x) for x in paired_ci(runs, m, a="A", b=o)]
                                         for m in ("auroc", "accuracy")}
                           for o in sorted(res["conditions"][name]) if o != "A"}
    A = res["conditions"][PRIMARY_MODEL]
    res["delta_primary"] = {"A_minus_B_auroc": A["A"]["auroc"] - A["B"]["auroc"],
                            "A_minus_C_qnorm_auroc": A["A"]["auroc"] - A["C_qnorm"]["auroc"],
                            "A_minus_C_degs_auroc": A["A"]["auroc"] - A["C_degs"]["auroc"],
                            "A_minus_C_corfilt_auroc": A["A"]["auroc"] - A["C_corfilt"]["auroc"]}
    res["delta_primary"]["interaction_auroc"] = (
        res["delta_primary"]["A_minus_B_auroc"]
        - sum(res["delta_primary"][f"A_minus_C_{s}_auroc"] for s in ("qnorm", "degs", "corfilt")))
    (here / "results.json").write_text(json.dumps(res, indent=1))
    print("written")


if __name__ == "__main__":
    main()
