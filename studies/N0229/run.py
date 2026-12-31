"""N0229: the 8,000-gene MAD filter and the feature standardisation are both fitted on every sample.

The paper names only the MAD filter ("We subset the gene expression matrix to the 8,000 most variably
expressed genes by median absolute deviation (MAD)"); the released scripts/pancancer_classifier.py
shows a second step of the same kind two lines later, StandardScaler().fit(x_df), fitted on the whole
modelling matrix before train_test_split.  Both are audited.

Conditions
  A0        the authors' own run: both steps on all 4,759 modelled tumours, a stratified 90/10 split
            with random_state=0, and GridSearchCV over their 7x7 hyperparameter grid.  Compared with
            classifiers/RAS/classifier_summary.txt (testing AUROC 0.8412, CV AUROC 0.8433) and with
            the text's "above 84%".
  A         the same order of operations under the paper's reporting CV: balanced 5-fold, stratified
            by cancer type and Ras status, with the hyperparameters the paper fixed (alpha = 0.1,
            l1_ratio = 0.15).
  B         MAD filter and scaler both fitted inside the outer training fold.
  C_mad / K_scale   only the MAD filter corrected (the scaler still sees every sample).
  C_scale / K_mad   only the scaler corrected (the MAD filter still sees every sample).
  D         the paper's covariate-only baseline: cancer-type dummies and log10 mutation count.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score
from statsmodels.robust.scale import mad

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci

D = Path("/data/rba4/processed/N0229")
SRC = Path("/data/rba4/src/N0229/x/pancancer-master")
GENES = ["KRAS", "HRAS", "NRAS"]
NKEEP, ALPHA, L1 = 8000, 0.1, 0.15
ALPHAS = [0.1, 0.13, 0.15, 0.18, 0.2, 0.25, 0.3]
L1S = [0.15, 0.155, 0.16, 0.2, 0.25, 0.3, 0.4]
SEEDS = range(20)
NJOBS = 4


class MadKeep(BaseEstimator, TransformerMixin):
    """The first n_expr columns are expression; keep the n with the largest MAD over the fitting rows."""
    def __init__(self, n=8000, n_expr=0):
        self.n, self.n_expr = n, n_expr

    def fit(self, X, y=None):
        d = mad(np.asarray(X[:, :self.n_expr], np.float64))
        m = np.zeros(self.n_expr, bool); m[np.argsort(-d, kind="stable")[:self.n]] = True
        self.mask_ = m; return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X)
        return np.hstack([X[:, :self.n_expr][:, self.mask_], X[:, self.n_expr:]])


class ScaleExpr(BaseEstimator, TransformerMixin):
    """StandardScaler on the expression block only; covariates are passed through, as in the repo."""
    def __init__(self, n_cov=0):
        self.n_cov = n_cov

    def fit(self, X, y=None):
        Z = np.asarray(X, np.float64)[:, :X.shape[1] - self.n_cov]
        self.mu_ = Z.mean(0); s = Z.std(0); self.sd_ = np.where(s > 0, s, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, np.float64); k = X.shape[1] - self.n_cov
        return np.hstack([(X[:, :k] - self.mu_) / self.sd_, X[:, k:]])


def sgd(alpha=ALPHA, l1=L1):
    return SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=alpha, l1_ratio=l1,
                         class_weight="balanced", max_iter=5, tol=None, random_state=0)


def load():
    X = np.load(D / "expr_freeze.npy", mmap_mode="r")
    genes = (D / "expr_genes.txt").read_text().split()
    samples = (D / "expr_samples.txt").read_text().split()
    model = pd.read_pickle(D / "model.pkl")
    freeze = pd.read_csv(SRC / "data/sample_freeze.tsv", sep="\t", index_col=0)
    dummies = pd.get_dummies(freeze.set_index("SAMPLE_BARCODE").DISEASE).astype(float)

    keep_cols = [i for i, g in enumerate(genes) if g not in set(GENES)]         # --drop
    E = np.asarray(X[model.row.to_numpy()][:, keep_cols], np.float32)
    cov = np.hstack([dummies.reindex(model.index).to_numpy(float),
                     model.log10_mut.to_numpy(float)[:, None]])
    Xa = np.hstack([E, cov.astype(np.float32)])
    y = model.y.to_numpy(int)
    strat = (model.disease.astype(str) + "_" + model.y.astype(str)).to_numpy()
    return Xa, y, strat, np.array(model.index), E.shape[1], cov.shape[1], model


def a0(Xa, y, strat, n_expr, n_cov):
    """The authors' run, step for step."""
    Z = MadKeep(NKEEP, n_expr).fit(Xa).transform(Xa)
    Z = ScaleExpr(n_cov).fit(Z).transform(Z)
    tr, te, ytr, yte = train_test_split(np.arange(len(y)), y, test_size=0.1, random_state=0, stratify=strat)
    gs = GridSearchCV(sgd(), {"alpha": ALPHAS, "l1_ratio": L1S}, cv=5, scoring="roc_auc", n_jobs=NJOBS)
    gs.fit(Z[tr], ytr)
    best = gs.best_estimator_
    cv = cross_val_predict(best, Z[tr], ytr, cv=5, method="decision_function")
    return dict(n_train=len(tr), n_test=len(te), n_features=int(Z.shape[1]),
                n_train_positive=int(ytr.sum()), n_train_negative=int((ytr == 0).sum()),
                best_alpha=float(gs.best_params_["alpha"]), best_l1_ratio=float(gs.best_params_["l1_ratio"]),
                training_auroc=float(roc_auc_score(ytr, best.decision_function(Z[tr]))),
                testing_auroc=float(roc_auc_score(yte, best.decision_function(Z[te]))),
                testing_aupr=float(average_precision_score(yte, best.decision_function(Z[te]))),
                cv_auroc=float(roc_auc_score(ytr, cv)), cv_aupr=float(average_precision_score(ytr, cv)),
                n_nonzero_coefficients=int((best.coef_ != 0).sum()))


def main():
    Xa, y, strat, ids, n_expr, n_cov, model = load()
    pub = json.loads((D / "prepare_report.json").read_text())
    res_a0 = a0(Xa, y, strat, n_expr, n_cov)

    pipe = Pipe([Stage("mad", MadKeep(NKEEP, n_expr), leak="L2"),
                 Stage("scale", ScaleExpr(n_cov), leak="L2")], sgd())
    SETS = {"A": ("mad", "scale"), "B": (), "only_mad": ("mad",), "only_scale": ("scale",)}
    ALIAS = {"A": ["A"], "B": ["B"], "only_mad": ["K_mad", "C_scale"], "only_scale": ["K_scale", "C_mad"]}

    runs = []
    for seed in SEEDS:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.arange(len(y)), strat))
        for key, leaky in SETS.items():
            r = oof(pipe, Xa, y, folds, leaky, seed=seed, nested=False, n_jobs=NJOBS)
            for name in ALIAS[key]:
                runs.append({**r, "condition": name, "seed": seed})
        rd = oof(Pipe([], sgd()), Xa[:, n_expr:].astype(np.float64), y, folds, (), seed=seed, nested=False)
        runs.append({**rd, "condition": "D", "seed": seed})

    record("N0229", runs, "binary", dataset="TCGA PanCanAtlas, 16 cancer types, Ras status",
           model="elastic-net SGD logistic regression", ids=ids)

    mean = lambda c, m: float(np.mean([evaluate(r["y"], r["score"], r["pred"])[m]
                                       for r in runs if r["condition"] == c]))
    conds = ["A", "B", "K_mad", "C_mad", "K_scale", "C_scale", "D"]
    out = dict(
        published_value=0.84,
        published_claim="an area under the receiver operating characteristic (AUROC) curve above 84% "
                        "and an area under the precision recall (AUPR) curve above 63% in the "
                        "cross-validation and testing sets",
        authors_summary=pub["authors_summary"],
        A0=res_a0,
        cohort=dict(n=len(y), n_positive=int(y.sum()), n_genes_in_X=n_expr, n_covariates=n_cov,
                    n_diseases=int(model.disease.nunique())),
        auroc={c: mean(c, "auroc") for c in conds},
        auprc={c: mean(c, "auprc") for c in conds},
        accuracy={c: mean(c, "accuracy") for c in conds},
        ci={f"A_vs_{b}": {m: list(map(float, paired_ci(runs, m, a="A", b=b))) for m in ("auroc", "auprc")}
            for b in ("B", "C_mad", "C_scale")},
        interaction_auroc=None,
        mad8000_jaccard_all9075_vs_model=pub["mad8000_jaccard_all9075_vs_model"],
        prepare_report=pub,
    )
    dAB = out["auroc"]["A"] - out["auroc"]["B"]
    out["interaction_auroc"] = dAB - ((out["auroc"]["A"] - out["auroc"]["C_mad"]) +
                                      (out["auroc"]["A"] - out["auroc"]["C_scale"]))
    (ROOT / "studies/N0229/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
