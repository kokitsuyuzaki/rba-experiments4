"""N0110: the size of the L6 path -- choosing the evaluation model on the reported external sets.

The paper trains four models (RF, SVM, KNN, XGBoost) on the full merged cohort, applies each to both external
datasets, and reports the best: "In GSE236932, SVM tended to be the best-suited evaluation model across all
gene panels, but this shifted to XGBoost and RF in GSE188715." The reported 0.932 is therefore a maximum over
a small set of choices made on the same two datasets whose AUROC is reported.

This script holds everything else at condition A -- the same panel, the same training cohort, the same
all-sample z-scoring of each external set -- and varies only the evaluation model, so the gap between the best
of the four and an a priori fixed choice is the optimism of that selection. It is not an A/B condition and is
not written into the metrics file; it is recorded in results_l6.json and quoted in notes.md.

Run with
  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
  /data/conda/envs/rba4-py/bin/python studies/N0110/l6.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rba4.steps import bh, limma_p                      # noqa: E402
from pipeline import Dgea, Drop, Panel, ZScore          # noqa: E402

import importlib.util                                    # noqa: E402
_s = importlib.util.spec_from_file_location("n0110run", HERE / "run.py")
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)


def models():
    d = {"rf": RandomForestClassifier(500, random_state=0, n_jobs=1, class_weight="balanced"),
         "svm": SVC(probability=True, random_state=0, class_weight="balanced"),
         "knn": KNeighborsClassifier(5)}
    try:
        from xgboost import XGBClassifier
        d["xgboost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                     eval_metric="logloss", random_state=0, n_jobs=1)
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier
        d["xgboost_substituted_by_gbm"] = GradientBoostingClassifier(random_state=0)
    return d


def main():
    X, M = _m.load()
    Xtr, Mtr = _m.stack(X, M, ["TCGA", "GTEx", "GSE133624"])
    Xex, Mex = _m.stack(X, M, ["GSE236932", "GSE188715"])
    ytr, yex = Mtr.tumour.to_numpy(), Mex.tumour.to_numpy()

    g = X["GTEx"]
    gs = (M["GTEx"].sex == "male").to_numpy().astype(int)
    q = bh(limma_p(g, gs))
    lfc = g[gs == 1].mean(0) - g[gs == 0].mean(0)
    excl = (q < 0.05) & (np.abs(lfc) > 1.0)

    dg = Dgea(exclude=excl).fit(Xtr, ytr)
    Dtr = dg.transform(Xtr)
    Ztr = ZScore().fit(Dtr).transform(Dtr)
    pn = Panel(k=50, random_state=0).fit(Ztr, ytr)
    Ftr = Drop().transform(pn.transform(Ztr))
    Dex = dg.transform(Xex)
    Fex = Drop().transform(pn.transform(ZScore().fit(Dex).transform(Dex)))

    out = {"note": __doc__.strip().splitlines()[0], "per_model": {}}
    for name, m in models().items():
        m.fit(Ftr, ytr)
        s = m.predict_proba(Fex)[:, 1]
        per = {ds: float(roc_auc_score(yex[(Mex.dataset == ds).to_numpy()],
                                       s[(Mex.dataset == ds).to_numpy()]))
               for ds in ("GSE236932", "GSE188715")}
        per["mean_of_two"] = float(np.mean([per["GSE236932"], per["GSE188715"]]))
        per["pooled"] = float(roc_auc_score(yex, s))
        out["per_model"][name] = per
    v = {k: w["mean_of_two"] for k, w in out["per_model"].items()}
    best = max(v, key=v.get)
    out["best_model_on_the_reported_sets"] = best
    out["best_mean_of_two"] = v[best]
    out["mean_over_the_four_models"] = float(np.mean(list(v.values())))
    out["optimism_of_choosing_the_model_on_these_sets"] = v[best] - out["mean_over_the_four_models"]
    out["best_minus_worst"] = v[best] - min(v.values())
    out["per_dataset_best_model"] = {
        ds: max(out["per_model"], key=lambda k: out["per_model"][k][ds])
        for ds in ("GSE236932", "GSE188715")}
    (HERE / "results_l6.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
