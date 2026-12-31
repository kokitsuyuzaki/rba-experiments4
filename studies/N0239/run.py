"""N0239: reproduce the published mouse out-of-bag AUC; no A/B contrast is possible (NO_CV_METRIC).

The paper's representative target -- early (30-60 days) versus late (90-150 days) M.tb infection in mouse
blood, Random Forest, AUC 0.99 -- is estimated only from the Random Forest's own out-of-bag votes:

    Methods > Machine learning predictions:
    "For predicting time since infection in mice, we used the Random Forest algorithm in R with default
     parameter values. Out-of-bag predictions were used to estimate model accuracy, which corresponds
     approximately to threefold cross-validation."

There is no outer split and no cross-validation of the pipeline, so the fit scope of the normalisation steps
cannot be varied against a held-out set without inventing a split the authors did not use.  This script
therefore reproduces the published estimate only (condition A0) and records the reason code NO_CV_METRIC.

The preprocessing follows the released notebook exactly (github.com/remi10001/TB,
"Time Since Infection_Submission_Streamlinedcode.ipynb", cells 15 and 23): detection-P filter, quantile
normalisation over all 26 arrays, floor at 10, two-fold-from-median filter, log2(x+1), then
randomForest(stage ~ .) on the 20 infected mice with default parameters and the AUC of its OOB votes.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import evaluate
from rba4.metrics import summarise, save_predictions
from sklearn.ensemble import RandomForestClassifier

D = Path("/data/rba4/processed/N0239")
SEEDS = range(10)          # the model is stochastic; the plan asks for 10 repetitions in that case


def quantile_normalise(V):
    """preprocessCore::normalize.quantiles: every column mapped onto the mean of the sorted columns."""
    V = np.asarray(V, float); ref = np.sort(V, axis=0).mean(1); out = np.empty_like(V)
    for j in range(V.shape[1]):
        r = V[:, j].argsort().argsort(); out[:, j] = ref[r]
    return out


def preprocess(value, detp, cols):
    """The released pipeline, fitted over the arrays in `cols` (the paper uses all 26)."""
    keep = (detp[cols].le(0.01).mean(1) >= 0.10).values
    V = quantile_normalise(value.loc[keep, cols].values)
    V = np.maximum(V, 10.0)
    med = V / np.median(V, axis=1, keepdims=True)
    var = ((med > 2.0).mean(1) > 0.10) | ((med < 0.5).mean(1) > 0.10)
    V = np.log2(V[var] + 1)
    return pd.DataFrame(V, index=value.index[keep][var], columns=cols)


def main():
    value = pd.read_pickle(D / "value.pkl"); detp = pd.read_pickle(D / "detp.pkl")
    P = pd.read_csv(D / "pheno.tsv", sep="\t", index_col=0)
    allc = list(value.columns)
    Z = preprocess(value, detp, allc)
    print("probes after the two filters:", Z.shape[0], "(all 26 arrays used by the normalisation)")

    inf = P.index[P["infected"]].tolist()
    y = (P.loc[inf, "stage"] == "early").astype(int).values     # "early" is the positive class in the paper
    X = Z[inf].T.values
    print("infected mice:", len(inf), "early:", int(y.sum()), "late:", int((1 - y).sum()))

    runs, aucs = [], []
    for s in SEEDS:
        rf = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                                    bootstrap=True, oob_score=True, random_state=s, n_jobs=4)
        rf.fit(X, y)
        p = rf.oob_decision_function_[:, 1]                     # OOB vote fraction for "early"
        pred = (p >= 0.5).astype(int)
        r = dict(index=np.arange(len(y)), y=y, score=p, pred=pred, fold=np.zeros(len(y), int),
                 params=[{}], selected=[None], condition="A0", seed=s)
        runs.append(r); aucs.append(evaluate(y, p, pred)["auroc"])
    print("OOB AUC over %d forests: mean %.4f  min %.4f  max %.4f" % (len(aucs), np.mean(aucs), min(aucs), max(aucs)))

    # Only condition A0 exists for this target, so the A/B metrics file that the rest of the audit writes
    # would be misleading: the numbers go to results/reproduction/N0239_a0.tsv instead, and the per-sample
    # out-of-bag predictions to results/predictions/N0239.tsv.gz as usual.
    t = summarise(runs, "binary")
    t.insert(0, "study_id", "N0239"); t.insert(1, "dataset", "GSE124688 (mouse blood)")
    t.insert(2, "model", "Random Forest, out-of-bag votes")
    t["task"] = "binary"; t["reason_code"] = "NO_CV_METRIC"
    f = ROOT / "results/reproduction/N0239_a0.tsv"; f.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, sep="\t", index=False, float_format="%.6g")
    save_predictions("N0239", runs, np.array(inf))
    (ROOT / "results/reproduction/N0239_metrics.tsv").unlink(missing_ok=True)
    out = dict(n_arrays=len(allc), n_probes_after_filters=int(Z.shape[0]), n_infected=len(inf),
               n_early=int(y.sum()), n_late=int((1 - y).sum()),
               published_auc=0.99, published_ci=[0.96, 1.00],
               oob_auc_mean=float(np.mean(aucs)), oob_auc_min=float(min(aucs)), oob_auc_max=float(max(aucs)),
               oob_accuracy_mean=float(np.mean([(r["pred"] == r["y"]).mean() for r in runs])),
               reason_code="NO_CV_METRIC",
               note=("the only estimate the paper reports for this target is the Random Forest's own "
                     "out-of-bag vote AUC; there is no outer split, so A, B and the per-step C/K conditions "
                     "are not defined for it"))
    (ROOT / "studies/N0239/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
