"""N0150: reproduce the published 98.84% accuracy and move the three fitted steps inside the training 70%.

Conditions (analysis_plan section 2)
  A0        the paper's own order and its own evaluation sets: the variance threshold, the Pearson screen and
            SMOTE on all 5,434 rows, the SMOTE-expanded 8,766 rows split 70:30 into the paper's 6,136 and
            2,630, GridSearchCV with 10-fold CV over the Section 2.4 grid on the training part, then the
            Table 12 (training) and Table 16 (testing) figures. Synthetic rows are evaluated, as they were
            in the paper.
  A         the same order of operations, but on the 20 shared outer 70:30 splits of the 5,434 real rows,
            with only real rows evaluated.
  B         all three steps fitted inside the outer training rows.
  C_<step>  A with one step corrected;  K_<step>  B with one step put back on all rows.

Metric: accuracy (analysis_plan section 5 - the first metric given for the highlighted models in the abstract).
Writes results/reproduction/N0150_metrics.tsv and results/predictions/N0150.tsv.gz.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn import metrics as M
from sklearn.model_selection import StratifiedShuffleSplit
from rba4 import Pipe, Stage, run_conditions, oof, splits, record, paired_ci, summarise, evaluate
from pipeline import COLUMNS, CONSTANT, WHO_KEEP, RF_BEST, RF_GRID, VarThresh, PCCWho, Smote, rf, rf_gridsearch

D = Path("/data/rba4/processed/N0150")
Xdf = pd.read_pickle(D / "symptoms.pkl")
lab = pd.read_csv(D / "labels.tsv", sep="\t")
X = Xdf.to_numpy(float)
y = lab.y.to_numpy(int)
ids = lab["sample"].to_numpy()
assert list(Xdf.columns) == COLUMNS, list(Xdf.columns)
assert X.shape == (5434, 20) and y.sum() == 4383, (X.shape, y.sum())

PREFILTER = np.array([c not in set(CONSTANT) for c in COLUMNS])     # what the variance threshold leaves
TASK, DATASET, MODEL, METRIC = "binary", "Kaggle COVID-19 Symptoms and Presence (n=5434)", "random forest", "accuracy"
TEST_SIZE = 0.3
SEEDS = range(20)
N_JOBS = 6

PUBLISHED = dict(
    abstract_accuracy=0.9884, abstract_sensitivity=1.00, abstract_specificity=0.9879, abstract_auc=0.9884,
    table12_training=dict(accuracy=0.9884, sensitivity=1.0000, specificity=0.9769, auc=0.9884),
    table16_testing=dict(accuracy=0.9875, sensitivity=1.0000, specificity=0.9749, auc=0.9875),
    table14_training_confusion=dict(negative=[3068, 0], positive=[71, 2997]),
    table18_testing_confusion=dict(negative=[1315, 0], positive=[33, 1282]),
    table7_best_gridsearch_accuracy=0.9875,
    n_train=6136, n_test=2630, n_after_smote=8766, n_features_after_variance_threshold=18,
    n_features_used=16,
)


def pipe(est):
    return Pipe([Stage("vthresh", VarThresh(), leak="L2"),
                 Stage("select", PCCWho(who=WHO_KEEP, names=COLUMNS, prefilter=PREFILTER), leak="L1"),
                 Stage("smote", Smote(), kind="resample", leak="L5")], est)


def scores(ytrue, yhat, p1):
    """The paper's four figures. Its 'sensitivity' is the recall of the *negative* class (Tables 13-19), and
    its 'AUC' equals (sensitivity + specificity) / 2 to the digit, i.e. balanced accuracy, not a ROC area."""
    neg_recall = M.recall_score(1 - ytrue, 1 - yhat)
    pos_recall = M.recall_score(ytrue, yhat)
    return dict(accuracy=float(M.accuracy_score(ytrue, yhat)),
                sensitivity_negative_class=float(neg_recall), specificity_positive_class=float(pos_recall),
                balanced_accuracy=float((neg_recall + pos_recall) / 2),
                roc_auc=float(M.roc_auc_score(ytrue, p1)) if len(np.unique(ytrue)) > 1 else float("nan"),
                confusion=M.confusion_matrix(ytrue, yhat).tolist())


def a0(seed, search):
    """The paper's own analysis end to end: every step on all rows, then its 70:30 split of the 8,766."""
    v = VarThresh().fit(X)
    Z = v.transform(X)
    s = PCCWho(who=WHO_KEEP, names=COLUMNS, prefilter=PREFILTER).fit(Z, y)
    Z = s.transform(Z)
    Xr, yr = Smote(random_state=seed).fit_resample(Z, y)
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.3, random_state=seed).split(Xr, yr))
    est = rf_gridsearch(cv=10, n_jobs=N_JOBS) if search else rf(random_state=seed)
    est.fit(Xr[tr], yr[tr])
    out = dict(seed=seed, n_total=int(len(yr)), n_train=int(len(tr)), n_test=int(len(te)),
               n_features=int(s.mask_.sum()),
               features=[str(f) for f in s.names_in_[s.mask_]],
               train=scores(yr[tr], est.predict(Xr[tr]), est.predict_proba(Xr[tr])[:, 1]),
               test=scores(yr[te], est.predict(Xr[te]), est.predict_proba(Xr[te])[:, 1]))
    if search:
        out["gridsearch"] = dict(best_params={k: (v if not isinstance(v, np.generic) else v.item())
                                             for k, v in est.best_params_.items()},
                                 best_cv_accuracy=float(est.best_score_), n_configs=int(len(est.cv_results_["params"])))
    return out


if __name__ == "__main__":
    t0 = time.time()
    # ---------------- A0 ----------------
    A0_SEARCH = a0(0, search=True)
    print("A0 (grid search):", json.dumps({k: A0_SEARCH[k] for k in ("n_train", "n_test", "n_features", "gridsearch")}), flush=True)
    A0_SEEDS = Parallel(N_JOBS)(delayed(a0)(s, False) for s in SEEDS)
    print(f"A0 over {len(SEEDS)} seeds done in {time.time() - t0:.0f}s", flush=True)

    # ---------------- A, B, C, K on shared outer splits of the real rows ----------------
    runs = run_conditions(pipe(rf()), X, y, "holdout", seeds=SEEDS, test_size=TEST_SIZE, n_jobs=N_JOBS)
    t = record("N0150", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)
    print(f"conditions done in {time.time() - t0:.0f}s", flush=True)

    # ---------------- fidelity check: the paper's own 10-fold grid search inside each outer training set ----
    # 300 configurations x 10 inner folds per outer split, so three repetitions rather than twenty
    # (analysis_plan section 6). A and B share the identical search budget.
    GS_SEEDS = range(3)
    arms = [(s, c) for s in GS_SEEDS for c in ("A", "B")]
    gs = Parallel(6)(delayed(oof)(pipe(rf_gridsearch(cv=10, n_jobs=1)), X, y,
                                  splits(y, "holdout", 10, s, None, TEST_SIZE),
                                  ({"vthresh", "select", "smote"} if c == "A" else set()), s, False)
                     for s, c in arms)
    gs = [{**r, "condition": c, "seed": s} for r, (s, c) in zip(gs, arms)]
    record("N0150", gs, TASK, dataset=DATASET, model="random forest, 10-fold GridSearchCV in the training set",
           ids=ids, suffix="_gridsearch", append=True)
    print(f"grid-search arms done in {time.time() - t0:.0f}s", flush=True)

    # ---------------- what the selection keeps under the authors' order ----------------
    v = VarThresh().fit(X)
    sel = PCCWho(who=WHO_KEEP, names=COLUMNS, prefilter=PREFILTER).fit(v.transform(X), y)
    chosen_all = [str(f) for f in sel.names_in_[sel.mask_]]
    full = set(np.flatnonzero(sel.mask_))
    jac = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
    jaccard = {}
    nsel = {}
    for r in runs:
        v2 = [x for x in r["selected"] if x is not None]
        if v2:
            jaccard.setdefault(r["condition"], []).append(float(np.mean([jac(set(x), full) for x in v2])))
            nsel.setdefault(r["condition"], []).extend([len(x) for x in v2])

    S = summarise(runs, TASK)
    Sg = summarise(gs, TASK)
    by = lambda tab, m: tab[tab.metric == m].groupby("condition").value.agg(["mean", "std"]).to_dict("index")

    out = dict(
        n_samples=int(len(y)), n_features=int(X.shape[1]),
        class_counts=dict(positive=int(y.sum()), negative=int((y == 0).sum())),
        n_distinct_rows=466, n_distinct_predictor_patterns=453,
        published=PUBLISHED,
        A0=dict(gridsearch_seed0=A0_SEARCH,
                over_seeds=dict(
                    train_accuracy=[float(np.mean([a["train"]["accuracy"] for a in A0_SEEDS])),
                                    float(np.std([a["train"]["accuracy"] for a in A0_SEEDS], ddof=1))],
                    test_accuracy=[float(np.mean([a["test"]["accuracy"] for a in A0_SEEDS])),
                                   float(np.std([a["test"]["accuracy"] for a in A0_SEEDS], ddof=1))],
                    train_balanced_accuracy=float(np.mean([a["train"]["balanced_accuracy"] for a in A0_SEEDS])),
                    test_balanced_accuracy=float(np.mean([a["test"]["balanced_accuracy"] for a in A0_SEEDS])),
                    test_roc_auc=float(np.mean([a["test"]["roc_auc"] for a in A0_SEEDS])))),
        n_selected_all_samples=int(sel.mask_.sum()),
        selected_all_samples=chosen_all,
        published_feature_count=16,
        selection_matches_published_set=sorted(chosen_all) == sorted([
            "Sore throat", "Dry Cough", "Abroad travel", "Breathing Problem", "Attended Large Gathering",
            "Contact with COVID Patient", "Fever", "Family working in Public Exposed Places",
            "Visited Public Exposed Places", "Hyper Tension", "Asthma", "Diabetes", "Heart Disease",
            "Running Nose", "Headache", "Fatigue"]),
        n_selected_by_condition={c: dict(median=float(np.median(v2)), min=int(min(v2)), max=int(max(v2)))
                                 for c, v2 in nsel.items()},
        jaccard_to_all_sample_selection={c: float(np.mean(v2)) for c, v2 in jaccard.items()},
        metrics_by_condition={m: by(S, m) for m in ("accuracy", "balanced_accuracy", "auroc", "sensitivity",
                                                    "specificity", "f1", "mcc")},
        metrics_by_condition_gridsearch={m: by(Sg, m) for m in ("accuracy", "balanced_accuracy", "auroc")},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m, TASK))) for m in ("accuracy", "balanced_accuracy", "auroc")},
        ci_A_vs_C={c: list(map(float, paired_ci(runs, METRIC, TASK, a="A", b=c)))
                   for c in ("C_vthresh", "C_select", "C_smote")},
        ci_B_vs_K={c: list(map(float, paired_ci(runs, METRIC, TASK, a=c, b="B")))
                   for c in ("K_vthresh", "K_select", "K_smote")},
        ci_A_vs_B_gridsearch={m: list(map(float, paired_ci(gs, m, TASK))) for m in ("accuracy", "auroc")},
        n_test_real=int(np.mean([len(r["y"]) for r in runs if r["condition"] == "A"])),
        seeds=list(SEEDS), gridsearch_seeds=list(GS_SEEDS), test_size=TEST_SIZE,
        rf_fixed=RF_BEST, rf_grid={k: list(v2) for k, v2 in RF_GRID.items()},
        seconds=float(time.time() - t0),
    )
    d = out["metrics_by_condition"]["accuracy"]
    out["delta_A_minus_B_accuracy"] = float(d["A"]["mean"] - d["B"]["mean"])
    out["interaction_accuracy"] = float(out["delta_A_minus_B_accuracy"]
                                        - sum(d["A"]["mean"] - d[f"C_{s}"]["mean"] for s in ("vthresh", "select", "smote")))
    (ROOT / "studies/N0150/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published", "A0", "rf_grid")}, indent=1, default=float))
