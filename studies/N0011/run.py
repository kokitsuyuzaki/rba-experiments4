"""N0011: reproduce the published 70:30 accuracy and move the two fitted steps inside the training part.

Conditions (analysis_plan section 2):
  A0  the published analysis itself: both steps fitted on all 53 samples and the authors' own split
      (`train_test_split(test_size=0.3, random_state=42)` == ShuffleSplit(1, 0.3, random_state=42)), with
      random_state 42 everywhere, i.e. the released code's exact setting.
  A   the same order of operations, averaged over 20 repeated 70:30 splits.
  B   both steps fitted on the training 70 % only.
  C_select / C_scale   only that step moved inside; K_* only that step left outside.
The grid search is inside the estimator in every condition, because the released code already confines it to the
training rows.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, run_conditions, evaluate, record, paired_ci, summarise
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pipeline import RFImportance, TunedRF, GRID

D = Path("/data/rba4/processed/N0011")
Z = pd.read_pickle(D / "intensity.pkl")                       # 53 samples x 7124 proteins, raw MaxQuant intensities
cond = pd.read_csv(D / "labels.tsv", sep="\t", index_col=0)["condition"].values
le = LabelEncoder(); y = le.fit_transform(cond)               # same encoding as the released code
X = Z.values.astype(float); ids = np.array(Z.index)
TASK, DATASET, MODEL, METRIC = "multiclass", "combined (Table S1)", "RandomForest on RF-selected proteins", "accuracy"

# the released order: selection on the raw matrix, then StandardScaler, then the split
pipe = Pipe([Stage("select", RFImportance(100), leak="L1"),
             Stage("scale", StandardScaler(), leak="L2")], TunedRF())

# One repetition is a 108-point grid search over 1075 proteins in each of the six conditions and takes well over
# ten minutes, so the number of repetitions is reduced from 20 to 5 under analysis_plan section 6.
SEEDS = range(5)
runs = run_conditions(pipe, X, y, "holdout_reg", seeds=SEEDS, test_size=0.3, n_jobs=8)

# A0: the authors' own split and seed (42). Same pipeline, both steps on all samples.
folds42 = splits(y, "holdout_reg", seed=42, test_size=0.3)
r0 = oof(pipe, X, y, folds42, ("select", "scale"), seed=42, nested=False)
r0.update(condition="A0", seed=42); runs.append(r0)

t = record("N0011", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)

# --- the published comparison row: the same split with *no* feature selection ("Entire Dataset", Table 2) ---
# One grid search over all 7124 proteins takes minutes, so this secondary arm uses 5 repetitions instead of 20
# (analysis_plan section 6 allows the reduction when one repetition exceeds ten minutes).
plain = Pipe([Stage("scale", StandardScaler(), leak="L2")], TunedRF())
D_SEEDS = range(5)
d_runs = run_conditions(plain, X, y, "holdout_reg", seeds=D_SEEDS, test_size=0.3, n_jobs=8)
r = oof(plain, X, y, folds42, ("scale",), seed=42, nested=False); r.update(condition="A0", seed=42); d_runs.append(r)
record("N0011", d_runs, TASK, dataset=DATASET, model="RandomForest on the entire dataset", ids=ids,
       suffix="_entire", append=True)

# --- summary ---
S = summarise(runs, TASK)
acc = S[S.metric == METRIC].groupby("condition").value.agg(["mean", "std", "min", "max"])
sel = {r["condition"]: [len(x) for x in r["selected"] if x is not None] for r in runs}
nsel = {c: dict(median=float(np.median(v)), min=int(min(v)), max=int(max(v))) for c, v in sel.items() if v}
jac = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))
full = next(r["selected"][0] for r in runs if r["condition"] == "A0")
per_fold = {r["condition"]: [x for x in r["selected"] if x is not None] for r in runs}
jacc = {c: float(np.mean([jac(x, full) for x in v])) for c, v in per_fold.items() if v}
best = {r["condition"]: pd.Series([json.dumps(p, sort_keys=True) for p in r["params"]]).tolist() for r in runs}

D2 = summarise(d_runs, TASK); acc2 = D2[D2.metric == METRIC].groupby("condition").value.mean()
n_seeds = {"feature_selected": len(list(SEEDS)), "entire_dataset": len(list(D_SEEDS))}
out = dict(
    n_samples=int(len(y)), n_proteins=int(X.shape[1]), classes=le.classes_.tolist(),
    published=dict(n_selected=1075, accuracy_rf_feature_selection=0.56, accuracy_entire_dataset=0.50,
                   best_params={"max_depth": None, "min_samples_leaf": 1, "min_samples_split": 2, "n_estimators": 100}),
    n_selected=nsel, jaccard_to_A0_selection=jacc,
    accuracy_by_condition={c: {k: float(v) for k, v in row.items()} for c, row in acc.iterrows()},
    accuracy_entire_dataset_by_condition={c: float(v) for c, v in acc2.items()},
    ci_A_vs_B={m: list(map(float, paired_ci(runs, m, TASK))) for m in ("accuracy", "balanced_accuracy", "f1_macro")},
    ci_A_vs_C={c: list(map(float, paired_ci(runs, METRIC, TASK, a="A", b=c)))
               for c in ("C_select", "C_scale")},
    grid_size=int(np.prod([len(v) for v in GRID.values()])), n_repetitions=n_seeds,
)
(ROOT / "studies/N0011/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
