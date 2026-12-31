"""N0428: four fitted steps of the CuMiDa leukaemia pipeline moved inside the 10-fold cross-validation.

Two groups of conditions are run on the same 64 samples, the same folds and the same seeds.

  group "fixed"  the cell the abstract reports - SVM-SMOTE with random forests - with the three
                 sample-dependent steps as the leaking stages:
                     minmax (L2), smote (L5), pca (L3)
                 A, B, and C_<step> / K_<step> for each, 20 repetitions (the plan's floor).
  group "grid"   the same pipeline with the choice of oversampler and of ensemble classifier added as a
                 fitted step ("tuning", L6), so that condition A is the *maximum over the 36 cells of
                 Table 4*, which is how the published 100% was obtained. A, B and C_<step> / K_<step> for
                 four steps, 5 repetitions (one repetition exceeds ten minutes; plan section 6).

  D_rf_raw       a random forest on the 22,283 raw probes: no scaling, no oversampling, no PCA.

Interaction, for each group: (A - B) - sum_i (A - C_i), as section 2 of the plan defines it. Per-step effects
are never added.

Metric: accuracy, which is what the abstract reports ("a reporting accuracy of 100%"). Balanced accuracy, the
macro F1, MCC and the macro one-vs-rest AUROC are recorded beside it, and the per-class precision and recall
that Table 4 also gives are in results.json.

Writes results/reproduction/N0428_metrics.tsv and results/predictions/N0428*.tsv.gz.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

# the machine is shared; BLAS threads must be capped before numpy is imported or a 64-sample problem will
# take twenty-five cores and run slower than on two
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore")

from rba4 import Pipe, Stage, record, run_conditions, splits
from rba4.metrics import ROOT as RB, evaluate, paired_ci
from rba4.steps import ProjPCA
from pipeline import ENSEMBLES, PUBLISHED_CELL, SAMPLERS, EnsembleChoice, MinMax, OverSampler, grid

RAW = Path("/data/rba4/raw/N0428/Leukemia_GSE9476.csv")
DATASET = "Leukemia CuMiDa GSE9476 (64 samples, 5 classes, 22283 probes)"
MODEL_FIXED = "SVM-SMOTE + random forests"
MODEL_GRID = "maximum over the 6 oversamplers x 6 ensemble classifiers"
METRIC = "accuracy"
K = 10                      # "a 10-fold cross-validation approach was adopted"
N_PCA = 50                  # "limiting them to only 50 genes"
SEEDS_FIXED = list(range(20))
SEEDS_GRID = list(range(5))
N_JOBS = 8
INNER = 3                   # inner folds for the nested model choice of condition B (see notes.md)
PUBLISHED = {
    "svm_smote+rf": dict(precision=100.00, recall=100.00, f1=100.00, accuracy=100.00),
    "svm_smote+soft_voting": dict(precision=100.00, recall=100.00, f1=100.00, accuracy=100.00),
    "none+rf": dict(precision=78.72, recall=65.62, f1=62.35, accuracy=65.62),
    "none+bagging": dict(precision=79.30, recall=75.00, f1=73.73, accuracy=75.00),
    "none+stacking": dict(precision=95.49, recall=95.31, f1=95.32, accuracy=95.31),
    "table4_max": 100.00,
}


def load():
    d = pd.read_csv(RAW)
    assert d.shape == (64, 22285), d.shape
    y = d["type"].to_numpy()
    X = d.iloc[:, 2:].to_numpy(float)
    ids = d["samples"].astype(str).to_numpy()
    counts = dict(zip(*np.unique(y, return_counts=True)))
    # Table 2: AML 26, Bone_Marrow 10, Bone_Marrow_CD34 8, PB 10, PBSC_CD34 10
    assert counts == {"AML": 26, "Bone_Marrow": 10, "Bone_Marrow_CD34": 8, "PB": 10, "PBSC_CD34": 10}, counts
    return X, y, ids


def pipe(kind, which, with_grid):
    p = Pipe([Stage("minmax", MinMax(), leak="L2"),
              Stage("smote", OverSampler(kind=kind), "resample", leak="L5"),
              Stage("pca", ProjPCA(n_components=N_PCA), leak="L3")],
             EnsembleChoice(which=which))
    if with_grid:
        p.grid = grid()
        p.scorer = lambda y, s: float(np.mean(np.asarray(s).argmax(1) == pd.factorize(y)[0])) if np.ndim(s) > 1 \
            else float(np.mean(np.asarray(s) == y))
        p.inner = INNER
    return p


def accuracy_scorer(y, score):
    """Pooled out-of-fold accuracy, which is the quantity the paper's table maximises.

    `oof` hands the scorer the continuous score, which for these estimators is a class-probability matrix
    (hard voting has none and returns the predicted label). Both shapes are handled.
    """
    s = np.asarray(score)
    cls = np.unique(y)
    if s.ndim == 2 and s.shape[1] == len(cls):
        return float(np.mean(cls[s.argmax(1)] == y))
    return float(np.mean(s == y))


def interaction(by, steps, metric="accuracy"):
    a = by["A"][metric]
    return float((a - by["B"][metric]) - sum(a - by[f"C_{s}"][metric] for s in steps))


if __name__ == "__main__":
    t0 = time.time()
    X, y, ids = load()
    print(f"{X.shape[0]} samples x {X.shape[1]} probes, classes {dict(zip(*np.unique(y, return_counts=True)))}",
          flush=True)

    out = {"published": PUBLISHED, "n_samples": int(len(y)), "n_features": int(X.shape[1]),
           "classes": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
           "k_folds": K, "n_pca": N_PCA, "inner_folds": INNER}

    # ---------------- A0: the whole of Table 4 under the paper's order of operations ----------------
    from rba4.core import oof
    leaky3 = frozenset({"minmax", "smote", "pca"})
    table4 = {}
    folds0 = splits(y, "stratified", K, 0)
    for kind in SAMPLERS:
        for which in ENSEMBLES:
            r = oof(pipe(kind, which, False), X, y, folds0, leaky3, 0)
            m = evaluate(r["y"], r["score"], r["pred"], "binary")
            table4[f"{kind}+{which}"] = {k: round(100 * v, 2) for k, v in m.items()
                                         if k in ("accuracy", "f1_macro", "balanced_accuracy")}
    out["A0_table4_seed0"] = table4
    best = max(table4, key=lambda k: table4[k]["accuracy"])
    out["A0_table4_max"] = dict(cell=best, accuracy=table4[best]["accuracy"])
    out["A0_published_cell"] = table4["+".join(PUBLISHED_CELL)]
    print(f"A0: best cell {best} at {table4[best]['accuracy']}%; the published cell "
          f"{'+'.join(PUBLISHED_CELL)} at {table4['+'.join(PUBLISHED_CELL)]['accuracy']}%  "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------- group "fixed": the published cell, three leaking steps ----------------
    pf = pipe(*PUBLISHED_CELL, False)
    runs_f = run_conditions(pf, X, y, "stratified", k=K, seeds=SEEDS_FIXED, n_jobs=N_JOBS)
    t = record("N0428", runs_f, "binary", dataset=DATASET, model=MODEL_FIXED, ids=ids, suffix="_fixed")
    by_f = t.groupby(["condition", "metric"]).value.mean().unstack()
    print(f"fixed group done in {time.time() - t0:.0f}s\n{by_f[['accuracy']].round(4).to_string()}", flush=True)

    ci_f = {b: list(paired_ci(runs_f, METRIC, "binary", "A", b)) for b in
            ("B", "C_minmax", "C_smote", "C_pca", "K_minmax", "K_smote", "K_pca")}
    out["fixed"] = dict(
        model=MODEL_FIXED, seeds=SEEDS_FIXED,
        metrics_by_condition={c: {m: float(v) for m, v in row.items()} for c, row in by_f.iterrows()},
        ci_A_minus=ci_f,
        delta_A_minus_B=float(by_f.loc["A", METRIC] - by_f.loc["B", METRIC]),
        interaction=interaction({c: dict(row) for c, row in by_f.iterrows()}, ["minmax", "smote", "pca"]))

    # ---------------- group "grid": the model choice added as a fitted step ----------------
    pg = pipe(*PUBLISHED_CELL, True)
    pg.scorer = accuracy_scorer
    runs_g = run_conditions(pg, X, y, "stratified", k=K, seeds=SEEDS_GRID, n_jobs=N_JOBS)
    t2 = record("N0428", runs_g, "binary", dataset=DATASET, model=MODEL_GRID, ids=ids, suffix="_grid",
                append=True)
    by_g = t2.groupby(["condition", "metric"]).value.mean().unstack()
    print(f"grid group done in {time.time() - t0:.0f}s\n{by_g[['accuracy']].round(4).to_string()}", flush=True)

    ci_g = {b: list(paired_ci(runs_g, METRIC, "binary", "A", b)) for b in
            ("B", "C_minmax", "C_smote", "C_pca", "C_tuning", "K_minmax", "K_smote", "K_pca", "K_tuning")}
    chosen = {}
    for r in runs_g:
        for c in r["params"]:
            chosen.setdefault(r["condition"], []).append(f"{c.get('smote__kind', '?')}+{c.get('est__which', '?')}")
    out["grid"] = dict(
        model=MODEL_GRID, seeds=SEEDS_GRID, n_configs=len(SAMPLERS) * len(ENSEMBLES),
        metrics_by_condition={c: {m: float(v) for m, v in row.items()} for c, row in by_g.iterrows()},
        ci_A_minus=ci_g,
        delta_A_minus_B=float(by_g.loc["A", METRIC] - by_g.loc["B", METRIC]),
        interaction=interaction({c: dict(row) for c, row in by_g.iterrows()},
                                ["minmax", "smote", "pca", "tuning"]),
        configurations_chosen={c: dict(zip(*np.unique(v, return_counts=True)[0:1] + (
            np.unique(v, return_counts=True)[1].tolist(),))) for c, v in chosen.items()})

    # ---------------- D: a random forest on the raw probes ----------------
    from sklearn.ensemble import RandomForestClassifier
    dacc = []
    for s in SEEDS_FIXED:
        r = oof(Pipe([], RandomForestClassifier(n_estimators=100, random_state=s)), X, y,
                splits(y, "stratified", K, s), frozenset(), s)
        dacc.append(float(np.mean(r["pred"] == r["y"])))
    out["D_rf_raw_probes"] = dict(accuracy=float(np.mean(dacc)), sd=float(np.std(dacc, ddof=1)))
    print(f"D (random forest on the raw probes): {np.mean(dacc):.4f}", flush=True)

    # how many synthetic rows the oversampler makes, and how often it had to retract to a smaller
    # neighbourhood, under each fit scope
    fb = {}
    for scope, lk in (("all_samples", leaky3), ("in_fold", frozenset())):
        o = OverSampler(kind=PUBLISHED_CELL[0])
        Z = MinMax().fit(X if lk else X[splits(y, "stratified", K, 0)[0][0]]).transform(X)
        tr = splits(y, "stratified", K, 0)[0][0]
        Xr, yr = o.fit_resample(Z if lk else Z[tr], y if lk else y[tr])
        fb[scope] = dict(n_rows_in=int(len(Z) if lk else len(tr)), n_rows_out=int(len(Xr)),
                         fallback=o.fallback_)
    out["oversampler_fit_scope"] = fb
    out["n_selected_all_samples"] = N_PCA     # the PCA keeps 50 components in every condition
    out["seconds"] = float(time.time() - t0)

    (ROOT / "studies/N0428/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("A0_table4_seed0", "published")},
                     indent=1, default=float))
