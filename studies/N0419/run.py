"""N0419: the preeclampsia CVS prediction, with RMA, the J5 screen and the gene-count threshold moved
from "all twelve arrays" (A, the paper's order) to "the eleven arrays of the training set" (B).

Conditions (analysis_plan section 2)
  A0        the paper's own evaluation.  The paper's cross-validation is leave-one-out over all twelve
            arrays and there is no random split in it, so A0 and A are the same run; the published 1.00 is
            compared against it.
  A         RMA on all twelve arrays, the J5 screen on all twelve samples and their labels, and the J5
            threshold chosen by the lowest leave-one-out error of the very loop that reports the accuracy
  B         all three inside the fold: RMA fitted on the eleven training arrays and the held-out array
            carried in by the frozen-probe-affinity extension, the J5 screen on the eleven training
            samples, and the threshold chosen by an inner cross-validation of those eleven
  C_rma / C_j5 / C_tuning      one step moved into the fold at a time
  K_rma / K_j5 / K_tuning      only that step left on all twelve

Metric: accuracy, which is the paper's own ("The modeling that included #147 exhibited perfect accuracy,
equaling sensitivity and specificity (SN=SP=ACC=1.0)").  Sensitivity, specificity, AUROC and the rest are
recorded for every condition alongside it.

Writes results/reproduction/N0419_metrics.tsv and results/predictions/N0419.tsv.gz.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore")
from sklearn.naive_bayes import GaussianNB

from pipeline import J5Select, Rma, j5_scores
from rba4 import Pipe, Stage, record, run_conditions, splits
from rba4.core import oof
from rba4.metrics import evaluate, paired_ci

D = Path("/data/rba4/processed/N0419")
TASK = "binary"
MODEL = "Gaussian naive Bayes"
METRIC = "accuracy"
POS = "PE"
# descending, so that a tie between thresholds is broken towards the highest one, which is the paper's
# rule: "The models with lowest achieved classification error (ACE) found at the highest threshold
# (smallest number of genes) were preferred."
GRID = [20.0, 15.0, 12.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]
PUBLISHED = dict(accuracy_with_147=1.0, sensitivity_with_147=1.0, specificity_with_147=1.0,
                 accuracy_without_147=0.90, j5_threshold_without_147=8, n_genes_of_interest=36,
                 n_pe=4, n_control=8, n_probesets_stated=53613)


def load():
    d = np.load(D / "matrix.npz", allow_pickle=True)
    X = d["X"].astype(np.float64)
    starts, counts = d["starts"], d["counts"]
    groups = [(np.flatnonzero(counts == c),
               np.stack([np.arange(starts[s], starts[s] + c) for s in np.flatnonzero(counts == c)]))
              for c in np.unique(counts)]
    return X, d["y"], d["ids"], d["sets"], groups


def acc_scorer(y, s):
    """Accuracy from P(PE); GaussianNB's own prediction is the same threshold at 0.5."""
    return float(np.mean((np.asarray(s, float) > 0.5) == (np.asarray(y) == POS)))


def pipe(groups, n_sets):
    return Pipe([Stage("rma", Rma(groups=groups, n_sets=n_sets), leak="L2"),
                 Stage("j5", J5Select(threshold=8.0), leak="L1")],
                GaussianNB(), grid={"j5__threshold": GRID}, scorer=acc_scorer, inner=5)


def chance(y, n=2000, seed=0):
    g = np.random.default_rng(seed)
    y = np.asarray(y)
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / cnt.sum()
    maj = float(cnt.max() / cnt.sum())
    draws = [float(np.mean(g.choice(np.unique(y), len(y), p=p) == y)) for _ in range(n)]
    return dict(majority_class_accuracy=maj, stratified_random_accuracy=float(np.mean(draws)),
                stratified_random_95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))])


def boot_ci(y, score, pred, metric=METRIC, n=2000, seed=1):
    """One condition on its own, for the plan's Reversed clause (which compares an arm against chance)."""
    g = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = g.integers(0, len(y), len(y))
        try:
            v.append(evaluate(y[i], np.asarray(score)[i], np.asarray(pred)[i], TASK)[metric])
        except ValueError:
            continue
    return [float(evaluate(y, score, pred, TASK)[metric]),
            float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


if __name__ == "__main__":
    t0 = time.time()
    X, y, ids, sets, groups = load()
    n_sets = len(sets)
    dataset = f"GSE12767 (n={len(y)}: {int((y == POS).sum())} preeclampsia, {int((y != POS).sum())} control)"
    print(f"{X.shape[0]} arrays x {X.shape[1]} PM probes -> {n_sets} probe sets", flush=True)

    # ---------------- the all-sample cascade, as the paper ran it ----------------
    rma_all = Rma(groups=groups, n_sets=n_sets).fit(X)
    V = rma_all.transform(X)
    s_all = j5_scores(V, y)
    n_at = {float(t): int((s_all >= t).sum()) for t in GRID}
    print("J5 on all twelve arrays:", n_at, flush=True)

    # fidelity of the reimplemented RMA against affy's own
    aff = pd.read_csv(D / "affy_rma.tsv.gz", sep="\t", index_col=0).loc[sets].to_numpy().T
    dv = V - aff
    rma_check = dict(mean_abs_diff=float(np.abs(dv).mean()), max_abs_diff=float(np.abs(dv).max()),
                     pearson=float(np.corrcoef(V.ravel(), aff.ravel())[0, 1]),
                     n_probesets_over_0p05=int((np.abs(dv).max(0) > 0.05).sum()))
    print("RMA vs affy::rma():", rma_check, flush=True)

    # ---------------- A, B, C, K ----------------
    runs = run_conditions(pipe(groups, n_sets), X, y, "loo", seeds=[0], n_jobs=8)
    print(f"conditions done in {time.time() - t0:.0f}s", flush=True)
    t = record("N0419", runs, TASK, dataset=dataset, model=MODEL, ids=ids)

    by = t.pivot_table(index="condition", columns="metric", values="value").to_dict("index")
    for c in sorted(by):
        print(f"  {c:10s} acc {by[c]['accuracy']:.4f}  sens {by[c]['sensitivity']:.3f} "
              f"spec {by[c]['specificity']:.3f}  auroc {by[c]['auroc']:.3f}", flush=True)

    # how many genes each condition's screen kept, and which threshold its L6 path chose
    nsel, chosen = {}, {}
    for r in runs:
        v = [len(x) for x in r["selected"] if x is not None]
        if v:
            nsel[r["condition"]] = dict(median=float(np.median(v)), min=int(min(v)), max=int(max(v)))
        chosen[r["condition"]] = sorted({float(p["j5__threshold"]) for p in r["params"]})

    ci = {m: list(paired_ci(runs, m, TASK, n=2000)) for m in ("accuracy", "balanced_accuracy", "auroc", "f1")}
    ci_c = {c: list(paired_ci(runs, METRIC, TASK, a="A", b=c, n=2000))
            for c in ("C_rma", "C_j5", "C_tuning")}
    ci_k = {c: list(paired_ci(runs, METRIC, TASK, a=c, b="B", n=2000))
            for c in ("K_rma", "K_j5", "K_tuning")}

    per_cond = {r["condition"]: boot_ci(r["y"], r["score"], r["pred"]) for r in runs}

    # ---------------- the accuracy-versus-threshold curve of the reporting loop ----------------
    # this is what the paper read its threshold off: one leave-one-out pass per threshold, every step
    # fitted on all twelve arrays
    folds = splits(y, "loo")
    curve = []
    for th in GRID:
        p = pipe(groups, n_sets)
        p.grid = {}
        p.stages[1].obj.threshold = th
        r = oof(p, X, y, folds, leaky={"rma", "j5"}, seed=0, nested=False, n_jobs=8)
        curve.append(dict(threshold=float(th), n_genes_all_samples=n_at[float(th)],
                          **{k: float(v) for k, v in evaluate(r["y"], r["score"], r["pred"], TASK).items()}))
        print(f"  A curve threshold {th:5.1f} ({n_at[float(th)]:5d} genes): "
              f"accuracy {curve[-1]['accuracy']:.4f}", flush=True)

    out = dict(
        n_samples=int(len(y)), n_pe=int((y == POS).sum()), n_probesets=int(n_sets),
        n_pm_probes=int(X.shape[1]), published=PUBLISHED,
        rma_reimplementation_vs_affy=rma_check,
        j5_all_samples=dict(max=float(s_all.max()), n_at_threshold=n_at,
                            top20=[str(g) for g in sets[np.argsort(-s_all)[:20]]]),
        n_selected_all_samples=n_at[8.0],
        n_selected_A=n_at[8.0],
        n_selected_by_condition=nsel,
        threshold_chosen_by_condition=chosen,
        metrics_by_condition=by,
        accuracy_curve_condition_A=curve,
        delta_A_minus_B={m: v for m, v in ci.items()},
        delta_A_minus_C=ci_c, delta_K_minus_B=ci_k,
        per_condition_accuracy_ci=per_cond,
        chance=chance(y),
        array_mean_correlation={str(g): float((np.corrcoef(V).sum(1)[i] - 1) / (len(y) - 1))
                                for i, g in enumerate(ids)},
        seeds=[0], cv="leave-one-out, deterministic (plan section 6: one repetition)",
        seconds=float(time.time() - t0))
    a, b = by["A"][METRIC], by["B"][METRIC]
    out["delta_A_minus_B_accuracy"] = float(a - b)
    out["interaction_accuracy"] = float((a - b) - sum(a - by[f"C_{s}"][METRIC] for s in ("rma", "j5", "tuning")))
    (ROOT / "studies/N0419/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("published", "accuracy_curve_condition_A", "j5_all_samples")},
                     indent=1, default=float))
