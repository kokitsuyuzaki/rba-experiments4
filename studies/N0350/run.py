"""N0350: the three-phase dengue classifier, with the ANOVA variable filter and the choice of model moved
from "every sample" (A, the paper's 1-level cross-validation) to "inside the fold" (B, which is what the
paper's own 2-level cross-validation does).

Conditions (analysis_plan section 2)
  A          the ANOVA filter fitted on all 168 samples and their phases, and the best of 196 candidate
             models read off the very cross-validation that reports the accuracy -- the paper's
             "1-Level Cross-Validation ... used to evaluate multiple models and to select the best model"
  B          the filter refitted inside each outer training set and the model chosen by an inner
             cross-validation of that training set -- the paper's own 2-level arm
  C_anova    filter in the fold, model still chosen on the reporting loop
  C_tuning   filter on all samples, model chosen by inner cross-validation
  K_anova / K_tuning          the mirror conditions, for the interaction term
  A_group / B_group           the same pair with the folds grouped by subject, which the paper's design
                              does not do although 50 subjects contribute 168 longitudinal samples

Metric: accuracy, which is the paper's own word ("classified early acute, late acute and convalescent
phases with an accuracy of 91%").  Partek's "Normalized Correction Rate" averages over the classes, so
balanced accuracy is recorded beside it for every condition and is the closer match to the published
figure; the model selection maximises it, as the paper's does.

Writes results/reproduction/N0350_metrics.tsv and results/predictions/N0350*.tsv.gz.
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
from joblib import Parallel, delayed

from pipeline import CANDIDATES, AnovaSelect, ChoiceClassifier, candidate_names
from rba4 import Pipe, Stage, record, splits
from rba4.core import oof
from sklearn import metrics as SKM
from rba4.metrics import evaluate, summarise

D = Path("/data/rba4/processed/N0350")
TASK = "binary"                       # rba4.metrics.evaluate reads the number of classes from y itself
METRIC = "accuracy"
MODEL = "ANOVA filter + best of KNN(1-25) / nearest centroid / discriminant analysis / linear SVM"
K_GRID = [10, 25, 50, 65, 100, 200, 400]     # the paper names only the 65 of its top model
N_FOLDS = 10
SEEDS = range(20)              # the primary pair, at the plan's full repetition count
SEEDS_STEP = range(5)          # the single-step C and K conditions (plan section 6: COMPUTE)
SEEDS_GROUP = range(5)         # the subject-grouped sensitivity pair
CONDITIONS = {"A": {"anova", "tuning"}, "B": set(),
              "C_anova": {"tuning"}, "C_tuning": {"anova"},
              "K_anova": {"anova"}, "K_tuning": {"tuning"}}
PHASE = {0: "early acute", 1: "late acute", 2: "convalescent"}
PUBLISHED = dict(one_level_normalized_correction_rate=0.91, two_level_normalized_accuracy_estimate=0.88,
                 n_variables_top_model=65, n_samples_statement="all of the data on the HG focus chips",
                 secondary_df_vs_dhf=dict(all_genes=0.86, seven_genes=0.96,
                                          note="different platform (HG-U133 Plus 2.0) and not audited here"))


def load():
    d = np.load(D / "matrix.npz", allow_pickle=True)
    return (d["X"].astype(np.float64), d["y"].astype(int), d["patient"], d["ids"], d["genes"], d["phase"])


def bacc(y, s):
    """Partek's normalized correction rate: the mean of the per-class correction rates."""
    p = np.argmax(np.asarray(s, float), axis=1)
    y = np.asarray(y)
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def pipe():
    return Pipe([Stage("anova", AnovaSelect(k=65), leak="L1")],
                ChoiceClassifier(),
                grid={"anova__k": K_GRID, "est__choice": list(range(len(CANDIDATES)))},
                scorer=bacc, inner=5)


def metric_value(y, score, pred, metric):
    """One metric, computed directly.

    rba4.metrics.evaluate computes a dozen metrics in one call, which is what the recorded tables want and
    exactly wrong inside a bootstrap: two thousand draws times a dozen scikit-learn calls, each with its own
    input validation, dominated this study's wall clock.  The point estimates below still come from
    evaluate, and tests/test_<ID>.py checks that the two agree on the real predictions.

    Raises on a resample that came back with fewer than two classes, which is what the callers catch.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    cls = np.unique(y)
    if len(cls) < 2:
        raise ValueError("one-class resample")
    if metric == "accuracy":
        return float((pred == y).mean())
    if metric == "balanced_accuracy":
        return float(np.mean([(pred[y == c] == c).mean() for c in cls]))
    if metric == "f1_macro":
        v = []
        for c in cls:
            d = int((y == c).sum()) + int((pred == c).sum())
            v.append(2.0 * float(((y == c) & (pred == c)).sum()) / d if d else 0.0)
        return float(np.mean(v))
    if metric == "f1":
        b, h = y == cls[1], pred == cls[1]
        d = int(b.sum()) + int(h.sum())
        return 2.0 * float((b & h).sum()) / d if d else 0.0
    if metric == "auroc":
        s = np.asarray(score, float)
        if s.ndim == 2:
            t = s / np.where(s.sum(1, keepdims=True) > 0, s.sum(1, keepdims=True), 1.0)
            return float(SKM.roc_auc_score(y, t, multi_class="ovr", average="macro"))
        return float(SKM.roc_auc_score((y == cls[1]).astype(int), s))
    raise KeyError(metric)


def paired(runs, metric=METRIC, a="A", b="B", n=1000, seed=0):
    d = {(r["condition"], r["seed"]): r for r in runs}
    seeds = sorted({s for c, s in d if c == a})
    g = np.random.default_rng(seed)

    def aligned(r):
        o = np.argsort(r["index"], kind="stable")
        return r["index"][o], r["y"][o], np.asarray(r["score"], float)[o], r["pred"][o]

    A, B = [aligned(d[a, s]) for s in seeds], [aligned(d[b, s]) for s in seeds]
    for x, z in zip(A, B):
        assert np.array_equal(x[0], z[0]), "A and B evaluate different samples"
    val = lambda R, i: metric_value(R[1][i], R[2][i], R[3][i], metric)
    point = float(np.mean([val(x, slice(None)) - val(z, slice(None)) for x, z in zip(A, B)]))
    bs, drop = [], 0
    for t in range(n):
        j = t % len(seeds)
        i = g.integers(0, len(A[j][0]), len(A[j][0]))
        try:
            bs.append(val(A[j], i) - val(B[j], i))
        except (ValueError, IndexError, KeyError):
            drop += 1
    v = np.array(bs, float)
    return [point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)),
            dict(draws=len(bs), dropped_draws=drop)]


def boot_ci(y, score, pred, metric=METRIC, n=1000, seed=1):
    g = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = g.integers(0, len(y), len(y))
        try:
            v.append(metric_value(y[i], np.asarray(score)[i], np.asarray(pred)[i], metric))
        except (ValueError, IndexError, KeyError):
            continue
    return [float(evaluate(y, score, pred, TASK)[metric]),
            float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def chance(y, n=2000, seed=0):
    g = np.random.default_rng(seed)
    y = np.asarray(y)
    lab, cnt = np.unique(y, return_counts=True)
    p = cnt / cnt.sum()
    draws = [float(np.mean(g.choice(lab, len(y), p=p) == y)) for _ in range(n)]
    return dict(majority_class_accuracy=float(cnt.max() / cnt.sum()),
                stratified_random_accuracy=float(np.mean(draws)),
                stratified_random_95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                balanced_accuracy_chance=float(1 / len(lab)))


if __name__ == "__main__":
    t0 = time.time()
    X, y, patient, ids, genes, phase = load()
    dataset = (f"GSE43777-GPL201 (HG-Focus), n={len(y)} samples from {len(np.unique(patient))} subjects: "
               + ", ".join(f"{int((y == c).sum())} {PHASE[c]}" for c in sorted(set(y))))
    print(dataset, flush=True)
    n_cfg = len(K_GRID) * len(CANDIDATES)

    def one(cond, leaky, seed, groups=None):
        folds = splits(y, "group" if groups is not None else "stratified", N_FOLDS, seed, groups)
        return {**oof(pipe(), X, y, folds, leaky, seed), "condition": cond, "seed": seed}

    # A and B get the plan's twenty repetitions; one repetition of the six conditions costs about an hour
    # and a half of processor time here, so the four single-step conditions get five (plan section 6).
    jobs = ([("A", CONDITIONS["A"], s_) for s_ in SEEDS]
            + [("B", CONDITIONS["B"], s_) for s_ in SEEDS]
            + [(c, CONDITIONS[c], s_) for s_ in SEEDS_STEP for c in CONDITIONS if c not in ("A", "B")])
    runs = Parallel(20)(delayed(one)(c, lk, s_) for c, lk, s_ in jobs)
    print(f"ungrouped conditions done in {time.time() - t0:.0f}s", flush=True)

    gruns = Parallel(10)(delayed(one)(c, lk, s_, patient)
                         for s_ in SEEDS_GROUP
                         for c, lk in (("A_group", CONDITIONS["A"]), ("B_group", CONDITIONS["B"])))
    print(f"grouped conditions done in {time.time() - t0:.0f}s", flush=True)

    t = record("N0350", runs, TASK, dataset=dataset, model=MODEL, ids=ids)
    tg = summarise(gruns, TASK)
    tg.insert(0, "study_id", "N0350")
    tg.insert(1, "dataset", dataset + " [folds grouped by subject]")
    tg.insert(2, "model", MODEL)
    tg["task"] = TASK
    f = ROOT / "results/reproduction/N0350_metrics.tsv"
    pd.concat([pd.read_csv(f, sep="\t"), tg]).to_csv(f, sep="\t", index=False, float_format="%.6g")
    from rba4.metrics import save_predictions
    save_predictions("N0350", gruns, ids, suffix="_grouped")

    allm = pd.concat([t[["condition", "seed", "metric", "value"]],
                      tg[["condition", "seed", "metric", "value"]]])
    by = allm.pivot_table(index="condition", columns="metric", values="value").to_dict("index")
    for c in sorted(by):
        print(f"  {c:10s} acc {by[c]['accuracy']:.4f}  balanced {by[c]['balanced_accuracy']:.4f}  "
              f"f1 {by[c]['f1_macro']:.4f}  auroc {by[c].get('auroc', float('nan')):.4f}", flush=True)

    # which model and how many variables each condition's selection path landed on
    chosen = {}
    for r in runs + gruns:
        ks = [int(p["anova__k"]) for p in r["params"]]
        cs = [candidate_names()[int(p["est__choice"])] for p in r["params"]]
        d = chosen.setdefault(r["condition"], {"k": [], "model": []})
        d["k"] += ks
        d["model"] += cs
    chosen = {c: dict(k_median=float(np.median(v["k"])),
                      k_counts=dict(zip(*(a.tolist() for a in np.unique(v["k"], return_counts=True)))),
                      model_counts=dict(zip(*(a.tolist() for a in np.unique(v["model"], return_counts=True)))))
               for c, v in chosen.items()}

    out = dict(
        n_samples=int(len(y)), n_genes=int(X.shape[1]), n_subjects=int(len(np.unique(patient))),
        n_candidate_models=int(n_cfg), variable_counts=K_GRID, classifiers=candidate_names(),
        published=PUBLISHED, dataset=dataset,
        class_counts={PHASE[c]: int((y == c).sum()) for c in sorted(set(y))},
        metrics_by_condition=by,
        selection_by_condition=chosen,
        n_selected_all_samples=int(np.median([int(p["anova__k"]) for r in runs if r["condition"] == "A"
                                              for p in r["params"]])),
        delta_A_minus_B={m: paired(runs, m) for m in ("accuracy", "balanced_accuracy", "f1_macro")},
        delta_A_minus_C={c: paired([r for r in runs if r["seed"] in set(SEEDS_STEP)], METRIC, a="A", b=c)
                         for c in ("C_anova", "C_tuning")},
        delta_K_minus_B={c: paired([r for r in runs if r["seed"] in set(SEEDS_STEP)], METRIC, a=c, b="B")
                         for c in ("K_anova", "K_tuning")},
        delta_A_minus_B_grouped={m: paired(gruns, m, a="A_group", b="B_group")
                                 for m in ("accuracy", "balanced_accuracy")},
        per_condition_accuracy_ci={c: boot_ci(r["y"], r["score"], r["pred"])
                                   for c, r in {(r["condition"]): r for r in runs + gruns}.items()},
        chance=chance(y),
        seeds=list(SEEDS), seeds_single_step=list(SEEDS_STEP), seeds_group=list(SEEDS_GROUP),
        seeds_reason_code="COMPUTE", n_folds=N_FOLDS,
        seconds=float(time.time() - t0))
    a, b = by["A"][METRIC], by["B"][METRIC]
    out["delta_A_minus_B_accuracy"] = float(a - b)
    out["delta_A_minus_B_balanced_accuracy"] = float(by["A"]["balanced_accuracy"] - by["B"]["balanced_accuracy"])
    out["interaction_accuracy"] = float((a - b) - sum(a - by[f"C_{s}"][METRIC] for s in ("anova", "tuning")))
    (ROOT / "studies/N0350/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("published", "selection_by_condition")},
                     indent=1, default=float))
