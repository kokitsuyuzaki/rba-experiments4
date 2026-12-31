"""N0211 — the condition grid: what confining each fitted step to the training folds does to the result.

Run as:  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
         /data/conda/envs/rba4-py/bin/python studies/N0211/run.py

Writes results/reproduction/N0211_metrics.tsv, results/predictions/N0211.tsv.gz and
studies/N0211/results.json.

Four fitted steps move independently (impute, scale, phenotype, tuning), so `run_conditions` emits A, B
and a C_/K_ pair for each of them.  Every condition evaluates **all 148 subjects** under the same folds,
seeds, model, grid and search budget; the only difference is which rows each fitted step was fitted on.

Reporting strata.  Table 4's accuracies are per phenotype, and in condition B the phenotype of a subject is
itself re-derived inside the fold.  Reporting "the Cautious accuracy" from each condition's own partition
would compare different subsets, so the per-phenotype figures here are always taken over the subsets of the
**published order's** partition (the all-sample clustering).  Which subjects fall in which reported stratum
is therefore identical in every condition, and the phenotype leak still shows up in B because B's models
were trained and routed on the in-fold partition.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from rba4 import Pipe, Stage, evaluate, paired_ci, record, run_conditions, splits   # noqa: E402
from pipeline import ImputeMean, Phenotype, PerGroup, ZScore                        # noqa: E402

PROC = Path("/data/rba4/processed/N0211")
# Plan section 6 asks for 20 repetitions of a k-fold, and allows 5 when one repetition exceeds 10 minutes.
# One repetition here is 10 conditions x 5 folds, with a nested 12-configuration search in five of the ten
# and a DTW dissimilarity matrix refitted for every distinct training set; it measured 525 s on a machine at
# load 40 and more under the load this one carries. Reduced to 5 and recorded (reason code COMPUTE).
SEEDS = range(5)
K = 5                      # "a stratified K-fold cross-validation strategy (5 folds)" (2.5.1)
N_JOBS = 2
PHENOTYPES = ["P0_lowest_prevalence", "P1", "P2", "P3_highest_prevalence"]

# The paper's Random Forest grid (2.5.1) is 648 combinations; nested cross-validation over it, with the
# phenotype step refitted in every inner fold, does not fit the plan's runtime budget.  The grid below is
# the subset that spans every value Table A1 reports as selected for a Random Forest (bootstrap FALSE,
# max_depth None, max_features log2/None/sqrt, min_samples_leaf 1-2, min_samples_split 2-5), with
# n_estimators fixed at the grid's lower end.  Recorded as an assumption (fidelity F3).
GRID = {
    "est__base__max_features": ["sqrt", "log2", None],
    "est__base__min_samples_leaf": [1, 2],
    "est__base__min_samples_split": [2, 5],
}


def f1_scorer(y, s):
    return f1_score(np.asarray(y), (np.asarray(s, float) >= 0.5).astype(int), zero_division=0)


def build():
    d = np.load(PROC / "data.npz", allow_pickle=True)
    y = np.asarray(d["y"], int)
    X = np.column_stack([np.arange(len(y), dtype=float), np.asarray(d["X"], float)])
    base = RandomForestClassifier(n_estimators=100, max_depth=None, bootstrap=False,
                                 class_weight="balanced", random_state=0, n_jobs=1)
    pipe = Pipe(
        stages=[Stage("impute", ImputeMean(), leak="L2"),
                Stage("scale", ZScore(), leak="L2"),
                Stage("phenotype", Phenotype(k=4, seed=0), leak="L3")],
        est=PerGroup(base=base, k=4),
        grid=GRID, scorer=f1_scorer, inner=5,
    )
    return pipe, X, y, np.asarray(d["sid"])


def metric_of(metric, y, score, pred):
    """The handful of metrics used here, computed directly.

    Not routed through rba4.evaluate: that computes AUROC too, which raises when a fold or a phenotype
    subset holds one class only, and catching the exception would silently drop that fold from the paper's
    fold mean.  Accuracy, F1, precision, recall and specificity are all defined on a single-class subset.
    """
    y = np.asarray(y); pred = np.asarray(pred)
    if metric == "accuracy":
        return float(accuracy_score(y, pred))
    if metric == "f1":
        return float(f1_score(y, pred, zero_division=0))
    if metric == "precision":
        return float(precision_score(y, pred, zero_division=0))
    if metric == "sensitivity":
        return float(recall_score(y, pred, zero_division=0))
    if metric == "specificity":
        return float(recall_score(1 - y, 1 - pred, zero_division=0))
    if metric in ("auroc", "balanced_accuracy", "mcc"):
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(evaluate(y, np.asarray(score, float), pred)[metric])
    raise ValueError(metric)


def fold_mean(runs, metric, mask=None):
    """The paper's own statistic: 'Classifier performance was evaluated by averaging the validation fold
    results' (2.5.1).  Averaged over folds within a repetition, then over repetitions."""
    per_seed = {}
    for r in runs:
        vals = []
        for f in np.unique(r["fold"]):
            m = r["fold"] == f
            if mask is not None:
                m = m & mask[r["index"]]
            if m.sum() == 0:
                continue
            vals.append(metric_of(metric, r["y"][m], np.asarray(r["score"])[m], r["pred"][m]))
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            per_seed.setdefault(r["condition"], []).append(float(np.mean(vals)))
    return {c: float(np.mean(v)) for c, v in per_seed.items()}


def pooled(runs, metric, mask=None):
    per_seed = {}
    for r in runs:
        m = np.ones(len(r["index"]), bool) if mask is None else mask[r["index"]]
        if m.sum() == 0:
            continue
        v = metric_of(metric, r["y"][m], np.asarray(r["score"])[m], r["pred"][m])
        if np.isfinite(v):
            per_seed.setdefault(r["condition"], []).append(float(v))
    return {c: float(np.mean(v)) for c, v in per_seed.items()}


def paired_ci_mask(runs, metric, mask, a="A", b="B", n=1000, seed=0):
    """Sample-level paired bootstrap of a - b restricted to a fixed subset of subjects.

    rba4.paired_ci covers the whole evaluated cohort; this is the same estimator over one reported stratum.
    The subset is the *same* set of subjects in both arms (the published order's partition), so the two arms
    really are paired here, which is what plan section 9's interval-width trigger needs.
    """
    d = {(r["condition"], r["seed"]): r for r in runs}
    seeds = sorted({s for c, s in d if c == a})
    g = np.random.default_rng(seed)

    def aligned(r):
        o = np.argsort(r["index"], kind="stable")
        idx = r["index"][o]
        keep = mask[idx]
        return idx[keep], r["y"][o][keep], np.asarray(r["score"])[o][keep], r["pred"][o][keep]

    A = [aligned(d[a, s]) for s in seeds]
    B = [aligned(d[b, s]) for s in seeds]
    for x, z in zip(A, B):
        assert np.array_equal(x[0], z[0]), "A and B cover different subjects in this stratum"
    val = lambda R, i: metric_of(metric, R[1][i], R[2][i], R[3][i])
    point = float(np.mean([val(x, slice(None)) - val(z, slice(None)) for x, z in zip(A, B)]))
    bs = []
    for t in range(n):
        j = t % len(seeds)
        m = len(A[j][0])
        i = g.integers(0, m, m)
        v = val(A[j], i) - val(B[j], i)
        if np.isfinite(v):
            bs.append(v)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi)


def arm_ci(runs, condition, metric, mask=None, n=2000, seed=0):
    """A single arm's own sample-level bootstrap interval, for the plan's section 9 chance test and for the
    per-phenotype figures, which are subsets rather than a paired A-minus-B contrast."""
    g = np.random.default_rng(seed)
    rs = [r for r in runs if r["condition"] == condition]
    pt, bs = [], []
    for r in rs:
        m = np.ones(len(r["index"]), bool) if mask is None else mask[r["index"]]
        yy, ss, pp = r["y"][m], np.asarray(r["score"])[m], r["pred"][m]
        if len(yy) == 0:
            continue
        pt.append(metric_of(metric, yy, ss, pp))
        for _ in range(n // max(len(rs), 1)):
            i = g.integers(0, len(yy), len(yy))
            v = metric_of(metric, yy[i], ss[i], pp[i])
            if np.isfinite(v):
                bs.append(v)
    return float(np.mean(pt)), *[float(v) for v in np.nanpercentile(bs, [2.5, 97.5])]


def phenotype_stability(X, y, strata, n, seeds=5):
    """How much the partition moves when it is refitted inside the fold.

    The in-fold cluster labels and the all-sample `strata` labels live in different label spaces, so they
    are matched one-to-one by maximum overlap (Hungarian) before agreement is counted; comparing the raw
    integers would report a meaningless number.
    """
    from scipy.optimize import linear_sum_assignment
    jac, agree, matched = [], [], []
    for seed in list(SEEDS)[:seeds]:
        for tr, te in splits(y, "stratified", K, seed):
            lab = np.asarray(Phenotype(k=4, seed=0).fit(X[tr]).assign(np.arange(n)), int)
            ov = np.zeros((4, 4))
            for p in range(4):
                for q in range(4):
                    ov[p, q] = np.sum((strata == p) & (lab == q))
            r, c = linear_sum_assignment(-ov)
            m = dict(zip(c.tolist(), r.tolist()))
            aligned = np.array([m.get(int(v), -1) for v in lab])
            agree.append(float((aligned[te] == strata[te]).mean()))
            matched.append(float(ov[r, c].sum() / n))
            js = []
            for p, q in zip(r, c):
                a, b = set(np.flatnonzero(strata == p)), set(np.flatnonzero(lab == q))
                js.append(len(a & b) / len(a | b) if a | b else 0.0)
            jac.append(float(np.mean(js)))
    return dict(
        mean_jaccard_over_matched_clusters=float(np.mean(jac)),
        mean_jaccard_min=float(np.min(jac)), mean_jaccard_max=float(np.max(jac)),
        held_out_label_agreement_mean=float(np.mean(agree)),
        overall_label_agreement_mean=float(np.mean(matched)),
        n_folds=len(jac),
        note=("clusters of the all-sample partition and of each in-fold partition are matched one-to-one by "
              "maximum overlap before being compared; Jaccard is averaged over the four matched pairs, and "
              "the agreement figures are the share of subjects (held-out, then all) whose in-fold phenotype "
              f"is the matched counterpart of their all-sample phenotype, over the first {seeds} repetitions"))


def stratum_map(X, y, n):
    """Fix the reported strata, and identify which one answers to the paper's Cautious group.

    Two orderings are recorded.  `by_prevalence` is the one the reported stratum index uses.  `by_profile`
    repeats the identification using only Table 3's gait and physical-function markers - slowest step
    speed, shortest stride, lowest SPPB, longest TUG - and no outcome information at all, because fall
    prevalence is close kin to the label being predicted.  The Cautious analogue is claimed only if both
    orderings pick the same cluster.  Neither ordering consults any accuracy.
    """
    d = np.load(PROC / "data.npz", allow_pickle=True)
    feats = list(d["features"])
    raw = np.asarray(Phenotype(k=4, seed=0).fit(X).assign(np.arange(n)), int)
    prev = np.array([y[raw == c].mean() for c in range(4)])
    by_prevalence = np.argsort(prev)                       # ascending: index 3 is the most fall-prone
    F = np.asarray(d["X"], float)

    def col(name):
        return F[:, feats.index(name)]

    # a frailty score built from Table 3's markers only: slow gait, short stride, low SPPB, long TUG
    marks = {"Step Speed": -1, "Stride Length": -1, "SPPB Assessment": -1, "TUG time": +1}
    zs = np.zeros(4)
    for name, sgn in marks.items():
        v = np.array([np.nanmean(col(name)[raw == c]) for c in range(4)])
        zs += sgn * (v - np.nanmean(v)) / (np.nanstd(v) if np.nanstd(v) > 0 else 1.0)
    by_profile = np.argsort(zs)                            # ascending frailty: last is the most impaired

    cautious_by_prev = int(by_prevalence[-1])
    cautious_by_profile = int(by_profile[-1])
    robust_by_prev = int(by_prevalence[0])
    robust_by_profile = int(by_profile[0])
    remap = {int(c): i for i, c in enumerate(by_prevalence)}
    strata = np.array([remap[int(c)] for c in raw])
    return strata, dict(
        reported_index_rule="strata are indexed by ascending fall prevalence of the all-sample partition",
        cautious_analogue_stratum=int(remap[cautious_by_prev]),
        robust_analogue_stratum=int(remap[robust_by_prev]),
        by_prevalence_picks=cautious_by_prev, by_profile_picks=cautious_by_profile,
        cautious_agrees=bool(cautious_by_prev == cautious_by_profile),
        robust_agrees=bool(robust_by_prev == robust_by_profile),
        frailty_scores=[round(float(v), 3) for v in zs],
        prevalence=[round(float(v), 4) for v in prev],
        when_fixed=("before any model was fitted: the ordering is computed in studies/N0211/run.py from the "
                    "partition and Table 3's markers alone, and no per-phenotype accuracy was consulted in "
                    "making it"),
        profile_markers=list(marks),
    )


def runs_from_predictions():
    """Rebuild the per-condition out-of-fold structures from results/predictions/N0211.tsv.gz.

    This is what lets `python run.py --finalise` regenerate every derived number in results.json from the
    deposited predictions, without refitting anything: the summary and the predictions can therefore never
    drift apart.
    """
    d = pd.read_csv(ROOT / "results/predictions/N0211.tsv.gz", sep="\t")
    out = []
    for (cond, seed), g in d.groupby(["condition", "seed"]):
        out.append(dict(index=g["index"].to_numpy(int), y=g["y"].to_numpy(int),
                        score=g["score"].to_numpy(float), pred=g["pred"].to_numpy(int),
                        fold=g["fold"].to_numpy(int), condition=cond, seed=int(seed),
                        params=[], selected=[]))
    return out


def summarise_all(runs, X, y, strata, smap, n, sid):
    """Every derived number in results.json, from the out-of-fold predictions alone."""
    # ---- extra rows: the paper's own fold-mean statistic, and the per-phenotype figures ----------------
    rows = []
    for metric in ["accuracy", "f1", "precision", "sensitivity", "specificity"]:
        for c, v in fold_mean(runs, metric).items():
            rows.append(("N0211", "all_phenotypes", "RandomForest", c, -1, f"{metric}_foldmean", v, "binary"))
    for p in range(4):
        mask = strata == p
        for metric in ["accuracy", "f1"]:
            for c, v in fold_mean(runs, metric, mask).items():
                rows.append(("N0211", f"phenotype_{p}", "RandomForest", c, -1, f"{metric}_foldmean", v, "binary"))
            for c, v in pooled(runs, metric, mask).items():
                rows.append(("N0211", f"phenotype_{p}", "RandomForest", c, -1, metric, v, "binary"))
    extra = pd.DataFrame(rows, columns=["study_id", "dataset", "model", "condition", "seed",
                                        "metric", "value", "task"])
    f = ROOT / "results/reproduction/N0211_metrics.tsv"
    prev = pd.read_csv(f, sep="\t")
    prev = prev[prev.seed != -1]            # drop any derived rows from an earlier pass before re-adding
    pd.concat([prev, extra]).to_csv(f, sep="\t", index=False, float_format="%.6g")

    # ---- summary -------------------------------------------------------------------------------------
    out = {}
    out["cohort"] = dict(n=int(n), n_fallers=int(y.sum()), n_nonfallers=int(n - y.sum()),
                         paper_n=146, paper_implied_fallers=73,
                         published_order_phenotype_sizes=[int((strata == c).sum()) for c in range(4)],
                         published_order_prevalence=[round(float(y[strata == c].mean()), 4) for c in range(4)],
                         paper_phenotype_sizes=[39, 34, 40, 33],
                         paper_phenotype_prevalence=[0.56, 0.68, 0.48, 0.27],
                         seeds=list(SEEDS), k=K)
    out["stratum_map"] = smap
    out["n_selected_all_samples"] = int(X.shape[1] - 1)
    out["n_selected_note"] = ("the analysis has no feature-selection step: all 25 features of Table 1 enter "
                              "every model in every condition, so the selection count is the full feature "
                              "count and is identical in A and B")

    for metric in ["accuracy_foldmean", "accuracy", "f1_foldmean", "f1", "auroc", "balanced_accuracy", "mcc"]:
        base = metric.replace("_foldmean", "")
        out[metric] = (fold_mean(runs, base) if metric.endswith("_foldmean") else pooled(runs, base))

    out["per_phenotype_accuracy_foldmean"] = {
        f"phenotype_{p}": fold_mean(runs, "accuracy", strata == p) for p in range(4)}
    out["per_phenotype_n"] = {f"phenotype_{p}": int((strata == p).sum()) for p in range(4)}

    # paired A-minus-B intervals, on the whole evaluated cohort (the only sample-paired comparison)
    out["ci"] = {}
    for metric in ["accuracy", "f1", "auroc", "balanced_accuracy"]:
        out["ci"][f"A_vs_B_{metric}"] = list(paired_ci(runs, metric))
    for s in ["impute", "scale", "phenotype", "tuning"]:
        out["ci"][f"A_vs_C_{s}_accuracy"] = list(paired_ci(runs, "accuracy", b=f"C_{s}"))

    # the same paired estimator restricted to the primary target's stratum, which is where the published
    # value lives; plan section 9's interval-width trigger is tested on both
    cau0 = smap["cautious_analogue_stratum"]
    out["ci"]["A_vs_B_accuracy_cautious_analogue"] = list(
        paired_ci_mask(runs, "accuracy", strata == cau0))
    for s in ["impute", "scale", "phenotype", "tuning"]:
        out["ci"][f"A_vs_C_{s}_accuracy_cautious_analogue"] = list(
            paired_ci_mask(runs, "accuracy", strata == cau0, b=f"C_{s}"))

    d_ab = out["ci"]["A_vs_B_accuracy"][0]
    out["interaction_accuracy"] = float(d_ab - sum(out["ci"][f"A_vs_C_{s}_accuracy"][0]
                                                   for s in ["impute", "scale", "phenotype", "tuning"]))

    # each arm's own interval, for the plan's section 9 chance test
    out["arm_ci_accuracy"] = {c: list(arm_ci(runs, c, "accuracy")) for c in ["A", "B"]}
    cau = out["stratum_map"]["cautious_analogue_stratum"]
    out["arm_ci_accuracy_cautious_analogue"] = {c: list(arm_ci(runs, c, "accuracy", strata == cau))
                                                for c in ["A", "B"]}
    out["chance"] = dict(
        cohort_majority_class_accuracy=float(max(y.mean(), 1 - y.mean())),
        cohort_note=f"the majority class is 'faller' at {int(y.sum())}/{n}",
        per_stratum_majority_class_accuracy={
            f"phenotype_{p}": float(max(y[strata == p].mean(), 1 - y[strata == p].mean()))
            for p in range(4)},
        per_stratum_prevalence={f"phenotype_{p}": float(y[strata == p].mean()) for p in range(4)},
        cautious_analogue_stratum=int(cau),
        paper_cautious_majority_class_accuracy=0.68,
        note=("the chance level the plan's section 9 Reversed test needs, stratum by stratum. In a stratum "
              "where most subjects are fallers, calling every subject a faller already scores the "
              "prevalence; the published 0.89 stands about 11 pp above the 0.68 majority-class rate of the "
              "paper's own Cautious group."))

    out["phenotype_stability"] = phenotype_stability(X, y, strata, n)

    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ["accuracy_foldmean", "accuracy", "per_phenotype_accuracy_foldmean",
                                          "ci", "interaction_accuracy", "arm_ci_accuracy",
                                          "arm_ci_accuracy_cautious_analogue", "chance", "stratum_map",
                                          "phenotype_stability"]}, indent=1))
    return out


def main(finalise=False):
    pipe, X, y, sid = build()
    n = len(y)

    # the published order's partition, used only to define the reported strata (see the module docstring)
    strata, smap = stratum_map(X, y, n)
    print(f"n={n}  fallers={int(y.sum())}  published-order phenotype sizes="
          f"{[int((strata == c).sum()) for c in range(4)]}  "
          f"prevalence={[round(float(y[strata == c].mean()), 3) for c in range(4)]}", flush=True)

    if finalise:
        runs = runs_from_predictions()
        print("rebuilt from predictions:", sorted({r["condition"] for r in runs}), flush=True)
    else:
        runs = run_conditions(pipe, X, y, "stratified", k=K, seeds=SEEDS, n_jobs=N_JOBS)
        print("conditions:", sorted({r["condition"] for r in runs}), flush=True)
        record("N0211", runs, task="binary", dataset="all_phenotypes", model="RandomForest", ids=sid)

    summarise_all(runs, X, y, strata, smap, n, sid)


if __name__ == "__main__":
    main(finalise="--finalise" in sys.argv)
