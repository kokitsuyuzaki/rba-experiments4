"""N0431: the PR-dependent-gene sample prediction, with RMA and the per-gene median centring moved from
"every sample of the analysis set" (A, the paper's order) to "the training samples of the fold" (B).

This study isolates unsupervised preprocessing on its own.  Both fitted steps see the expression values and
no sample's class; there is no feature selection (the gene lists are taken from Jacobsen et al. 2005) and no
shrinkage threshold is chosen (it is fixed at zero).  Whatever the two conditions differ by is therefore the
contribution of fitting a normalisation across the evaluation split and nothing else.

Conditions (analysis_plan section 2)
  A0        the paper's own evaluation.  The cross-validation is leave-one-out over the samples of the
            analysis set with no random split in it, so A0 and A are one run.
  A         RMA fitted across every array of the analysis set and each gene centred on its median over
            every sample of that set, then leave-one-out
  B         both refitted on the training arrays of each fold, the held-out array carried into RMA by the
            frozen-probe-affinity extension of studies/N0431/pipeline.py
  C_rma / C_centre, K_rma / K_centre      one step moved at a time

Datasets: the three analysis sets of Table 1 that the deposit reconstructs.  A is the paper's first task
(24 non-malignant FTE versus 13 HGSC), B is FTEn versus FTEb and C is luteal versus follicular FTE.

Feature space: all 54,675 probe sets.  The paper's own lists -- 94 probe sets for PR-A-dependent genes and
118 for PR-B -- are in its Supplementary Tables 2 and 3, which PubMed Central does not hold and which the
publisher serves only to a browser; see notes.md.  Those lists are fixed external references that take no
part in any fit, so substituting the whole array changes what is predicted from, not how the two conditions
differ, but it does mean the published per-class accuracies are not a like-for-like target and the
reproduction is reported as such.

Metric: accuracy, the paper's own ("a high sample prediction accuracy for each list using dataset A").

Writes results/reproduction/N0431_metrics.tsv and results/predictions/N0431*.tsv.gz.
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
from pipeline import MedianCentre, Pam, Rma
from rba4 import Pipe, Stage, record, run_conditions, splits
from sklearn import metrics as SKM
from rba4.metrics import evaluate

D = Path("/data/rba4/processed/N0431")
TASK = "binary"
MODEL = "PAM shrunken centroid, shrinkage threshold 0"
METRIC = "accuracy"
# Table 1, dataset A, the PR-A list: 24/24 non-malignant and 12/13 cancer, i.e. 36 of 37 overall.  The
# other three lists on the same dataset give 35/37 (PR-A ligand dependent) and 36/37 (PR-A ligand
# independent, PR-B).  The overall figures are this audit's arithmetic on the paper's own two fractions.
PUBLISHED = {
    "A": dict(per_class={"non-malignant": "24/24 (100%)", "cancer": "12/13 (92.3%)"},
              specificity=24 / 24, sensitivity=12 / 13, accuracy=36 / 37,
              other_lists={"PR-A LD": 35 / 37, "PR-A LI": 36 / 37, "PR-B": 36 / 37}),
    "B": dict(per_class={"FTEn": "6/12 (50%)", "FTEb": "7/12 (58.3%)"}, accuracy=13 / 24,
              other_lists={"PR-A LD": 16 / 24, "PR-A LI": 7 / 24, "PR-B": 9 / 24}),
    "C": dict(per_class={"luteal": "9/12 (75%)", "follicular": "11/12 (91.7%)"}, accuracy=20 / 24,
              other_lists={"PR-A LD": 20 / 24, "PR-A LI": 19 / 24, "PR-B": 21 / 24}),
}
DATASETS = {
    "A": ("non-malignant FTE versus HGSC (n=37)", lambda t, c: np.ones(len(t), bool),
          lambda t, c: np.where(t == "HGSC", "HGSC", "FTE")),
    "B": ("FTEn versus FTEb (n=24)", lambda t, c: t != "HGSC", lambda t, c: t),
    "C": ("luteal versus follicular FTE (n=24)", lambda t, c: t != "HGSC", lambda t, c: c),
}


def load():
    d = np.load(D / "matrix.npz", allow_pickle=True)
    starts, counts = d["starts"], d["counts"]
    groups = [(np.flatnonzero(counts == c),
               np.stack([np.arange(starts[s], starts[s] + c) for s in np.flatnonzero(counts == c)]))
              for c in np.unique(counts)]
    return d["X"].astype(np.float64), d["tissue"], d["cycle"], d["ids"], d["sets"], groups


def pipe(groups, n_sets):
    return Pipe([Stage("rma", Rma(groups=groups, n_sets=n_sets), leak="L2"),
                 Stage("centre", MedianCentre(), leak="L2")],
                Pam(threshold=0.0))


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


def paired(runs, metric=METRIC, a="A", b="B", n=2000, seed=0):
    """Sample-level paired bootstrap; draws that come back one-class carry no two-class metric."""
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
        except (ValueError, IndexError):
            drop += 1
    v = np.array(bs, float)
    return [point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)),
            dict(draws=len(bs), dropped_one_class_draws=drop)]


def boot_ci(y, score, pred, metric=METRIC, n=2000, seed=1):
    g = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = g.integers(0, len(y), len(y))
        try:
            v.append(metric_value(y[i], np.asarray(score)[i], np.asarray(pred)[i], metric))
        except (ValueError, IndexError):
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
                stratified_random_95=[float(np.percentile(draws, 2.5)),
                                      float(np.percentile(draws, 97.5))])


if __name__ == "__main__":
    t0 = time.time()
    X, tissue, cycle, ids, sets, groups = load()
    n_sets = len(sets)
    out = dict(n_arrays=int(len(ids)), n_probesets=int(n_sets), n_pm_probes=int(X.shape[1]),
               published=PUBLISHED, datasets={})

    # fidelity of the reimplemented RMA against affy's own, on all 37 arrays at once
    V_all = Rma(groups=groups, n_sets=n_sets).fit(X).transform(X)
    aff = pd.read_csv(D / "affy_rma.tsv.gz", sep="\t", index_col=0).loc[sets].to_numpy().T
    dv = V_all - aff
    out["rma_reimplementation_vs_affy"] = dict(
        mean_abs_diff=float(np.abs(dv).mean()), max_abs_diff=float(np.abs(dv).max()),
        pearson=float(np.corrcoef(V_all.ravel(), aff.ravel())[0, 1]),
        n_probesets_over_0p05=int((np.abs(dv).max(0) > 0.05).sum()))
    print("RMA vs affy::rma():", out["rma_reimplementation_vs_affy"], flush=True)

    for tag, (label, rows_of, labels_of) in DATASETS.items():
        keep = np.flatnonzero(rows_of(tissue, cycle))
        Xd, yd, idd = X[keep], labels_of(tissue, cycle)[keep], ids[keep]
        print(f"\n=== dataset {tag}: {label}, {dict(zip(*(a.tolist() for a in np.unique(yd, return_counts=True))))}",
              flush=True)
        runs = run_conditions(pipe(groups, n_sets), Xd, yd, "loo", seeds=[0], n_jobs=6)
        t = record("N0431", runs, TASK, dataset=f"{tag}: {label}", model=MODEL, ids=idd,
                   suffix=f"_{tag}", append=True)
        by = t.pivot_table(index="condition", columns="metric", values="value").to_dict("index")
        for c in sorted(by):
            print(f"  {c:10s} acc {by[c]['accuracy']:.4f}  sens {by[c]['sensitivity']:.3f} "
                  f"spec {by[c]['specificity']:.3f}  auroc {by[c]['auroc']:.3f}", flush=True)
        ci = {m: paired(runs, m) for m in ("accuracy", "balanced_accuracy", "auroc")}
        ds = dict(
            label=label, n=int(len(yd)),
            class_counts=dict(zip(*(a.tolist() for a in np.unique(yd, return_counts=True)))),
            metrics_by_condition=by,
            delta_A_minus_B=ci,
            delta_A_minus_C={c: paired(runs, METRIC, a="A", b=c) for c in ("C_rma", "C_centre")},
            delta_K_minus_B={c: paired(runs, METRIC, a=c, b="B") for c in ("K_rma", "K_centre")},
            per_condition_accuracy_ci={r["condition"]: boot_ci(r["y"], r["score"], r["pred"]) for r in runs},
            chance=chance(yd),
            identical_predictions=
                {f"{a}_vs_{b}": bool(np.array_equal(
                    *[next(np.asarray(r["pred"])[np.argsort(r["index"])] for r in runs if r["condition"] == c)
                      for c in (a, b)]))
                 for a, b in (("A", "C_centre"), ("B", "K_centre"), ("A", "B"))},
        )
        a, b = by["A"][METRIC], by["B"][METRIC]
        ds["delta_A_minus_B_accuracy"] = float(a - b)
        ds["interaction_accuracy"] = float((a - b) - sum(a - by[f"C_{s}"][METRIC] for s in ("rma", "centre")))
        out["datasets"][tag] = ds

    # the brief asks every study to say how many features the all-sample step selected.  Nothing is
    # selected here: the shrinkage threshold is pinned at 0 ("use all the probes under consideration") and
    # the paper's own 94- and 118-probe-set lists are not served anywhere, so the audited feature set is
    # every probe set on the array, identical in A and in B.
    out["n_selected_all_samples"] = int(n_sets)
    out["n_selected_A"] = int(n_sets)
    out["feature_set_note"] = ("all 54,675 probe sets, substituted for the paper's PR-A (94) and PR-B (118) "
                               "lists, which live in Supplementary Tables 2 and 3 and are not served by PMC, "
                               "Europe PMC or the publisher; identical in every condition")
    out["seconds"] = float(time.time() - t0)
    out["cv"] = "leave-one-out, deterministic (plan section 6: one repetition)"
    (ROOT / "studies/N0431/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "published"}, indent=1, default=float))
