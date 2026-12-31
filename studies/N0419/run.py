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
from rba4 import Pipe, Stage, record, run_conditions
from sklearn import metrics as SKM
from rba4.metrics import evaluate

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


def loocv_nb(V, y, cols):
    """Leave-one-out of the naive Bayes alone, on a column set that is the same in every fold.

    Condition A fits RMA and the J5 screen on all twelve arrays, so under A both are fold-independent and
    the only thing the loop refits is the classifier.  Every curve and diagnostic below is that loop.
    """
    n = len(y)
    pred, score = np.empty(n, dtype=object), np.zeros(n)
    for i in range(n):
        tr = np.setdiff1d(np.arange(n), [i])
        e = GaussianNB().fit(V[np.ix_(tr, cols)], y[tr])
        pred[i] = e.predict(V[i:i + 1, cols])[0]
        score[i] = e.predict_proba(V[i:i + 1, cols])[0, list(e.classes_).index(POS)]
    return pred, score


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
    """Sample-level paired bootstrap, as rba4.metrics.paired_ci but tolerant of a one-class resample.

    `rba4.metrics.paired_ci` catches ValueError; with twelve samples a bootstrap draw that contains only
    controls is common and `evaluate` raises IndexError on it (it indexes np.unique(y)[1]).  Those draws
    carry no information about a two-class metric and are dropped here.  Reported to the coordinator as a
    latent defect of the shared library rather than patched, because other studies were running against it.
    """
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
    """One condition on its own, for the plan's Reversed clause (which compares an arm against chance)."""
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
    n_at = {float(t): int((np.abs(s_all) >= t).sum()) for t in GRID}
    print("J5 on all twelve arrays:", n_at, flush=True)

    # Table 2 prints the paper's own signed J5 scores for its 36 genes of interest, which is the only
    # published handle on the J5 statistic itself.  Those 36 are the *overlap* of the gene sets found with
    # and without sample #147, so they are not what a plain |J5| cutoff over the twelve arrays returns and
    # the ranks are not expected to agree; what the comparison establishes is the scale and the sign of the
    # statistic, which is what the reimplementation has to get right.
    t2 = pd.read_csv(Path(__file__).parent / "table2_j5.tsv", sep="\t")
    pos_of = {g: i for i, g in enumerate(sets)}
    assert set(t2.probeset) <= set(pos_of), sorted(set(t2.probeset) - set(pos_of))
    mine = np.array([s_all[pos_of[g]] for g in t2.probeset])
    rank = np.array([int((np.abs(s_all) > abs(s_all[pos_of[g]])).sum()) + 1 for g in t2.probeset])
    table2 = dict(n=len(t2), pearson=float(np.corrcoef(mine, t2.j5)[0, 1]),
                  ratio_median=float(np.median(mine / t2.j5)),
                  sign_agreement=float(np.mean(np.sign(mine) == np.sign(t2.j5))),
                  n_in_my_top_200=int((rank <= 200).sum()), n_in_my_top_36=int((rank <= 36).sum()),
                  my_rank=dict(zip(t2.probeset, rank.tolist())),
                  my_j5=dict(zip(t2.probeset, np.round(mine, 2).tolist())))
    print("Table 2 check:", {k: v for k, v in table2.items() if not isinstance(v, dict)}, flush=True)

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

    ci = {m: paired(runs, m) for m in ("accuracy", "balanced_accuracy", "auroc", "f1")}
    ci_c = {c: paired(runs, METRIC, a="A", b=c) for c in ("C_rma", "C_j5", "C_tuning")}
    ci_k = {c: paired(runs, METRIC, a=c, b="B") for c in ("K_rma", "K_j5", "K_tuning")}

    per_cond = {r["condition"]: boot_ci(r["y"], r["score"], r["pred"]) for r in runs}

    # ---------------- the accuracy-versus-threshold curve of the reporting loop ----------------
    # this is what the paper read its threshold off: one leave-one-out pass per threshold, every step
    # fitted on all twelve arrays
    # Under condition A both fitted steps see all twelve arrays, so neither depends on the fold: the RMA
    # matrix is V and the screen is |J5| >= threshold on s_all, identical in every fold.  What is left
    # inside the loop is the naive Bayes fit, and the curve is therefore an exact leave-one-out of that
    # alone.  (This is the same computation run_conditions does for A, written out so that twelve
    # thresholds do not each refit the all-array RMA twelve times over.)
    curve = []
    for th in GRID:
        cols = np.flatnonzero(np.abs(s_all) >= th)
        yp, sc = loocv_nb(V, y, cols)
        curve.append(dict(threshold=float(th), n_genes_all_samples=n_at[float(th)],
                          **{k: float(v) for k, v in evaluate(y, sc, yp, TASK).items()}))
        print(f"  A curve threshold {th:5.1f} ({n_at[float(th)]:5d} genes): "
              f"accuracy {curve[-1]['accuracy']:.4f}", flush=True)

    # ---------------- the same curve at every gene count, which is what the threshold really fixes ------
    # Under the paper's order of operations the J5 ranking is the same in every fold, so a threshold is
    # exactly a count of top-ranked genes; sweeping the count traces the whole curve the paper read its
    # preferred model off, at a resolution the twelve-value threshold grid cannot reach.
    order = np.argsort(-np.abs(s_all), kind="stable")
    fine = []
    for k in list(range(1, 61)) + [70, 80, 90, 100, 122, 150, 200, 300, 500, 1000]:
        cols = order[:k]
        pr, _ = loocv_nb(V, y, cols)
        fine.append(dict(n_genes=int(k), j5_cutoff=float(abs(s_all[order[k - 1]])),
                         accuracy=float(np.mean(pr == y)),
                         sensitivity=float(np.mean(pr[y == POS] == POS)),
                         specificity=float(np.mean(pr[y != POS] != POS))))
    kbest = max(fine, key=lambda d: d["accuracy"])
    print(f"  finest A curve: maximum accuracy {kbest['accuracy']:.4f} at {kbest['n_genes']} genes "
          f"(|J5| >= {kbest['j5_cutoff']:.2f})", flush=True)

    # ---------------- two diagnostics that are not conditions ----------------
    # (i) the paper's own 36 Table 2 probe sets as a fixed list, scored by leave-one-out.  There is no
    #     honest counterpart: the list was published after seeing every sample, so it cannot be refitted
    #     inside a fold, and it is reported as a diagnostic only.
    cols = np.array([pos_of[g] for g in t2.probeset])
    pr, _ = loocv_nb(V, y, cols)
    table2["loocv_accuracy_on_the_published_36"] = float(np.mean(pr == y))
    # (ii) resubstitution: the same model scored on the samples it was fitted on, at the threshold the
    #      paper names.  It is the one estimate that does reach 1.00 and is reported to say so.
    resub = {}
    for th in (8.0, 12.0, 20.0):
        m = np.abs(s_all) >= th
        e = GaussianNB().fit(V[:, m], y)
        resub[th] = dict(n_genes=int(m.sum()), accuracy=float(np.mean(e.predict(V[:, m]) == y)))
    print("  resubstitution:", resub, flush=True)

    out = dict(
        n_samples=int(len(y)), n_pe=int((y == POS).sum()), n_probesets=int(n_sets),
        n_pm_probes=int(X.shape[1]), published=PUBLISHED,
        rma_reimplementation_vs_affy=rma_check,
        j5_all_samples=dict(max_abs=float(np.abs(s_all).max()), n_at_threshold=n_at,
                            top20=[str(g) for g in sets[np.argsort(-np.abs(s_all))[:20]]]),
        n_selected_all_samples=n_at[8.0],
        n_selected_A=n_at[8.0],
        n_selected_by_condition=nsel,
        threshold_chosen_by_condition=chosen,
        metrics_by_condition=by,
        accuracy_curve_condition_A=curve,
        accuracy_curve_condition_A_by_gene_count=fine,
        best_point_of_the_A_curve=kbest,
        table2_j5_check=table2,
        resubstitution_condition_A=resub,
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
                      if k not in ("published", "accuracy_curve_condition_A", "j5_all_samples",
                                   "accuracy_curve_condition_A_by_gene_count", "table2_j5_check")},
                     indent=1, default=float))
