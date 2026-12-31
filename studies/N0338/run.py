"""N0338: the dyslexia-risk classifier, with the size of the model chosen off the reported
cross-validation (A, the paper's order) or inside each training fold (B).

This study isolates L6 alone.  The recursive feature elimination is already inside the folds -- the authors
say so and say why -- so the only thing left outside is the one number the headline is the maximum over:
how many top-ranked features the reported classifier keeps.

Conditions (analysis_plan section 2)
  A0        the paper's own evaluation: the maximum of the accuracy-versus-feature-count curve measured by
            100 repetitions of a 10-fold stratified cross-validation.  Identical to condition A.
  A         the same, as the plan's leaking arm
  B         the number of features chosen by a 5-fold inner cross-validation of each outer training set
  There is no C or K condition: only one path leaks.

Besides the conditions, this script reports what the plan's queue asked for -- the whole curve rather than
its maximum -- and the paper's own two comparison arms: the same curve with features drawn at random in
each training fold, and the Y-randomised chance curve.

Metric: accuracy, the paper's own ("we achieve a classification accuracy of 96% with balanced levels of
sensitivity and specificity"; "the best classification accuracy observed was 95.6% +/- 4.5%").

Writes results/reproduction/N0338_metrics.tsv and results/predictions/N0338.tsv.gz.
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pipeline import RandomSelect, SvmRfe, rfe_ranking
from rba4 import Pipe, Stage, record, run_conditions, splits
from sklearn import metrics as SKM
from rba4.metrics import evaluate

D = Path("/data/rba4/processed/N0338")
TASK = "binary"
METRIC = "accuracy"
MODEL = "linear SVM with SVM-RFE inside each training fold"
N_FEATURES = 168
N_FOLDS = 10
SEEDS = range(100)            # the paper's own 100 repetitions, above the plan's floor of 20
POS = "LR"                    # sorted classes are ['HR', 'LR']; SVC scores the second
PUBLISHED = dict(best_accuracy=0.956, best_accuracy_sd=0.045, best_n_features=48,
                 sensitivity=0.955, specificity=0.957,
                 random_selection_best=0.953, random_selection_best_n=126,
                 chance_best=0.491, chance_mean_over_sizes=0.493,
                 headline="a classification accuracy of 96% with balanced levels of sensitivity and "
                          "specificity",
                 n_hr=97, n_lr=88, n_features=168)


def load():
    d = np.load(D / "features.npz", allow_pickle=True)
    return d["X"].astype(np.float64), d["y"], d["ids"], d["names"]


def acc_scorer(y, s):
    return float(np.mean((np.asarray(s, float) > 0) == (np.asarray(y) == POS)))


def pipe():
    return Pipe([Stage("scale", StandardScaler(), leak=""),
                 Stage("rfe", SvmRfe(n_features=48), leak="")],
                SVC(kernel="linear"),
                grid={"rfe__n_features": list(range(1, N_FEATURES + 1))},
                scorer=acc_scorer, inner=5)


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
            dict(draws=len(bs), dropped_draws=drop)]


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


# --------------------------------------------------------------------------- the three curves of Fig 3
def one_fold_curves(X, y, tr, te, seed):
    """Predictions at every model size for the three arms the paper plots."""
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    rank = rfe_ranking(Xtr, y[tr])
    g = np.random.default_rng(seed * 1000 + int(tr[0]))
    # Y-randomisation, the paper's own chance arm: "we let half of the subjects in the HR and LR group in
    # the current training fold swap places".  Both halves are drawn from the ORIGINAL labels: drawing the
    # second class's half after the first has already been written back lets flipped subjects flip again,
    # which leaves the labels correlated with the truth and puts the chance curve near 0.63 instead of the
    # published 0.49.
    y0 = y[tr]
    yr = y0.copy()
    cls = np.unique(y0)
    assert len(cls) == 2
    for a, b in ((0, 1), (1, 0)):
        idx = np.flatnonzero(y0 == cls[a])
        yr[g.choice(idx, len(idx) // 2, replace=False)] = cls[b]
    out = {}
    for arm in ("rfe", "random", "chance"):
        P = []
        for k in range(1, X.shape[1] + 1):
            if arm == "rfe":
                cols = rank[:k]
                lab = y[tr]
            elif arm == "random":
                cols = np.flatnonzero(RandomSelect(k, random_state=int(g.integers(1 << 30))).fit(Xtr).mask_)
                lab = y[tr]
            else:
                cols = rank[:k]
                lab = yr
            P.append(SVC(kernel="linear").fit(Xtr[:, cols], lab).predict(Xte[:, cols]))
        out[arm] = np.array(P)
    return te, out


def curves(X, y, reps, n_jobs=16):
    acc = {a: np.zeros(X.shape[1]) for a in ("rfe", "random", "chance")}
    sens = np.zeros(X.shape[1])
    spec = np.zeros(X.shape[1])
    per_rep = {a: [] for a in acc}
    for seed in range(reps):
        folds = splits(y, "stratified", N_FOLDS, seed)
        res = Parallel(n_jobs)(delayed(one_fold_curves)(X, y, tr, te, seed) for tr, te in folds)
        pred = {a: np.empty((X.shape[1], len(y)), dtype=object) for a in acc}
        for te, out in res:
            for a in acc:
                pred[a][:, te] = out[a]
        for a in acc:
            v = (pred[a] == y[None, :]).mean(1)
            acc[a] += v
            per_rep[a].append(v)
        sens += (pred["rfe"][:, y == "HR"] == "HR").mean(1)
        spec += (pred["rfe"][:, y == POS] == POS).mean(1)
    n = reps
    return ({a: acc[a] / n for a in acc}, sens / n, spec / n,
            {a: np.std(np.array(per_rep[a]), axis=0, ddof=1) for a in acc})


if __name__ == "__main__":
    t0 = time.time()
    X, y, ids, names = load()
    dataset = f"figshare 4204824 (n={len(y)}: {int((y == 'HR').sum())} high-risk, {int((y == POS).sum())} low-risk)"
    print(f"{dataset}, {X.shape[1]} features", flush=True)

    # ---------------- the whole curve, which is what the paper reports the maximum of ----------------
    acc, sens, spec, sd = curves(X, y, reps=len(SEEDS))
    k_best = int(np.argmax(acc["rfe"])) + 1
    k_best_rand = int(np.argmax(acc["random"])) + 1
    print(f"curves done in {time.time() - t0:.0f}s: SVM-RFE max {acc['rfe'].max():.4f} at {k_best} features, "
          f"random max {acc['random'].max():.4f} at {k_best_rand}, chance mean {acc['chance'].mean():.4f}",
          flush=True)

    # ---------------- A and B ----------------
    runs = run_conditions(pipe(), X, y, "stratified", k=N_FOLDS, seeds=SEEDS, n_jobs=16)
    print(f"conditions done in {time.time() - t0:.0f}s", flush=True)
    t = record("N0338", runs, TASK, dataset=dataset, model=MODEL, ids=ids)
    by = t.pivot_table(index="condition", columns="metric", values="value").to_dict("index")
    for c in sorted(by):
        print(f"  {c:3s} acc {by[c]['accuracy']:.4f}  sens {by[c]['sensitivity']:.3f} "
              f"spec {by[c]['specificity']:.3f}  auroc {by[c]['auroc']:.3f}", flush=True)

    chosen = {}
    for r in runs:
        chosen.setdefault(r["condition"], []).extend(int(p["rfe__n_features"]) for p in r["params"])
    chosen = {c: dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                      q3=float(np.percentile(v, 75)), min=int(min(v)), max=int(max(v)),
                      n=len(v)) for c, v in chosen.items()}

    out = dict(
        n_samples=int(len(y)), n_features=int(X.shape[1]), published=PUBLISHED, dataset=dataset,
        class_counts=dict(zip(*(a.tolist() for a in np.unique(y, return_counts=True)))),
        accuracy_curve=[dict(n_features=int(k + 1), svm_rfe=float(acc["rfe"][k]),
                             svm_rfe_sd=float(sd["rfe"][k]), random_selection=float(acc["random"][k]),
                             y_randomised=float(acc["chance"][k]), sensitivity=float(sens[k]),
                             specificity=float(spec[k]))
                        for k in range(X.shape[1])],
        curve_summary=dict(
            svm_rfe_max=float(acc["rfe"].max()), svm_rfe_argmax=k_best,
            svm_rfe_sd_at_max=float(sd["rfe"][k_best - 1]),
            sensitivity_at_max=float(sens[k_best - 1]), specificity_at_max=float(spec[k_best - 1]),
            svm_rfe_mean_over_sizes=float(acc["rfe"].mean()),
            svm_rfe_at_168=float(acc["rfe"][-1]),
            random_max=float(acc["random"].max()), random_argmax=k_best_rand,
            y_randomised_max=float(acc["chance"].max()),
            y_randomised_mean_over_sizes=float(acc["chance"].mean()),
            n_sizes_within_1pp_of_max=int((acc["rfe"] >= acc["rfe"].max() - 0.01).sum()),
            n_sizes_within_2pp_of_max=int((acc["rfe"] >= acc["rfe"].max() - 0.02).sum())),
        n_selected_all_samples=None,
        n_selected_A=k_best,
        metrics_by_condition=by,
        features_chosen_by_condition=chosen,
        delta_A_minus_B={m: paired(runs, m) for m in ("accuracy", "balanced_accuracy", "auroc", "f1")},
        per_condition_accuracy_ci={r["condition"]: boot_ci(r["y"], r["score"], r["pred"])
                                   for r in runs if r["seed"] == 0},
        chance=dict(majority_class_accuracy=float(max((y == "HR").mean(), (y == POS).mean())),
                    y_randomisation_mean=float(acc["chance"].mean())),
        seeds=len(SEEDS), n_folds=N_FOLDS,
        feature_names=[str(n) for n in names],
        seconds=float(time.time() - t0))
    a, b = by["A"][METRIC], by["B"][METRIC]
    out["delta_A_minus_B_accuracy"] = float(a - b)
    (ROOT / "studies/N0338/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("published", "accuracy_curve", "feature_names")}, indent=1, default=float))
