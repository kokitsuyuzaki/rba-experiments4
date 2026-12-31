"""N0516: the outlier handling, the scaling, SMOTE and the feature-count cutoff moved inside the split.

The reading this study turns on is not a deviation but an attribution. The paper's text and its Figure 5
legend say that SMOTE and the scaling were applied to the whole dataset before the split; the released
`celltype_classification.py` splits first and confines both to the training rows; and the published sample
counts - 970 training cells, 216 real test cells, 485 of each class after SMOTE - are reproduced only by the
code's order, because 162 + 54 is exactly a stratified 25% of the cleaned 647 beta and 214 alpha cells and
647 - 162 = 485 is exactly the training beta count. The version that produced the published numbers is
therefore the released one, and the preprocessing leak the text describes is **not** what the reported 0.86
rests on.

What does remain, at E1 and in the authors' own words, is the feature-count cutoff: "a new training phase
initiated with a restricted number of features and setting different cutoff thresholds ... The model with the
highest performance achieved a ROC_AUC of 0.86 by using the top 116 features out of 151". The authors'
own `data/test_OptimalNumberOfFeatures.xlsx` lists the five cutoffs they compared and the test ROC_AUC of
each: 151 features 0.83, 149 features 0.85, 116 features 0.86, 48 features 0.85, 24 features 0.81. The
reported figure is the maximum of five values measured on the same 216 test cells.

Conditions
  A0            the released code's order, reproduced: split first, LocalOutlierFactor and the mean imputation
                on the training rows with `fit_predict` exactly as released (so the test rows are left
                untreated, which is what the commented-out `# X_test, Y_test = DataTransform(X_test, Y_test)`
                line does), MinMaxScaler and SMOTE on the training rows, the 116-feature cutoff.
  A             every fitted step unconfined: the outlier handling, the scaling, SMOTE and the XGBoost feature
                ranking all on the whole cleaned dataset, and the feature count chosen on the reported
                evaluation. This is the order the TEXT describes and it is reported as the upper bound it is,
                not as the authors' practice.
  B             all four inside the training split, with the feature count chosen by an inner cross-validation
                of the training split.
  C_<step>      A with that one step moved inside the split.
  K_<step>      B with that one step put back on the whole dataset. **K_tuning is the condition that
                represents the authors' practice**: everything fitted inside the split, and only the
                feature-count cutoff chosen on the evaluation that is reported.
  D             the baseline: XGBoost on the 151 features with no outlier handling, no scaling, no SMOTE and
                no feature selection.

Deviations, all fixed before any condition was run and identical in both arms: the Optuna hyperparameter
search is not reproduced - one XGBoost setting is used in every condition, so the comparison is between fit
scopes and not between searches - and the inner cross-validation of condition B uses 3 folds rather than the
paper's 5, to keep one condition inside the hour on a shared machine.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from imblearn.over_sampling import SMOTE                                            # noqa: E402
from joblib import Parallel, delayed                                                # noqa: E402
from sklearn.metrics import roc_auc_score                                           # noqa: E402
from rba4 import Pipe, Stage, evaluate, oof, paired_ci, record, run_conditions, splits   # noqa: E402
from rba4.steps import Oversample                                                   # noqa: E402
from pipeline import MinMax, OutlierImpute, TopKByXGB, xgb                          # noqa: E402

D = Path("/data/rba4/processed/N0516")
RAW = Path("/data/rba4/raw/N0516")
SEEDS = list(range(int(os.environ.get("N0516_SEEDS", 20))))
N_JOBS = int(os.environ.get("N0516_JOBS", 8))
TEST_SIZE = 0.25           # released code: train_test_split(..., test_size=.25, stratify=y, random_state=42)
INNER = 3                  # deviation from the paper's 5; identical in every condition
#: the five cutoffs of the authors' own test_OptimalNumberOfFeatures.xlsx, as feature counts
K_GRID = [151, 149, 116, 48, 24]
PUBLISHED = {"auroc": 0.86, "precision_beta": 0.94, "precision_alpha": 0.75,
             "n_train": 970, "n_test": 216}


def auc(y, s):
    return roc_auc_score(np.asarray(y), np.asarray(s, float))


def cascade(seed, legacy=False):
    return Pipe(stages=[
        Stage("outliers", OutlierImpute(legacy=legacy), leak="L2"),
        Stage("scale", MinMax(), leak="L2"),
        Stage("smote", Oversample(sampler=SMOTE()), kind="resample", leak="L5"),
        Stage("topk", TopKByXGB(k=116, random_state=seed), leak="L1"),
    ], est=xgb(random_state=seed), grid={"topk__k": K_GRID}, scorer=auc, inner=INNER)


def released_order(X, y, tr, te, seed, k=116):
    """The released `celltype_classification.py`, line for line, on one split.

        X_train, X_test, Y_train, Y_test = train_test_split(x, y)     # test_size=.25, stratify=y
        X_train, Y_train = DataTransform(X_train, Y_train)            # LOF per column, then the column mean
        # X_test, Y_test = DataTransform(X_test, Y_test)              # left commented out in the release, so
                                                                      #   the test rows get no outlier handling
        X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
        X_train, Y_train = oversample.fit_resample(X_train, Y_train)  # SMOTE, training rows only
        x = x[xgb_best_features]                                      # the top-k by feature_importances_

    `fit_predict`, which the release uses, has no out-of-sample form, which is why conditions A-D use
    `novelty=True` instead; this function keeps the released call so that A0 is the released computation.
    """
    from sklearn.preprocessing import MinMaxScaler
    Xtr = OutlierImpute(legacy=True).fit(X[tr]).transform(X[tr])
    Xte = X[te].copy()                       # untreated, as the commented-out line leaves it
    s = MinMaxScaler().fit(Xtr)
    Xtr, Xte = s.transform(Xtr), s.transform(Xte)
    Xtr, ytr = Oversample(sampler=SMOTE(), random_state=seed).fit_resample(Xtr, y[tr])
    sel = TopKByXGB(k=k, random_state=seed).fit(Xtr, ytr)
    e = xgb(random_state=seed).fit(sel.transform(Xtr), ytr)
    Z = sel.transform(Xte)
    return e.predict_proba(Z)[:, 1], e.predict(Z), int(len(ytr))


def matches_the_deposited_matrices(X, y, feat):
    """Does `released_order`'s preprocessing reproduce the authors' own deposited design matrices?

    The deposit carries released_X_train.csv (970 rows) and released_X_test.csv (216 rows): the scaled,
    SMOTE-augmented training matrix and the scaled test matrix that the authors actually fed to XGBoost, over
    125 of the 151 features. They are the decisive evidence for the attribution in this study's notes, for a
    reason that needs no reconstruction at all - the training matrix lies exactly in [0, 1] and the test matrix
    runs from -1.5 to 5.1957, which only happens if the scaler was fitted on the training rows and the test
    rows were pushed through it afterwards. Here the reconstruction is checked against them value by value.
    """
    from sklearn.preprocessing import MinMaxScaler
    d = {}
    for part, idx in (("train", None), ("test", None)):
        d[part] = pd.read_csv(RAW / f"released_X_{part}.csv").drop(columns=["Unnamed: 0"])
    j = [feat.index(c) for c in d["train"].columns]
    (tr, te), = splits(y, "holdout", seed=42, test_size=TEST_SIZE)
    Xtr = OutlierImpute(legacy=True).fit(X[tr]).transform(X[tr])
    s = MinMaxScaler().fit(Xtr)
    a, b = s.transform(Xtr)[:, j], d["train"].to_numpy()[: len(tr)]
    c, e = s.transform(X[te])[:, j], d["test"].to_numpy()
    return dict(n_features_deposited=int(d["train"].shape[1]),
                train_rows_compared=int(len(b)), test_rows_compared=int(len(e)),
                max_abs_difference_train=float(np.abs(a - b).max()),
                max_abs_difference_test=float(np.abs(c - e).max()),
                deposited_train_range=[float(b.min()), float(b.max())],
                deposited_test_range=[float(e.min()), float(e.max())],
                note="the deposited train matrix is exactly [0, 1] and the test matrix is not, so the scaler "
                     "was fitted on the training rows alone")


def extra_run(cond, seed, X, y):
    """A0 (the released code's order) and D (the baseline), on the same folds as everything else."""
    (tr, te), = splits(y, "holdout", seed=seed, test_size=TEST_SIZE)
    if cond == "A0":
        score, pred, n_train = released_order(X, y, tr, te, seed)
        return dict(index=te, y=y[te], score=score, pred=pred, fold=np.zeros(len(te), int),
                    params=[{"topk__k": 116}], selected=[None], condition=cond, seed=seed, n_train=n_train)
    r = oof(Pipe(stages=[], est=xgb(random_state=seed)), X, y, [(tr, te)], leaky=set(), seed=seed)
    r.update(condition=cond, seed=seed, n_train=int(len(tr)))
    return r


def main():
    t = pd.read_csv(D / "cells.tsv", sep="\t")
    feat = [c for c in t.columns if c not in ("label", "islet", "date", "cell_number", "cell")]
    meta = t[["islet", "date", "cell_number"]]
    X = t.drop(columns=["label", "islet", "date", "cell_number", "cell"]).to_numpy(float)
    y = t["label"].to_numpy(int)
    ids = (meta["date"].astype(str) + "_" + meta["islet"].astype(str) + "_"
           + meta["cell_number"].astype(str) + "_" + np.where(y == 1, "beta", "alpha")).to_numpy()
    assert len(np.unique(ids)) == len(ids), "the four-field key must identify a row uniquely"
    # The physical cell behind each row, as prepare.pair_ids reconstructs it: 431 cells behind 861 rows,
    # 430 of them imaged once at 2.2 mM and once at 16.7 mM. See prepare.py for the check that it is right.
    cell = t["cell"].to_numpy()
    print("cells x features", X.shape, "beta", int(y.sum()), "alpha", int((1 - y).sum()), flush=True)
    n_te = int(round(len(y) * TEST_SIZE))
    print(f"holdout test size {n_te} (paper: {PUBLISHED['n_test']} real test cells)", flush=True)
    dep = matches_the_deposited_matrices(X, y, feat)
    print("against the authors' own deposited design matrices:", json.dumps(
        {k: v for k, v in dep.items() if k != "note"}), flush=True)

    # Condition A is the paper's processing order, and for this paper that is the order its released code runs,
    # not the one its text describes - section 7 of the instructions asks which version produced the published
    # result and the deposit answers it (see meta.yaml). The released code already confines the outlier step,
    # the scaler and SMOTE to the training split, so the one step of the published pipeline that still sees the
    # reported evaluation is the feature count, chosen as the best of five on the same 216 held-out cells.
    # A is therefore `{"tuning"}` and B is the fully confined arm; this follows the N0110 precedent, where the
    # condition representing the authors' practice is the single-step K condition and the all-steps condition
    # is reported as the upper bound it is.
    #
    # `A_text` is that upper bound: the order the paper's own text and its Figure 5 legend describe, with all
    # four preprocessing steps over every cell. It is a counterfactual - the magnitude of the leak the paper
    # says it committed - and it is never reported as this paper's correction effect. The C_ and K_ conditions
    # decompose `A_text`, not `A`. `K_tuning` is `A` by construction and is kept as a consistency check.
    ALL = {"outliers", "scale", "smote", "topk", "tuning"}
    runs = run_conditions(cascade(0), X, y, "holdout", seeds=SEEDS, test_size=TEST_SIZE, n_jobs=N_JOBS,
                          extra={"A": {"tuning"}, "A_text": ALL})
    extra = Parallel(N_JOBS, verbose=5)(delayed(extra_run)(c, s, X, y)
                                        for c in ("A0", "D") for s in SEEDS)
    runs = list(runs) + list(extra)

    rec = record("N0516", runs, "binary", dataset="human islet single cells, manually cleaned (n=861)",
                 model="XGBoost on the top-k features by embedded importance", ids=ids)
    piv = (rec[rec.metric.isin(["balanced_accuracy", "auroc", "accuracy", "precision",
                                "sensitivity", "specificity", "f1", "mcc"])]
           .pivot_table(index="condition", columns="metric", values="value").round(4))
    print(piv.to_string(), flush=True)

    info = {"n_seeds": len(SEEDS), "test_size": TEST_SIZE, "inner_folds": INNER, "k_grid": K_GRID,
            "published": PUBLISHED,
            "metrics": {c: {m: float(v) for m, v in row.items() if pd.notna(v)} for c, row in piv.iterrows()},
            "n_selected_all_samples": None, "n_selected_A": None,
            "deposited_matrix_check": dep}
    # the feature count each condition ends up using
    chosen = {}
    for r in runs:
        ks = [p.get("topk__k", 116) for p in r["params"]]
        chosen.setdefault(r["condition"], []).extend(ks)
    info["feature_count_chosen"] = {c: {int(k): int(sum(1 for x in v if x == k)) for k in sorted(set(v))}
                                    for c, v in chosen.items()}
    info["n_selected_all_samples"] = int(np.median(chosen["A"]))
    info["n_selected_A"] = int(np.median(chosen["A"]))
    info["n_selected_A_text"] = int(np.median(chosen["A_text"]))
    info["K_tuning_equals_A_check"] = {m: [round(float(info["metrics"]["A"][m]), 6),
                                           round(float(info["metrics"]["K_tuning"][m]), 6)]
                                       for m in ("balanced_accuracy", "auroc")}
    info["n_selected_in_fold"] = int(np.median(chosen["B"]))
    # `evaluate` costs about 55 ms on this shared machine and paired_ci calls it 2,000 times, so the five
    # comparisons the verdict and the report rest on get both metrics and the nine per-step ones get the
    # primary only.
    pairs = ([(a, b, ("balanced_accuracy", "auroc")) for a, b in
              (("A", "B"), ("A_text", "B"), ("A0", "B"), ("A", "D"), ("B", "D"))]
             + [(a, b, ("balanced_accuracy",)) for a, b in
                (("A_text", "C_tuning"), ("A_text", "C_smote"), ("A_text", "C_scale"),
                 ("A_text", "C_outliers"), ("A_text", "C_topk"), ("K_smote", "B"), ("K_scale", "B"),
                 ("K_outliers", "B"), ("K_topk", "B"))])
    for a, b, metrics in pairs:
        for m in metrics:
            try:
                info[f"ci_{a}-{b}:{m}"] = [float(v) for v in paired_ci(runs, m, a=a, b=b)]
            except (KeyError, AssertionError) as e:
                info[f"ci_{a}-{b}:{m}"] = f"not computed: {e}"
    d = info
    # the interaction of the TEXT's order, which is the arm the C_ conditions decompose
    info["interaction_balanced_accuracy_of_A_text"] = float(
        d["ci_A_text-B:balanced_accuracy"][0]
        - sum(d[f"ci_A_text-C_{s}:balanced_accuracy"][0]
              for s in ("outliers", "scale", "smote", "topk", "tuning")))

    # the published split itself: the released random_state=42, and the feature-count scan on it
    from sklearn.metrics import precision_score
    pub = extra_run("A0", 42, X, y)
    info["a0_published_split_random_state_42"] = {
        m: round(float(v), 4) for m, v in evaluate(pub["y"], pub["score"], pub["pred"]).items()}
    info["a0_published_split_random_state_42"]["precision_alpha"] = round(
        float(precision_score(pub["y"], pub["pred"], pos_label=0, zero_division=0)), 4)
    tr = np.setdiff1d(np.arange(len(y)), pub["index"])
    info["a0_published_split_counts"] = dict(
        n_test=int(len(pub["index"])), n_test_beta=int(pub["y"].sum()),
        n_train_real=int(len(tr)), n_train_beta=int(y[tr].sum()),
        n_train_after_smote=int(pub["n_train"]))
    print("A0 on the released random_state=42 split:",
          json.dumps(info["a0_published_split_random_state_42"]), flush=True)
    scan = {}
    for kk in K_GRID:
        (a, b), = splits(y, "holdout", seed=42, test_size=TEST_SIZE)
        sc, pr, _ = released_order(X, y, a, b, 42, k=kk)
        scan[kk] = {m: round(float(v), 4) for m, v in evaluate(y[b], sc, pr).items()
                    if m in ("auroc", "accuracy", "precision", "f1")}
        scan[kk]["precision_alpha"] = round(float(precision_score(y[b], pr, pos_label=0, zero_division=0)), 4)
    info["feature_count_scan_on_the_published_split"] = scan
    info["published_scan_from_the_authors_own_table"] = {151: 0.83, 149: 0.85, 116: 0.86, 48: 0.85, 24: 0.81}
    print("feature-count scan on the released split:", json.dumps(scan), flush=True)

    # Two grouping defects, recorded but not corrected, because neither is what A minus B measures.
    def grouped(groups, k, label):
        out, skipped = [], []
        for a, b in splits(y, "group", k=k, seed=0, groups=groups):
            if len(np.unique(y[b])) < 2 or len(np.unique(y[a])) < 2:
                skipped.append(int(len(b)))
                continue
            p = cascade(0)
            p.grid = {}
            p.stages[3].obj.set_params(k=116)
            r = oof(p, X, y, [(a, b)], leaky=set(), seed=0)
            out.append(evaluate(r["y"], r["score"], r["pred"]))
        info[f"{label}_auroc"] = round(float(np.mean([g["auroc"] for g in out])), 4)
        info[f"{label}_auroc_per_fold"] = [round(float(g["auroc"]), 4) for g in out]
        info[f"{label}_folds_skipped_for_one_class"] = skipped
        print(f"{label} AUROC:", info[f"{label}_auroc"], flush=True)

    # (a) the islet: 861 cells come from 7 islets of 3 donors, and the split ignores both
    grouped(meta["islet"].to_numpy(), 7, "leave_one_islet_out")
    # (b) the repeated measure: each cell is one row at 2 mM and one at 16 mM, and the random split puts a
    #     cell's twin across the train/test line about half the time. Same 25% test fraction, cells kept whole.
    n_rows = np.unique(cell, return_counts=True)[1]
    info["n_physical_cells"] = int(len(n_rows))
    info["n_rows_per_cell"] = {int(c): int(n) for c, n in zip(*np.unique(n_rows, return_counts=True))}
    grouped(cell, 4, "grouped_by_cell_4fold")

    (ROOT / "studies/N0516/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k.startswith("ci_") or k.startswith("interaction_")},
                     indent=1))


if __name__ == "__main__":
    main()
