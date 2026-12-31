"""N0453: the K-means border undersampling whose leftover interior IS the paper's test set.

The leak has two parts and only one of them is additive.

**The additive part.** The border selection is a step fitted on data: the centroids and the average distance
it compares against are estimated from every sample. Whether a *training* sample is kept therefore depends on
held-out samples, and that can be measured on fixed samples in the plan's own terms:

    A   stratified 10-fold cross-validation over all samples; the K-means centroids and the average distance
        are fitted on all of them, the paper's order, and the fold's training rows are then filtered by that
        rule;
    B   the same folds, the same samples, the same classifier and the same seeds, with the centroids and the
        average distance fitted inside the outer training set;
    D   the same folds with no resampling at all - this audit's simple baseline;
    A_smote / B_smote
        the paper's own SMOTE comparator, in the paper's own order ("we first generate data by SMOTE and then
        classify the samples by boosted C5.0 algorithms based on the 10 fold-cross validation sample selection
        method") and with SMOTE confined to the training fold. A second same-sample pair, which is what decides
        whether the paper's ranking claim survives.

**The substitutive part, which no condition of the plan can correct.** The paper does not evaluate by
cross-validation at all: "The remaining samples are used as the testing subset", so the test set is whatever
the clustering left in the interior of its clusters. That set cannot be scored against a corrected arm,
because confining the step to a training fold presupposes the split the step is there to produce. It is
reported as A0 - the paper's own design, reproduced - and the distance between A0 and the honest
cross-validation is reported as what the constructed split is worth, never as A - B.

    A0        the paper's own procedure and its own leftover test set
    A0_refit  the same test samples, with the centroids and the average distance re-estimated on the training
              part alone. It is the only variation the paper's own split admits, and it is reported with the
              reason it is weak: the classifier never sees the clustering except through which samples it
              keeps, so re-estimating the rule means applying it a second time, which shrinks the training set.

Finally, condition D's out-of-fold predictions are scored separately on the samples the clustering calls
interior and on the samples it calls border. That is the direct measurement of what choosing a test set out of
the data buys, in the paper's own metric.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from imblearn.over_sampling import SMOTE                                  # noqa: E402
from joblib import Parallel, delayed                                      # noqa: E402
from rba4 import Pipe, Stage, evaluate, oof, paired_ci, record, splits    # noqa: E402
from rba4.steps import Oversample                                         # noqa: E402
from pipeline import BoostedC50, KMeansBorder                             # noqa: E402

D = Path("/data/rba4/processed/N0453")
SEEDS = list(range(int(os.environ.get("N0453_SEEDS", 20))))
N_JOBS = int(os.environ.get("N0453_JOBS", 8))
TRIALS = 10            # Section 3: "As for boosted C5.0, we use 10 trails for boosting."
K = 10                 # Section 3.3: "utilizing 10 fold-cross validation methods"
#: Section 3.3: "The value of eta is set to 0.25 and 1 in Wbcd and Bcwo datasets."
DATASETS = {"wbcd": dict(eta=0.25, label="Wbcd (UCI Breast Cancer Wisconsin Diagnostic, n=569)",
                         published_mcc=0.956, published_accuracy=0.982),
            "bcwo": dict(eta=1.0, label="Bcwo (UCI Breast Cancer Wisconsin Original, n=683)",
                         published_mcc=0.936, published_accuracy=0.975)}
SMOTE_K = 5


def load(ds):
    t = pd.read_csv(D / f"{ds}.tsv", sep="\t")
    return t.filter(like="f").to_numpy(float), t.label.to_numpy(int), t.id.astype(str).to_numpy()


def fit_c50(X, y, idx_tr, idx_te):
    e = BoostedC50(trials=TRIALS).fit(X[idx_tr], y[idx_tr])
    return e.predict(X[idx_te]), e.predict_proba(X[idx_te])[:, 1]


def own_split(X, y, eta, seed, scope="cluster"):
    """A0 and A0_refit: the paper's own partition, which the clustering itself produces."""
    kb = KMeansBorder(eta=eta, scope=scope, random_state=seed).fit(X)
    b = kb.border(X)
    tr, te = np.flatnonzero(b), np.flatnonzero(~b)
    out = []
    for cond in ("A0", "A0_refit"):
        use = tr
        if cond == "A0_refit":
            k2 = KMeansBorder(eta=eta, scope=scope, random_state=seed).fit(X[tr])
            use = tr[k2.border(X[tr])]
        if len(te) == 0 or len(np.unique(y[use])) < 2 or len(np.unique(y[te])) < 2:
            continue
        pred, prob = fit_c50(X, y, use, te)
        out.append(dict(index=te, y=y[te], score=prob, pred=pred, fold=np.zeros(len(te), int),
                        condition=cond, seed=seed, n_train=int(len(use)), n_train_pos=int(y[use].sum()),
                        n_test=int(len(te)), n_test_pos=int(y[te].sum())))
    return out


def kmeans_cv(X, y, eta, seed, scope="cluster"):
    """A, B and D: the same folds and samples, with only the fit scope of the border rule changed."""
    folds = splits(y, "stratified", K, seed)
    out = []
    for cond in ("A", "B", "D"):
        idx, ys, sc, pr, fo, kept = [], [], [], [], [], []
        for f, (tr, te) in enumerate(folds):
            if cond == "D":
                use = tr
            else:
                kb = KMeansBorder(eta=eta, scope=scope, random_state=seed).fit(X if cond == "A" else X[tr])
                m = kb.border(X[tr])
                use = tr[m] if m.sum() >= 4 and len(np.unique(y[tr[m]])) == 2 else tr
            p, q = fit_c50(X, y, use, te)
            idx.append(te); ys.append(y[te]); sc.append(q); pr.append(p)
            fo.append(np.full(len(te), f)); kept.append(int(len(use)))
        out.append(dict(index=np.concatenate(idx), y=np.concatenate(ys), score=np.concatenate(sc),
                        pred=np.concatenate(pr), fold=np.concatenate(fo), condition=cond, seed=seed,
                        n_train=int(np.median(kept)), n_train_pos=0, n_test=int(len(y)),
                        n_test_pos=int(y.sum())))
    return out


def smote_cv(X, y, seed):
    """A_smote and B_smote: the paper's comparator, before the cross-validation and inside its folds."""
    folds = splits(y, "stratified", K, seed)
    runs = []
    for name, leaky in (("A_smote", {"smote"}), ("B_smote", set())):
        p = Pipe(stages=[Stage("smote", Oversample(sampler=SMOTE(k_neighbors=SMOTE_K)),
                               kind="resample", leak="L5")], est=BoostedC50(trials=TRIALS))
        r = oof(p, X, y, folds, leaky=leaky, seed=seed)
        r.update(condition=name, seed=seed, n_train=0, n_train_pos=0, n_test=int(len(y)),
                 n_test_pos=int(y.sum()))
        runs.append(r)
    return runs


def one(ds, seed):
    X, y, _ = load(ds)
    eta = DATASETS[ds]["eta"]
    return own_split(X, y, eta, seed) + kmeans_cv(X, y, eta, seed) + smote_cv(X, y, seed)


def rule_variants(X, y, eta, seeds):
    """What each reading of the paper's selection rule makes of the partition."""
    rows = []
    for scope in ("cluster", "global"):
        for s in seeds[:5]:
            kb = KMeansBorder(eta=eta, scope=scope, random_state=s).fit(X)
            b = kb.border(X)
            rows.append(dict(scope=scope, seed=int(s), n_train=int(b.sum()), n_train_pos=int(y[b].sum()),
                             n_test=int((~b).sum()), n_test_pos=int(y[~b].sum()),
                             test_positive_fraction=round(float(y[~b].mean()), 4) if (~b).any() else None))
    return rows


def main():
    info = {"datasets": {}, "n_seeds": len(SEEDS), "trials": TRIALS, "k_folds": K}
    jobs = [(ds, s) for ds in DATASETS for s in SEEDS]
    res = Parallel(N_JOBS, verbose=5)(delayed(one)(ds, s) for ds, s in jobs)
    by_ds = {ds: [] for ds in DATASETS}
    for (ds, _), rs in zip(jobs, res):
        by_ds[ds].extend(rs)

    first = True
    for ds, runs in by_ds.items():
        X, y, ids = load(ds)
        rec = record("N0453", runs, "binary", dataset=DATASETS[ds]["label"],
                     model=f"boosted C5.0 ({TRIALS} trials)", ids=ids,
                     suffix="" if first else f"_{ds}", append=not first)
        first = False
        piv = (rec[rec.metric.isin(["mcc", "accuracy", "sensitivity", "specificity", "auroc", "f1"])]
               .pivot_table(index="condition", columns="metric", values="value").round(4))
        print("==", ds, "(paper: MCC", DATASETS[ds]["published_mcc"],
              "accuracy", DATASETS[ds]["published_accuracy"], ")", flush=True)
        print(piv.to_string(), flush=True)

        d = {"eta": DATASETS[ds]["eta"],
             "published_mcc": DATASETS[ds]["published_mcc"],
             "published_accuracy": DATASETS[ds]["published_accuracy"],
             "metrics": {c: {m: float(v) for m, v in row.items() if pd.notna(v)} for c, row in piv.iterrows()},
             "partition": {c: {k: int(np.median([r[k] for r in runs if r["condition"] == c]))
                               for k in ("n_train", "n_train_pos", "n_test", "n_test_pos")}
                           for c in ("A0", "A0_refit")},
             "median_training_rows_kept": {c: int(np.median([r["n_train"] for r in runs if r["condition"] == c]))
                                           for c in ("A", "B", "D")},
             "rule_variants": rule_variants(X, y, DATASETS[ds]["eta"], SEEDS)}
        for a, b in (("A", "B"), ("A", "D"), ("B", "D"), ("A_smote", "B_smote"), ("A0", "A0_refit"),
                     ("B", "B_smote"), ("A", "A_smote")):
            for m in ("mcc", "accuracy"):
                d[f"ci_{a}-{b}:{m}"] = [float(v) for v in paired_ci(runs, m, a=a, b=b)]

        inter = {"interior": [], "border": []}
        for r in runs:
            if r["condition"] != "D":
                continue
            kb = KMeansBorder(eta=DATASETS[ds]["eta"], random_state=r["seed"]).fit(X)
            b = kb.border(X)
            for key, mask in (("interior", ~b), ("border", b)):
                sel = mask[r["index"]]
                if sel.sum() > 3 and len(np.unique(r["y"][sel])) == 2:
                    inter[key].append(evaluate(r["y"][sel], np.asarray(r["score"])[sel], r["pred"][sel]))
        d["honest_model_scored_on"] = {
            k: {m: round(float(np.mean([x[m] for x in v])), 4) for m in ("mcc", "accuracy", "auroc")}
            for k, v in inter.items() if v}
        d["honest_model_scored_on_n_seeds"] = {k: len(v) for k, v in inter.items()}
        info["datasets"][ds] = d

    (ROOT / "studies/N0453/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rule_variants"}
                      for k, v in info["datasets"].items()}, indent=1))


if __name__ == "__main__":
    main()
