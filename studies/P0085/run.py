"""Reproduce P0085's internal five-fold cross-validation and move its fitting steps inside the folds.

Conditions (stratified 5-fold, the paper's scheme; seed 42 is the paper's own split):
  A0  the published pipeline exactly: median imputation, ComBat, the top-2000-variance filter and the
      second ComBat on all 774 samples, and the 500 SHAP genes taken once from outer fold 1's training
      partition and reused for folds 2-5
  A   the same, except that the SHAP selection is fitted on all 774 samples and their labels
  B   all five steps fitted on the outer training rows of each fold
  C_x only step x moved inside the fold; K_x only step x left on all samples
Scaling, SMOTE and the ensemble weights were already fitted inside each fold in the released code and are
fitted on the training rows in every condition here.

usage: run.py [seeds] [conditions]   e.g. run.py 42 A0,B      (defaults: all seeds, all conditions)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci, summarise   # noqa: E402
from rba4.steps import Oversample                                                   # noqa: E402
from pipeline import (RANDOM_STATE, SMOTE_K, Impute, ComBatKeep, VarTop, DropBatch, ShapSelect,
                      FixedGenes, HeteroEnsemble, f1_macro_scorer)                  # noqa: E402

D = Path("/data/rba4/processed/P0085")
DATASET = "GSE31210+GSE13213+GSE72094"
SEEDS = [42, 0, 1, 2, 3]          # 5 repetitions: one repetition over all conditions takes far over
                                  # 10 min, so the plan's reduced count is used and recorded
LEAKY = ["impute", "combat1", "vartop", "combat2", "shap"]
FOLD_JOBS, MODEL_JOBS = 5, 6
CLASSES = ["EGFR", "KRAS", "TN"]


def pipe(mode="pareto", shap_stage=None, svm_params=None, n_jobs=MODEL_JOBS):
    sel = shap_stage if shap_stage is not None else Stage("shap", ShapSelect(500, n_jobs=n_jobs), leak="L1")
    return Pipe([Stage("impute", Impute(), leak="L2"),
                 Stage("combat1", ComBatKeep(), leak="L2"),
                 Stage("vartop", VarTop(2000), leak="L2"),
                 Stage("combat2", ComBatKeep(), leak="L2"),
                 Stage("drop", DropBatch()),
                 sel,
                 Stage("scale", StandardScaler()),
                 Stage("smote", Oversample(SMOTE(k_neighbors=SMOTE_K)), kind="resample")],
                HeteroEnsemble(mode=mode, n_jobs=n_jobs, svm_params=svm_params))


def conditions():
    c = {"A": set(LEAKY), "B": set()}
    for s in LEAKY:
        c[f"C_{s}"] = set(LEAKY) - {s}
        c[f"K_{s}"] = {s}
    return c


def fold_mean_f1(r):
    return float(np.mean([f1_score(r["y"][r["fold"] == f], r["pred"][r["fold"] == f],
                                   average="macro", zero_division=0) for f in np.unique(r["fold"])]))


def published_shap_genes(X, meta, y, svm_params, n_jobs=16):
    """The 500 genes of the published pipeline: SHAP on outer fold 1's training partition of the
    all-sample-preprocessed matrix, i.e. exactly what the released script selects once and reuses."""
    M = np.column_stack([pd.Categorical(meta.batch.values).codes.astype(float), X.values])
    M = Impute().fit(M).transform(M)
    M = ComBatKeep().fit(M).transform(M)
    M = VarTop(2000).fit(M).transform(M)
    M = ComBatKeep().fit(M).transform(M)[:, 1:]
    cache = D / "published_shap_idx.npy"
    if cache.exists():
        return np.load(cache), M
    tr0 = splits(y, "stratified", 5, RANDOM_STATE)[0][0]
    sel = ShapSelect(500, random_state=RANDOM_STATE, n_jobs=n_jobs).fit(M[tr0], y[tr0])
    np.save(cache, sel.idx_)
    return sel.idx_, M


def main(seeds=SEEDS, names=None, mode="pareto", append=False):
    X = pd.read_pickle(D / "expr_raw.pkl")
    meta = pd.read_csv(D / "meta.tsv", sep="\t", index_col=0)
    classes, y = np.unique(meta.label.values, return_inverse=True)
    assert list(classes) == CLASSES, classes
    M = np.column_stack([pd.Categorical(meta.batch.values).codes.astype(float), X.values])
    ids = np.array(meta.index)
    svm = json.loads((ROOT / "studies/P0085/svm_params.json").read_text())["params"]

    idx0, _ = published_shap_genes(X, meta, y, svm)
    a0 = pipe(mode, Stage("shap0", FixedGenes(idx0, 2000)), svm)

    conds = {"A0": (a0, {"impute", "combat1", "vartop", "combat2"}), **{
        k: (pipe(mode, svm_params=svm), v) for k, v in conditions().items()}}
    if names:
        conds = {k: v for k, v in conds.items() if k in names}

    runs, timing = [], {}
    for seed in seeds:
        folds = splits(y, "stratified", 5, seed)
        for name, (p, leaky) in conds.items():
            if name == "A0" and seed != RANDOM_STATE:
                continue                                  # A0 is the paper's own split only
            t = time.time()
            r = oof(p, M, y, folds, leaky, seed=seed, nested=False, n_jobs=FOLD_JOBS)
            r.update(condition=name, seed=seed)
            runs.append(r)
            timing[f"{name}|{seed}"] = round(time.time() - t, 1)
            print(f"seed {seed} {name:10s} f1_macro pooled={evaluate(r['y'], r['score'], r['pred'])['f1_macro']:.4f} "
                  f"fold-mean={fold_mean_f1(r):.4f} acc={evaluate(r['y'], r['score'], r['pred'])['accuracy']:.4f} "
                  f"[{timing[f'{name}|{seed}']}s]", flush=True)

    model = {"pareto": "ParetoVoting", "soft": "SoftVoting"}[mode]
    record("P0085", runs, "multiclass", dataset=DATASET, model=model, ids=ids,
           suffix="" if mode == "pareto" else f"_{mode}", append=append)

    t = summarise(runs, "multiclass")
    out = dict(
        dataset=DATASET, model=model, n_samples=len(y), n_genes_in=X.shape[1],
        classes={c: int((y == i).sum()) for i, c in enumerate(classes)},
        seeds=list(seeds), leaky_stages=LEAKY, svm_params=svm, runtime_seconds=timing,
        published=dict(f1_macro_ParetoVoting=0.7364, f1_macro_SoftVoting=0.7350,
                       accuracy_ParetoVoting=0.7365, mcc_ParetoVoting=0.5826,
                       auroc_ParetoVoting=0.8772,
                       leak_free_single_fold_check="F1-macro 0.707 vs 0.726 on fold 2/5, dF1 = -0.019"),
        pooled={c: {m: float(g.value.mean()) for m, g in t[t.condition == c].groupby("metric")}
                for c in t.condition.unique()},
        fold_mean_f1_macro={c: float(np.mean([fold_mean_f1(r) for r in runs if r["condition"] == c]))
                            for c in {r["condition"] for r in runs}},
        fold_mean_f1_macro_per_seed={f"{r['condition']}|{r['seed']}": fold_mean_f1(r) for r in runs},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m, "multiclass")))
                   for m in ("f1_macro", "accuracy", "mcc", "auroc")
                   if {"A", "B"} <= {r["condition"] for r in runs}},
    )
    f = ROOT / f"studies/P0085/results{'' if mode == 'pareto' else '_' + mode}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "fold_mean_f1_macro_per_seed"}, indent=1))


if __name__ == "__main__":
    sd = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 and sys.argv[1] != "-" else SEEDS
    nm = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    md = sys.argv[3] if len(sys.argv) > 3 else "pareto"
    main(sd, nm, md, append=os.environ.get("APPEND") == "1")
