"""Reproduce P0085's internal five-fold cross-validation and move its fitting steps inside the folds.

Conditions (stratified 5-fold, the paper's scheme; seed 42 is the paper's own split):
  A0  the published pipeline exactly: median imputation, ComBat, the top-2000-variance filter and the
      second ComBat on all 774 samples, and the 500 SHAP genes taken once from outer fold 1's training
      partition and reused for folds 2-5
  A   the same, except that the SHAP selection is also fitted on all 774 samples and their labels
  B   all of those steps fitted on the outer training rows of each fold
  C_x only step x moved inside the fold; K_x only step x left on all samples
The two ComBat calls of the released code (once over the 16,156 genes before the variance filter, once over
the 2,000 genes after it) are one methodological step applied twice and are moved together, as the group
"combat"; the C and K conditions are therefore over four groups, not five stages.
Scaling, SMOTE and the ParetoVoting weights were already fitted inside each fold in the released code and
are fitted on the training rows in every condition here.

Each (model, condition, seed) result is cached under /data/rba4/processed/P0085/runs/, so the run is
resumable and the summary can be rebuilt without recomputation.

usage: run.py [seeds] [conditions] [mode]
  e.g. run.py 42 A0,A,B pareto      run.py 42,0,1 - soft      run.py - - soft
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
from pipeline import (RANDOM_STATE, SMOTE_K, SVM_PARAMS, Impute, ComBatKeep, VarTop, DropBatch,
                      ShapSelect, FixedGenes, HeteroEnsemble)                       # noqa: E402

D = Path("/data/rba4/processed/P0085")
CACHE = D / "runs"
DATASET = "GSE31210+GSE13213+GSE72094"
SEEDS = [42, 0, 1]
GROUPS = {"impute": ["impute"], "combat": ["combat1", "combat2"], "vartop": ["vartop"], "shap": ["shap"]}
LEAKY = [s for g in GROUPS.values() for s in g]
FOLD_JOBS = int(os.environ.get("FOLD_JOBS", 5))
MODEL_JOBS = int(os.environ.get("MODEL_JOBS", 2))   # 5 folds x 2 threads: the machine is shared
CLASSES = ["EGFR", "KRAS", "TN"]
MODEL_NAME = {"pareto": "ParetoVoting", "soft": "SoftVoting"}
PUBLISHED = dict(f1_macro_ParetoVoting=0.7364, f1_macro_SoftVoting=0.7350, accuracy_ParetoVoting=0.7365,
                 mcc_ParetoVoting=0.5826, auroc_ParetoVoting=0.8772, accuracy_SoftVoting=0.7352,
                 mcc_SoftVoting=0.5805, auroc_SoftVoting=0.8773,
                 leak_free_single_fold_check="F1-macro 0.707 vs 0.726 on fold 2/5, dF1 = -0.019 "
                                             "(Section 2.4); -0.051 without the ComBat part (Section 4)")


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
    for g, members in GROUPS.items():
        c[f"C_{g}"] = set(LEAKY) - set(members)
        c[f"K_{g}"] = set(members)
    return c


LABELS = {"A0": "published: all four steps on 774 samples, the 500 genes from fold 1's training rows",
          "A": "all four steps, the SHAP selection included, on all 774 samples",
          "B": "all four steps inside the fold",
          "C_impute": "only the median imputation inside the fold",
          "C_combat": "only the two ComBat corrections inside the fold",
          "C_vartop": "only the top-2000-variance filter inside the fold",
          "C_shap": "only the SHAP selection inside the fold",
          "K_impute": "only the median imputation on all samples",
          "K_combat": "only the two ComBat corrections on all samples",
          "K_vartop": "only the top-2000-variance filter on all samples",
          "K_shap": "only the SHAP selection on all samples"}


def fold_mean(r, metric="f1_macro"):
    out = []
    for f in np.unique(r["fold"]):
        i = r["fold"] == f
        out.append(evaluate(r["y"][i], np.asarray(r["score"])[i], r["pred"][i], "multiclass")[metric])
    return float(np.mean(out))


def load_data():
    X = pd.read_pickle(D / "expr_raw.pkl")
    meta = pd.read_csv(D / "meta.tsv", sep="\t", index_col=0)
    classes, y = np.unique(meta.label.values, return_inverse=True)
    assert list(classes) == CLASSES, classes
    M = np.column_stack([pd.Categorical(meta.batch.values).codes.astype(float), X.values])
    return X, meta, M, y, classes


def published_genes(M, y, n_jobs=16):
    """The 500 genes of the published pipeline: SHAP on outer fold 1's training partition of the
    all-sample-preprocessed matrix, i.e. exactly what the released script selects once and reuses."""
    cache = D / "published_shap_idx.npy"
    if cache.exists():
        return np.load(cache)
    Z = Impute().fit(M).transform(M)
    Z = ComBatKeep().fit(Z).transform(Z)
    Z = VarTop(2000).fit(Z).transform(Z)
    Z = ComBatKeep().fit(Z).transform(Z)[:, 1:]
    tr0 = splits(y, "stratified", 5, RANDOM_STATE)[0][0]
    idx = ShapSelect(500, random_state=RANDOM_STATE, n_jobs=n_jobs).fit(Z[tr0], y[tr0]).idx_
    np.save(cache, idx)
    return idx


def compute(seeds, names, mode):
    X, meta, M, y, _ = load_data()
    svm = dict(SVM_PARAMS)                 # Table 4; see pipeline.SVM_PARAMS
    idx0 = published_genes(M, y)
    conds = {"A0": (pipe(mode, Stage("shap0", FixedGenes(idx0, 2000)), svm),
                    {"impute", "combat1", "vartop", "combat2"}),
             **{k: (pipe(mode, svm_params=svm), v) for k, v in conditions().items()}}
    CACHE.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        folds = splits(y, "stratified", 5, seed)
        for name in (names or conds):
            if name == "A0" and seed != RANDOM_STATE:
                continue
            f = CACHE / f"{mode}_{name}_{seed}.pkl"
            if f.exists():
                continue
            p, leaky = conds[name]
            t = time.time()
            r = oof(p, M, y, folds, leaky, seed=seed, nested=False, n_jobs=FOLD_JOBS)
            r.update(condition=name, seed=seed, mode=mode, seconds=round(time.time() - t, 1))
            pd.to_pickle(r, f)
            e = evaluate(r["y"], r["score"], r["pred"], "multiclass")
            print(f"{mode} seed {seed} {name:10s} f1_macro pooled={e['f1_macro']:.4f} "
                  f"fold-mean={fold_mean(r):.4f} acc={e['accuracy']:.4f} auroc={e['auroc']:.4f} "
                  f"[{r['seconds']}s]", flush=True)


def summarise_mode(mode):
    runs = [pd.read_pickle(f) for f in sorted(CACHE.glob(f"{mode}_*.pkl"))]
    if not runs:
        return
    _, meta, _, y, classes = load_data()
    # append=True always: the file keys on dataset|model, so writing one mode replaces only its own rows
    record("P0085", runs, "multiclass", dataset=DATASET, model=MODEL_NAME[mode],
           ids=np.array(meta.index), suffix="" if mode == "pareto" else f"_{mode}", append=True)
    t = summarise(runs, "multiclass")
    have = {r["condition"] for r in runs}
    out = dict(
        dataset=DATASET, model=MODEL_NAME[mode], n_samples=len(y), n_genes_in=16156,
        classes={c: int((y == i).sum()) for i, c in enumerate(classes)},
        seeds=sorted({r["seed"] for r in runs}), groups=GROUPS, condition_labels=LABELS,
        svm_params=dict(SVM_PARAMS),
        svm_search_rerun=json.loads((ROOT / "studies/P0085/svm_params.json").read_text()),
        published=PUBLISHED,
        runtime_seconds={f"{r['condition']}|{r['seed']}": r["seconds"] for r in runs},
        pooled={c: {m: round(float(g.value.mean()), 4) for m, g in t[t.condition == c].groupby("metric")}
                for c in sorted(have)},
        fold_mean_f1_macro={c: round(float(np.mean([fold_mean(r) for r in runs if r["condition"] == c])), 4)
                            for c in sorted(have)},
        fold_mean_f1_macro_per_seed={f"{r['condition']}|{r['seed']}": round(fold_mean(r), 4) for r in runs},
        n_seeds_per_condition={c: len([r for r in runs if r["condition"] == c]) for c in sorted(have)},
    )
    sa = {r["seed"] for r in runs if r["condition"] == "A"}
    sb = {r["seed"] for r in runs if r["condition"] == "B"}
    if {"A", "B"} <= have and sa == sb:
        out["ci_A_vs_B"] = {m: [round(v, 5) for v in paired_ci(runs, m, "multiclass")]
                            for m in ("f1_macro", "accuracy", "mcc", "auroc")}
        out["delta_A_minus_B_pp"] = {m: round(100 * (out["pooled"]["A"][m] - out["pooled"]["B"][m]), 2)
                                     for m in out["pooled"]["A"]}
        # per-step differences are taken only over the seeds a condition shares with A (or B): the C and K
        # conditions were run at the paper's own seed alone, so comparing them with a three-seed mean of A
        # would mix a seed effect into the step effect.
        f1 = {(r["condition"], r["seed"]): float(t[(t.condition == r["condition"]) & (t.seed == r["seed"])
                                                   & (t.metric == "f1_macro")].value.iloc[0]) for r in runs}
        def paired_delta(c1, c2):
            s = sorted({s for c, s in f1 if c == c1} & {s for c, s in f1 if c == c2})
            return (round(100 * float(np.mean([f1[c1, k] - f1[c2, k] for k in s])), 2), s) if s else (None, [])
        out["delta_A_minus_B_pp_f1_macro_per_seed"] = {
            str(k): round(100 * (f1["A", k] - f1["B", k]), 2) for k in sorted(sa)}
        out["delta_A_minus_C_pp_f1_macro"] = {g: paired_delta("A", f"C_{g}")[0]
                                              for g in GROUPS if f"C_{g}" in have}
        out["delta_K_minus_B_pp_f1_macro"] = {g: paired_delta(f"K_{g}", "B")[0]
                                              for g in GROUPS if f"K_{g}" in have}
        out["per_step_seeds"] = {f"C_{g}": paired_delta("A", f"C_{g}")[1] for g in GROUPS if f"C_{g}" in have}
        if len(out["delta_A_minus_C_pp_f1_macro"]) == len(GROUPS):
            # the interaction is formed at the one seed the C conditions share with A and B
            s42 = sorted(set.intersection(*[{k for c, k in f1 if c == n}
                                            for n in ["A", "B"] + [f"C_{g}" for g in GROUPS]]))
            ab = round(100 * float(np.mean([f1["A", k] - f1["B", k] for k in s42])), 2)
            out["interaction_pp_f1_macro"] = round(
                ab - sum(out["delta_A_minus_C_pp_f1_macro"].values()), 2)
            out["interaction_seeds"] = s42
            out["delta_A_minus_B_pp_f1_macro_on_interaction_seeds"] = ab
    f = ROOT / f"studies/P0085/results{'' if mode == 'pareto' else '_' + mode}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("fold_mean_f1_macro_per_seed", "runtime_seconds")}, indent=1))


if __name__ == "__main__":
    sd = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 and sys.argv[1] != "-" else SEEDS
    nm = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    md = sys.argv[3] if len(sys.argv) > 3 else "pareto"
    if os.environ.get("SUMMARY_ONLY") != "1":
        compute(sd, nm, md)
    summarise_mode(md)
