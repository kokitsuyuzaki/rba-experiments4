"""N0266 - conditions A/B/C/K for the keratoconus diagnostic model, plus the A0 reproduction.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
        /data/conda/envs/rba4-py/bin/python studies/N0266/run.py

Writes results/reproduction/N0266_metrics.tsv, results/predictions/N0266.tsv.gz and
studies/N0266/results.json.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

# One BLAS thread per worker: the two joblib workers below are the whole process budget for
# this study, and the machine is shared with the other studies of this audit.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rba4.core import Pipe, Stage, oof, splits, transform_fold                        # noqa: E402
from rba4.metrics import ROOT, evaluate, paired_ci, record                          # noqa: E402
from rba4.steps import ComBat                                                       # noqa: E402
from pipeline import DegPool, Screen, kegg_pool_mask, svm_estimator                 # noqa: E402

PROC = Path("/data/rba4/processed/N0266")
CKPT = PROC / "ckpt"
CKPT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
PUBLISHED = 0.9339          # section 3.5, RFE cross-validation accuracy at 19 features
PUBLISHED_K = 19
K_GRID = [15, 19, 30, 50]
SEEDS = range(3)            # plan section 6: reduced from 20, see notes.md (COMPUTE)
K_FOLDS = 5
N_JOBS = 2


# --------------------------------------------------------------------------- the pipeline
def build(pool, labelled=False):
    stages = [
        Stage("combat", ComBat(n_cov=1 if labelled else 0), leak="L2"),
        Stage("deg", DegPool(pool=pool), leak="L1"),
        Stage("screen", Screen(k=PUBLISHED_K), leak="L1"),
        Stage("scale", StandardScaler(), leak="L2"),
    ]
    return Pipe(
        stages=stages,
        est=svm_estimator(),
        grid={"screen__k": K_GRID},
        scorer=lambda y, s: accuracy_score(y, (np.asarray(s) > 0).astype(int)),
        inner=3,
    )


def design(X, batch, y, labelled):
    return np.c_[batch, y, X] if labelled else np.c_[batch, X]


def ci_cached(runs, metric, dataset, a, b, n):
    """paired_ci, memoised on disk: the bootstrap is the slowest part of the assembly and this
    machine does not reliably let a long process finish, so intervals accumulate across runs."""
    f = CKPT / f"ci_{dataset}_{a}_vs_{b}_{metric}_{n}.json"
    if f.exists():
        return json.loads(f.read_text())
    try:
        v = [float(x) for x in paired_ci(runs, metric, "binary", a=a, b=b, n=n)]
    except Exception as e:                                   # noqa: BLE001
        v = str(e)
    f.write_text(json.dumps(v))
    return v


def conditions(pipe):
    """The same condition grid rba4.run_conditions builds, named so it can be checkpointed."""
    names = [s.name for s in pipe.stages if s.leak] + (["tuning"] if pipe.grid else [])
    conds = {"A": set(names), "B": set()}
    for n in names:
        conds[f"C_{n}"] = set(names) - {n}
        conds[f"K_{n}"] = {n}
    return conds


# --------------------------------------------------------------------------- A0
def rfe_curve(Z, y, pool, cv, rank_on_all, sizes=None):
    """The paper's RFE accuracy curve over subset sizes (section 3.5, Figure 7(a)).

    rank_on_all=True  -> genes ranked once on all 76 samples, then cross-validated: the reading
                         that matches "taking the combined dataset samples as the training set".
    rank_on_all=False -> caret's own default, the ranking refitted inside every resample.
    """
    out = {}
    sizes = sizes or [2, 4, 6, 8, 10, 12, 15, 19, 25, 30, 40, 50, 80]
    dp_all = DegPool(pool=pool).fit(Z, y)
    Zd_all = dp_all.transform(Z)
    for s in sizes:
        if rank_on_all:
            sc = Screen(k=s).fit(Zd_all, y)
            Zs = StandardScaler().fit_transform(sc.transform(Zd_all))
            yh = np.empty(len(y), int)
            for tr, te in cv:
                yh[te] = svm_estimator().fit(Zs[tr], y[tr]).predict(Zs[te])
            print(f"    size {s}: {accuracy_score(y, yh):.4f}", flush=True)
        else:
            print(f"    size {s} (ranking refitted per resample) ...", flush=True)
            yh = np.empty(len(y), int)
            for tr, te in cv:
                dp = DegPool(pool=pool).fit(Z[tr], y[tr])
                A, B = dp.transform(Z[tr]), dp.transform(Z[te])
                sc = Screen(k=s).fit(A, y[tr])
                st = StandardScaler().fit(sc.transform(A))
                yh[te] = svm_estimator().fit(
                    st.transform(sc.transform(A)), y[tr]).predict(st.transform(sc.transform(B)))
        out[s] = float(accuracy_score(y, yh))
    best = max(out, key=out.get)
    return {"curve": out, "best_k": int(best), "best_accuracy": out[best],
            "accuracy_at_published_k": out[PUBLISHED_K],
            "n_deg_all_samples": int(dp_all.n_deg_),
            "n_pool_after_deg": int(dp_all.mask_.sum())}


# --------------------------------------------------------------------------- selection stats
def selection_stats(pipe, X, y, folds, leaky, seed):
    """Genes the `screen` stage keeps, per fold, as indices into the original gene list."""
    sel = []
    for tr, te in folds:
        _, _, _, fitted = transform_fold(pipe, X, y, tr, te, frozenset(leaky), seed)
        f = dict(fitted)
        idx = np.flatnonzero(f["deg"].get_support())[f["screen"].get_support()]
        sel.append(set(idx.tolist()))
    return sel


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else float("nan")


# --------------------------------------------------------------------------- main
def main():
    d = np.load(PROC / "merged.npz", allow_pickle=True)
    X, y, batch, genes = d["X"], d["y"].astype(int), d["batch"], d["genes"]
    samples = d["samples"]
    pool = kegg_pool_mask(genes, PROC / "kegg_pool.txt")
    res = {"published": {"accuracy": PUBLISHED, "k": PUBLISHED_K,
                         "source": "section 3.5: 'the number of factors with the highest accuracy "
                                   "is 19, and the accuracy is 0.9339'"},
           "n_samples": int(X.shape[0]), "n_KC": int(y.sum()), "n_Ctrl": int((y == 0).sum()),
           "n_genes": int(X.shape[1]), "n_pathway_pool": int(pool.sum()),
           "k_grid": K_GRID, "n_seeds": len(list(SEEDS)), "k_folds": K_FOLDS}

    # ---- A0: the published quantity, on all 76 samples, under the authors' order.
    # Cached: it is deterministic and costs more than the whole condition grid.
    Z = ComBat(n_cov=0).fit(np.c_[batch, X]).transform(np.c_[batch, X])
    cache = HERE / "a0.json"
    if cache.exists():
        res["A0"] = json.loads(cache.read_text())
        print("A0 read from cache", flush=True)
    else:
        loo = list(LeaveOneOut().split(np.arange(len(y))))
        k10 = list(StratifiedKFold(10, shuffle=True, random_state=0).split(np.arange(len(y)), y))
        print("A0: leave-one-out, ranking on all 76 samples", flush=True)
        a = rfe_curve(Z, y, pool, loo, True)
        print("A0: 10-fold, ranking on all 76 samples", flush=True)
        c = rfe_curve(Z, y, pool, k10, True)
        res["A0"] = {"loocv_rank_on_all": a, "tenfold_rank_on_all": c}
        cache.write_text(json.dumps(res["A0"], indent=1))
        # caret's own default - the ranking refitted inside every resample - at the published
        # subset size only.  Over the whole size grid this one variant costs more than the entire
        # condition grid, and k = 19 is the only size the paper reports.
        print("A0: leave-one-out, ranking refitted per resample, k=19 only", flush=True)
        b = rfe_curve(Z, y, pool, loo, False, sizes=[PUBLISHED_K])
        res["A0"]["loocv_rank_in_fold_k19"] = b
        cache.write_text(json.dumps(res["A0"], indent=1))
    a0 = res["A0"]["loocv_rank_on_all"]
    res["n_selected_all_samples"] = int(
        Screen(k=PUBLISHED_K).fit(
            DegPool(pool=pool).fit(Z, y).transform(Z), y).mask_.sum())
    res["n_deg_all_samples"] = a0["n_deg_all_samples"]
    res["n_pool_after_deg_all_samples"] = a0["n_pool_after_deg"]
    print("A0 best", a0["best_k"], a0["best_accuracy"], "at k=19:", a0["accuracy_at_published_k"])

    # ---- A/B/C/K, unlabelled ComBat design (primary reading)
    for labelled, tag in ((False, ""), (True, "_labelled_design")):
        Xd = design(X, batch, y, labelled)
        pipe = build(pool, labelled)
        # One (condition, repetition) at a time, each checkpointed: this machine is shared and a
        # long process does not reliably survive, so the unit of work has to be small enough to
        # finish between interruptions and the run has to resume from what is already on disk.
        runs = []
        seeds = list(SEEDS)[:2] if labelled else list(SEEDS)
        name = "labelled" if labelled else "merged"
        secs = []
        conds = conditions(pipe)
        for s in seeds:
            for c in conds:
                ck = CKPT / f"{name}_{c}_seed{s}.pkl"
                if ck.exists():
                    runs.append(pickle.loads(ck.read_bytes()))
                    continue
                t0 = time.time()
                r = oof(pipe, Xd, y, splits(y, "stratified", K_FOLDS, s), conds[c], s,
                        n_jobs=N_JOBS)
                r = {**r, "condition": c, "seed": s}
                ck.write_bytes(pickle.dumps(r))
                secs.append(time.time() - t0)
                print(f"  {name} {c} seed {s} done in {secs[-1]:.0f}s", flush=True)
        print(f"  {name}: {len(runs)} condition-repetitions available", flush=True)
        done = sorted({r["seed"] for r in runs})
        if secs:
            res["seconds_per_repetition"] = round(float(np.mean(secs)))
        res["n_seeds_labelled_design" if labelled else "n_seeds_merged"] = len(done)
        res["seeds_labelled_design" if labelled else "seeds_merged"] = [int(v) for v in done]
        t = record("N0266", runs, task="binary", dataset=("labelled_design" if labelled else "merged"),
                   model="SVM(sigmoid)", ids=samples, suffix=tag, append=labelled)
        conds = sorted({r["condition"] for r in runs})
        block = {"pooled": {}, "fold_mean_accuracy": {}, "ci_vs_B": {}, "chosen_k": {}}
        for c in conds:
            rs = [r for r in runs if r["condition"] == c]
            block["pooled"][c] = {k: float(v) for k, v in
                                  t[t.condition == c].groupby("metric").value.mean().items()}
            fm = []
            for r in rs:
                for f in np.unique(r["fold"]):
                    m = r["fold"] == f
                    fm.append(accuracy_score(r["y"][m], r["pred"][m]))
            block["fold_mean_accuracy"][c] = float(np.mean(fm))
            block["chosen_k"][c] = sorted({p.get("screen__k") for r in rs for p in r["params"]})
        # A versus B carries the headline, so it gets every metric; the C and K conditions only
        # need the paper's own metric to say which step the effect sits in.
        ds = "labelled_design" if labelled else "merged"
        for c in conds:
            if c == "B":
                continue
            ms = ("accuracy", "balanced_accuracy", "auroc", "mcc") if c == "A" else ("accuracy",)
            for m in ms:
                block["ci_vs_B"][f"{c}_vs_B_{m}"] = ci_cached(
                    runs, m, ds, c, "B", 1000 if c == "A" else 300)
        for c in conds:                       # and each step's own effect, measured against A
            if c.startswith("C_"):
                block["ci_vs_B"][f"A_vs_{c}_accuracy"] = ci_cached(
                    runs, "accuracy", ds, "A", c, 300)
        res["labelled_design" if labelled else "merged"] = block
        print(tag or "merged", {c: round(block["pooled"][c]["accuracy"], 4) for c in conds})

    # ---- selection stability: all-sample versus per-fold gene sets
    Xd = design(X, batch, y, False)
    pipe = build(pool, False)
    folds = splits(y, "stratified", K_FOLDS, 0)
    all_names = {"combat", "deg", "screen", "scale"}
    sel_A = selection_stats(pipe, Xd, y, folds, all_names, 0)
    sel_B = selection_stats(pipe, Xd, y, folds, set(), 0)
    ref = sel_A[0]
    res["selection"] = {
        "n_selected_all_samples": int(len(ref)),
        "genes_all_samples": sorted(genes[sorted(ref)].tolist()),
        "n_selected_per_fold_B": [len(s) for s in sel_B],
        "jaccard_all_vs_fold_B": [round(jaccard(ref, s), 4) for s in sel_B],
        "mean_jaccard_all_vs_fold_B": float(np.mean([jaccard(ref, s) for s in sel_B])),
        "mean_jaccard_all_vs_fold_A": float(np.mean([jaccard(ref, s) for s in sel_A])),
        "distinct_gene_sets_B": len({frozenset(s) for s in sel_B}),
        "published_genes": ["AREG", "BBC3", "DUSP2", "MAP3K8", "SMAD7", "CDKN1A", "JUN", "LIF"],
        "published_genes_in_pool_after_all_sample_deg": sorted(
            set(["AREG", "BBC3", "DUSP2", "MAP3K8", "SMAD7", "CDKN1A", "JUN", "LIF"])
            & set(genes[DegPool(pool=pool).fit(Z, y).get_support()].tolist())),
    }

    # Top-level copies of the two numbers the aggregation reads by key name: how many features the
    # selection keeps under the authors' order, and how much that set overlaps the per-fold ones.
    res["n_selected_all_samples"] = res["selection"]["n_selected_all_samples"]
    res["n_selected_per_fold"] = res["selection"]["n_selected_per_fold_B"]
    res["jaccard_all_vs_per_fold"] = res["selection"]["jaccard_all_vs_fold_B"]
    res["mean_jaccard_all_vs_per_fold"] = res["selection"]["mean_jaccard_all_vs_fold_B"]

    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", HERE / "results.json")


if __name__ == "__main__":
    main()
