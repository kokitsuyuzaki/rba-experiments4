"""P0783: reproduce the Relief + 10-fold evaluation and move the ranking and the subset choice inside the fold.

usage: PYTHONPATH=scripts python studies/P0783/run.py [class123|class1] [--curve]
  --curve  also sweeps every feature count 1..p once (condition A0, the paper's own procedure)
"""
import json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker: the host is shared
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from rba4 import Pipe, Stage, evaluate, oof, paired_ci, record, splits
from rba4.metrics import delta
from pipeline import ReliefRank

D = Path("/data/rba4/processed/P0783")
RUNS = Path(os.environ.get("RBA4_P0783_RUNS", "/data/rba4/tmp/P0783_runs"))
JOBS = int(os.environ.get("RBA4_JOBS", 6))
# the primary row of the aggregate tables is matched on this exact string (see scripts/statistics/aggregate.py)
MODEL = {"class123": "random forest (scikit-learn defaults)",
         "class1": "random forest (class 1 features)"}
# Abstract: "Model performance (AUC = 0.784 +/- 0.014)"; "Random forest achieved the best performance
# (AUC = 0.781 +/- 0.016, 0.784 +/- 0.014)" -- class 1 first, all features second, both after the grid search
# over hyperparameters. Supplementary Tables 15/16, column Relief-AUC, are the same pipeline with default
# hyperparameters, which is what this study can reproduce exactly.
PUB = {"class1": dict(auroc_tuned=0.781, auroc_relief_default=0.765169092, n_selected=39),
       "class123": dict(auroc_tuned=0.784, auroc_relief_default=0.7733, n_selected=208)}
# The paper tried every feature count ("the number of feature subsets tested equals the total number of
# features"); a coarser grid is used for the repeated conditions, and a fine one for the single A0 sweep.
GRID = {"class1": [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 34, 39],
        "class123": [1, 2, 3, 5, 8, 12, 18, 26, 38, 55, 78, 110, 150, 209, 257]}
KS_CURVE = {"class1": list(range(1, 40)),
            "class123": sorted(set(range(1, 41)) | set(range(45, 105, 5)) | set(range(110, 258, 10)) | {208, 209, 257})}
SEEDS = {"class1": int(os.environ.get("RBA4_SEEDS", 3)), "class123": int(os.environ.get("RBA4_SEEDS", 3))}
# A: the paper's order. B: ranking and feature count both inside the fold. C_relief: only the ranking moved
# inside. C_tuning: only the feature count moved to an inner cross-validation.
CONDS = {"A": ("relief", "tuning"), "B": (), "C_relief": ("tuning",), "C_tuning": ("relief",)}
POOLED = lambda y, s: roc_auc_score(y, s)


def load(name):
    z = np.load(D / f"{name}.npz", allow_pickle=True)
    return z["X"].astype(float), z["y"].astype(int), z["cols"]


def pipe(name):
    return Pipe([Stage("relief", ReliefRank(), leak="L1")], RandomForestClassifier(),
                grid={"relief__k": GRID[name]}, scorer=POOLED, inner=3)


def fold_mean_auc(r):
    v = [roc_auc_score(r["y"][r["fold"] == f], np.asarray(r["score"])[r["fold"] == f])
         for f in np.unique(r["fold"]) if len(np.unique(r["y"][r["fold"] == f])) > 1]
    return float(np.mean(v)), float(np.std(v, ddof=1))


def curve(name, seed=0):
    """Condition A0: Relief on every row, then one stratified 10-fold run per feature count, as the paper did."""
    X, y, _ = load(name)
    folds = splits(y, "stratified", 10, seed)
    ks = KS_CURVE[name]

    def one(k):
        q = Pipe([Stage("relief", ReliefRank(k=k), leak="L1")], RandomForestClassifier())
        r = oof(q, X, y, folds, ("relief",), seed=seed, nested=False)
        m, sd = fold_mean_auc(r)
        return dict(k=k, auroc_pooled=float(roc_auc_score(r["y"], r["score"])), auroc_fold_mean=m, auroc_fold_sd=sd)

    rows = Parallel(JOBS)(delayed(one)(k) for k in ks)
    pd.DataFrame(rows).to_csv(ROOT / f"results/reproduction/P0783_{name}_curve.tsv", sep="\t", index=False,
                              float_format="%.6g")
    return rows


def cell(name, cond, seed):
    return RUNS / f"{name}_{cond}_{seed}_{'-'.join(map(str, GRID[name]))}.pkl"


def cached_oof(name, cond, seed):
    """One (condition, seed) cell, kept on disk so that seeds can be added without recomputing."""
    import pickle
    X, y, _ = load(name)
    f = cell(name, cond, seed)
    if f.exists():
        try:
            return pickle.loads(f.read_bytes())
        except Exception:
            pass
    r = oof(pipe(name), X, y, splits(y, "stratified", 10, seed), CONDS[cond], seed, True)
    RUNS.mkdir(parents=True, exist_ok=True)
    t = f.with_suffix(".tmp")
    t.write_bytes(pickle.dumps(r))
    os.replace(t, f)
    return r


def published_order_check(name):
    X, y, cols = load(name)
    pub = json.loads((Path(__file__).parent / "published_relief_order.json").read_text())[name]["order"]
    mine = list(ReliefRank(k=1).fit(X, y).order_)
    k = len(pub)
    from scipy.stats import spearmanr
    rp = {f: i for i, f in enumerate(pub)}
    rm = {int(f): i for i, f in enumerate(mine)}
    both = [f for f in pub if f in rm]
    return dict(n_published=k, n_features=int(X.shape[1]),
                identical_prefix=bool(list(map(int, mine[:k])) == list(pub)),
                spearman_on_published=float(spearmanr([rp[f] for f in both], [rm[f] for f in both]).statistic),
                overlap_top10=len(set(map(int, mine[:10])) & set(pub[:10])),
                overlap_top_published=len(set(map(int, mine[:k])) & set(pub)),
                my_top20=[int(v) for v in mine[:20]], published_top20=[int(v) for v in pub[:20]])


def main(name, do_curve):
    X, y, cols = load(name)
    t0 = time.time()
    done = [s for s in range(SEEDS[name]) if all(cell(name, c, s).exists() for c in CONDS)]
    assert done, "no seed has all four conditions cached yet"
    jobs = [(c, s) for s in done for c in CONDS]        # only whole seeds, so A and B always share their folds
    out = ([cached_oof(name, c, s) for c, s in jobs] if JOBS == 1 else
           Parallel(JOBS)(delayed(cached_oof)(name, c, s) for c, s in jobs))
    runs = [{**r, "condition": c, "seed": s} for (c, s), r in zip(jobs, out)]
    secs = time.time() - t0

    tab = record("P0783", runs, "binary", dataset=name, model=MODEL[name], suffix="" if name == "class123" else f"_{name}", append=True)
    tab = tab[tab.dataset == name]              # record() returns every dataset in the file, not just this one
    piv = tab.pivot_table(index="metric", columns="condition", values="value")
    res = dict(dataset=name, n=int(len(y)), n_pos=int(y.sum()), n_features=int(X.shape[1]),
               n_seeds=len(done), seeds=done, inner_folds=3, k_grid=GRID[name], seconds=round(secs, 1),
               published=PUB[name], relief_order_vs_published=published_order_check(name),
               auroc_pooled={c: round(float(piv.loc["auroc", c]), 4) for c in piv.columns},
               auroc_fold_mean={c: [round(fold_mean_auc(r)[0], 4) for r in runs if r["condition"] == c]
                                for c in CONDS},
               chosen_k={c: sorted({int(list(p.values())[0]) for r in runs if r["condition"] == c for p in r["params"]})
                         for c in CONDS},
               delta_A_minus_B={m: list(map(float, paired_ci(runs, m))) for m in ("auroc", "accuracy")},
               delta_A_minus_cond={c: round(float(delta("auroc", piv.loc["auroc", "A"], piv.loc["auroc", c])), 4)
                                   for c in CONDS if c != "A"})
    sel = {c: [np.asarray(s) for r in runs if r["condition"] == c for s in r["selected"] if s is not None]
           for c in CONDS}
    jac = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
    res["selection_stability"] = {c: dict(n_median=float(np.median([len(s) for s in v])),
                                          jaccard_between_folds=float(np.mean([jac(a, b) for i, a in enumerate(v)
                                                                               for b in v[i + 1:]])) if len(v) > 1 else 1.0)
                                  for c, v in sel.items() if v}
    cf = ROOT / f"results/reproduction/P0783_{name}_curve.tsv"
    rows = curve(name) if do_curve else (pd.read_csv(cf, sep="\t").to_dict("records") if cf.exists() else None)
    if rows:
        best_fm = max(rows, key=lambda r: r["auroc_fold_mean"])
        best_pl = max(rows, key=lambda r: r["auroc_pooled"])
        res["A0_full_k_sweep"] = dict(best_by_fold_mean=best_fm, best_by_pooled=best_pl,
                                      auroc_at_published_k=next((r for r in rows if r["k"] == PUB[name]["n_selected"]), None))
    f = ROOT / "studies/P0783/results.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old[name] = res
    f.write_text(json.dumps(old, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")] or ["class123", "class1"]
    spec = os.environ.get("RBA4_CELL")          # "condition:seed": fill one cache cell and stop
    if spec:
        c, _, sd = spec.partition(":")
        for n in a:
            t = time.time()
            if c == "curve":
                curve(n)
            else:
                cached_oof(n, c, int(sd))
            print(n, spec, round(time.time() - t, 1), flush=True)
    else:
        for n in a:
            main(n, "--curve" in sys.argv)
