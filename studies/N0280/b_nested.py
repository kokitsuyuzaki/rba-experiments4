"""N0280 — the arms in which the choice of algorithm is nested: condition B and the K_<step> family.

docs/analysis_plan.md section 2 says that condition B runs every learned step inside the outer training set
and that "特徴数・ランク・モデルを選ぶ場合は nested CV": when the paper chooses a model, B must choose it by
an inner cross-validation.  This paper does choose one — the best of 117 strategies by the C-index on the
cohort it then reports — so the plan's B is all five preprocessing stages in the fold *and* the algorithm
picked by an inner search.  That is the condition this script writes out as `B`, and it is the condition the
verdict and the plan's section 10 aggregation read.

The same applies to K_<step>, which the plan defines as B with one step put back on all the data: with the
model choice nested, K_<step> has to be nested too, otherwise it is really "that step and the model choice
both leaking" and its distance from B mixes two paths.  run.py's cheaper RSF-pinned corner is kept under the
name `B_preproc` so the five preprocessing paths can still be read against a fixed algorithm, but it is not
the plan's B and nothing downstream reads it as such.

These arms live in their own script because they are the expensive ones: each outer fold needs 4 algorithms
x 3 inner folds, and every one of those refits GSVA's kernel inside its own training rows.  Work already in
results/predictions/N0280.tsv.gz is not recomputed, so the script can be re-run to extend the seed range.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0280/b_nested.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (BatchCorrect, GeneScreen, Gsva, SurvModel, Subtype, ZScore, evaluate_surv,  # noqa: E402
                      load, summarise_surv)
from rba4.core import Pipe, Stage, oof, splits  # noqa: E402
from rba4.metrics import ROOT, save_predictions  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
K = 5
NJOBS = 2
ALGOS = ["rsf", "lasso", "ridge", "gbm"]
STAGES = ["batch", "gsva", "subtype", "genes", "zscore"]
# condition name -> the set of stages left fitted on all the data.  "tuning" is nested in every one of them.
ARMS = {"B": frozenset()}
ARMS.update({f"K_{s}": frozenset([s]) for s in STAGES})

PRED = ROOT / "results/predictions/N0280.tsv.gz"
METRICS = ROOT / "results/reproduction/N0280_metrics.tsv"


def runs_from_predictions(cond, seeds):
    """Rebuild the run dicts of an already-computed condition from results/predictions/N0280.tsv.gz."""
    d = pd.read_csv(PRED, sep="\t")
    out = []
    for s in seeds:
        h = d[(d.condition == cond) & (d.seed == s)]
        if h.empty:
            raise KeyError(f"{cond} seed {s} is not in the predictions file")
        yy = np.c_[[float(v.split("|")[0]) for v in h.y.astype(str)],
                   [float(v.split("|")[1]) for v in h.y.astype(str)]]
        out.append(dict(index=h["index"].to_numpy(), y=yy, score=h.score.to_numpy(float),
                        pred=h.pred.to_numpy(float), fold=h.fold.to_numpy(), params=[], selected=[],
                        condition=cond, seed=s))
    return out


def already_done():
    """(condition, seed) pairs that are in the predictions file already, so they are not recomputed."""
    if not PRED.exists():
        return set()
    d = pd.read_csv(PRED, sep="\t", usecols=["condition", "seed"])
    return set(map(tuple, d.drop_duplicates().to_numpy().tolist()))


def paired(a_runs, b_runs, metric, y_all, n=1000, seed=0):
    g = np.random.default_rng(seed)

    def aligned(r):
        o = np.argsort(r["index"], kind="stable")
        return r["index"][o], np.asarray(r["y"], float)[o], np.asarray(r["score"], float)[o]

    A = [aligned(r) for r in sorted(a_runs, key=lambda r: r["seed"])]
    B = [aligned(r) for r in sorted(b_runs, key=lambda r: r["seed"])]
    assert len(A) == len(B), "the two arms are not on the same number of seeds"
    for x, z in zip(A, B):
        assert np.array_equal(x[0], z[0]), "the two arms evaluate different samples"
    only = "cindex" if metric == "cindex" else None
    val = lambda R, i: evaluate_surv(R[1][i], R[2][i], y_train=y_all, only=only)[metric]
    point = float(np.mean([val(x, slice(None)) - val(z, slice(None)) for x, z in zip(A, B)]))
    bs = []
    for t in range(n):
        j = t % len(A)
        m = len(A[j][0])
        i = g.integers(0, m, m)
        try:
            v = val(A[j], i) - val(B[j], i)
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(v):
            bs.append(v)
    return [round(point, 4), round(float(np.nanpercentile(bs, 2.5)), 4),
            round(float(np.nanpercentile(bs, 97.5)), 4)]


def main():
    t0 = time.time()
    M, y, genes, ids, sets, batch = load()
    G = len(genes)
    pipe = Pipe(
        stages=[
            Stage("batch", BatchCorrect(n_genes=G), leak="L2"),
            Stage("gsva", Gsva(n_genes=G, sets=sets), leak="L2"),
            Stage("subtype", Subtype(n_genes=G), leak="L1"),
            Stage("genes", GeneScreen(n_genes=G), leak="L1"),
            Stage("zscore", ZScore(), leak="L2"),
        ],
        est=SurvModel("rsf"),
        grid={"est__kind": ALGOS},
        scorer=lambda yy, ss: evaluate_surv(yy, ss, only="cindex")["cindex"],
        inner=3,
    )

    have = already_done()
    todo = [(c, s) for c in ARMS for s in SEEDS if (c, s) not in have]
    print("already in the predictions file: %d arm-seeds; to compute: %d"
          % (len(ARMS) * len(SEEDS) - len(todo), len(todo)), flush=True)

    from joblib import Parallel, delayed
    chosen = {}
    for cond in ARMS:
        seeds = [s for c, s in todo if c == cond]
        if seeds:
            jobs = Parallel(NJOBS)(
                delayed(oof)(pipe, M, y, splits(y, "kfold", K, s), ARMS[cond], s) for s in seeds)
            new = [{**r, "condition": cond, "seed": s} for r, s in zip(jobs, seeds)]
            print("  %s: seeds %s in %.0f s" % (cond, seeds, time.time() - t0), flush=True)

            t = summarise_surv(new, y)
            t.insert(0, "study_id", "N0280")
            t.insert(1, "dataset", "TCGA-PAAD+GSE57495")
            t.insert(2, "model", "RSF")
            t["task"] = "survival"
            prev = pd.read_csv(METRICS, sep="\t")
            keep = ~((prev.condition == cond) & (prev.seed.isin(seeds)))
            pd.concat([prev[keep], t]).to_csv(METRICS, sep="\t", index=False, float_format="%.6g")

            old = pd.read_csv(PRED, sep="\t")
            save_predictions("N0280", new, ids, suffix="_nested_tmp")
            tmp = ROOT / "results/predictions/N0280_nested_tmp.tsv.gz"
            add = pd.read_csv(tmp, sep="\t")
            tmp.unlink()
            keep = ~((old.condition == cond) & (old.seed.isin(seeds)))
            pd.concat([old[keep], add]).to_csv(PRED, sep="\t", index=False, float_format="%.6g")

            for r in new:
                for c in r["params"]:
                    k = f"{cond}:{c.get('est__kind', '?')}"
                    chosen[k] = chosen.get(k, 0) + 1
        runs_from_predictions(cond, SEEDS)     # raises unless the arm now covers every seed

    # ---- bookkeeping: the paired intervals, the interaction, and the per-arm table ----
    here = Path(__file__).resolve().parent
    res = json.loads((here / "results.json").read_text())
    tab = pd.read_csv(METRICS, sep="\t")
    piv = tab.pivot_table(index="condition", columns="metric", values="value", aggfunc="mean")
    for cond in ARMS:
        res["conditions"][cond] = {m: round(float(v), 4) for m, v in piv.loc[cond].items()
                                   if np.isfinite(v)}

    a_runs = runs_from_predictions("A", SEEDS)
    for cond in ARMS:
        res["ci"][f"A_vs_{cond}"] = {m: paired(a_runs, runs_from_predictions(cond, SEEDS), m, y)
                                     for m in ("auc_1y", "auc_3y", "cindex")}

    res["interaction"] = {}
    for metric in ("auc_1y", "cindex"):
        tot = float(piv.loc["A", metric] - piv.loc["B", metric])
        parts = [float(piv.loc["A", metric] - piv.loc[f"C_{s}", metric]) for s in STAGES + ["tuning"]]
        res["interaction"][metric] = {"A_minus_B": round(tot, 4),
                                      "sum_A_minus_C": round(sum(parts), 4),
                                      "interaction": round(tot - sum(parts), 4)}

    res["nested_arms"] = {
        "definition": ("condition B and the K_<step> family: all five preprocessing stages inside the fold "
                       "except the one K names, and in every arm the algorithm chosen by a 3-fold inner "
                       "search over " + ", ".join(ALGOS)),
        "seeds": SEEDS,
        "conditions": sorted(ARMS),
        "algorithms_picked_by_the_inner_search": chosen,
        "runtime_seconds": round(time.time() - t0),
    }
    (here / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({c: res["conditions"][c] for c in sorted(ARMS)}, indent=1), flush=True)
    print(json.dumps({f"A_vs_{c}": res["ci"][f"A_vs_{c}"] for c in sorted(ARMS)}, indent=1), flush=True)
    print(json.dumps(res["interaction"], indent=1), flush=True)
    print("total %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
