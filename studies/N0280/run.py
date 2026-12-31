"""N0280 — A0 (the paper's own arrangement), condition A, and the per-step C family.

This script writes every arm in which the algorithm is held fixed at the paper's own winner (RSF): condition
A, the five C_<step> arms, the two corners of the tuning path, and B_preproc.  The arms in which the choice
of algorithm is nested — the plan's condition B and the K_<step> family — are expensive and live in
b_nested.py, which must be run after this script and appends to the same two output files.

Two names need care.  `B_preproc` is the preprocessing-only corner: all five preprocessing stages inside the
fold with the algorithm pinned to RSF.  It is NOT the plan's condition B, because docs/analysis_plan.md
section 2 requires the model choice to be nested when the paper makes one, and this paper does.  Likewise
`Kp_<step>` is "B_preproc with that step back on all the data", not the plan's K_<step>.  Neither name
carries a bare B or a K_ prefix, because the plan's section 10 aggregation reads the arm literally named B
and measures every C_* and K_* against it; feeding it a pinned-algorithm corner would put a delta in the
cross-study table that no verdict was computed from.

Run as:  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0280/run.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (TIMES, BatchCorrect, GeneScreen, Gsva, SurvModel, Subtype, ZScore, evaluate_surv,
                      load, paired_ci_surv, record_surv)
from rba4.core import Pipe, Stage, oof, run_conditions, splits
from rba4.metrics import ROOT

SEEDS = range(5)          # 5 repetitions, not the plan's 20: see meta.yaml reproduction.seeds_reason_code
K = 5
NJOBS = 2
ALGOS = ["rsf", "lasso", "ridge", "gbm"]


def build(G, sets):
    return Pipe(
        stages=[
            Stage("batch", BatchCorrect(n_genes=G), leak="L2"),
            Stage("gsva", Gsva(n_genes=G, sets=sets), leak="L2"),
            Stage("subtype", Subtype(n_genes=G), leak="L1"),
            Stage("genes", GeneScreen(n_genes=G), leak="L1"),
            Stage("zscore", ZScore(), leak="L2"),
        ],
        est=SurvModel("rsf"),
    )


def a0(M, y, genes, sets, batch):
    """The paper's own arrangement: every step on all 240 samples, RSF trained on the 177 TCGA samples.

    Reported against the three published sets of AUCs: the TCGA cohort the model was trained on (Fig. 4D),
    GSE57495 (Fig. 5A) and the merged cohort (Fig. 5B).  The first of these is a resubstitution value.
    """
    G = len(genes)
    tr = np.flatnonzero(batch == 0)
    out = {}
    # every step on all 240 samples, in the paper's order, applied explicitly so the intermediate counts
    # the paper reports (pathways kept, cluster sizes, DEGs, selected genes) can be compared one by one
    Z = BatchCorrect(n_genes=G).fit_transform(M)
    Z = Gsva(n_genes=G, sets=sets).fit_transform(Z)
    sub = Subtype(n_genes=G).fit(Z, y)
    Z = sub.transform(Z)
    out["n_pathways_all_samples"] = int(sub.mask_.sum())
    out["cluster_sizes_all_samples"] = np.bincount(Z[:, 1].astype(int), minlength=3).tolist()
    sel = GeneScreen(n_genes=G).fit(Z, y)
    Z = sel.transform(Z)
    out["n_degs_all_samples"] = int(sel.deg_.sum())
    out["n_selected_all_samples"] = int(sel.mask_.sum())
    out["selected_genes_all_samples"] = [str(g) for g in np.asarray(genes)[sel.mask_]]
    Xall = ZScore().fit_transform(Z)
    est = SurvModel("rsf", random_state=0).fit(Xall[tr], y[tr])
    risk = est.predict(Xall)
    for name, rows, pub in [("tcga_training", batch == 0, [0.976, 0.972, 0.950]),
                            ("gse57495", batch == 1, [0.784, 0.702, 0.522]),
                            ("merged", np.ones(len(y), bool), [0.919, 0.889, 0.859])]:
        r = evaluate_surv(y[rows], risk[rows], y_train=y)
        out[name] = {k: (None if not np.isfinite(v) else round(float(v), 4)) for k, v in r.items()}
        out[name]["published_auc_1_3_5y"] = pub
    return out, risk


def main():
    t_start = time.time()
    M, y, genes, ids, sets, batch = load()
    G = len(genes)
    rep = json.loads(Path("/data/rba4/processed/N0280/report.json").read_text())

    print("A0: the paper's own arrangement", flush=True)
    A0, risk_a0 = a0(M, y, genes, sets, batch)
    print(json.dumps({k: v for k, v in A0.items() if k != "selected_genes_all_samples"}, indent=1), flush=True)

    print("condition grid: 5 paths, %d seeds, %d-fold" % (len(SEEDS), K), flush=True)
    pipe = build(G, sets)
    runs = run_conditions(pipe, M, y, scheme="kfold", k=K, seeds=SEEDS, n_jobs=NJOBS)
    print("  %d runs in %.0f s" % (len(runs), time.time() - t_start), flush=True)

    # run_conditions names its corners A and B and its one-step arms C_<step> and K_<step>.  Here the
    # algorithm is pinned, so only A is the plan's condition; rename the rest to say so (see the docstring).
    rename = {"B": "B_preproc", **{f"K_{s}": f"Kp_{s}" for s in [st.name for st in pipe.stages]}}
    for r in runs:
        r["condition"] = rename.get(r["condition"], r["condition"])

    # the L6 path: the choice of algorithm, made on the cross-validation that is then reported.
    # C_tuning is A with only this path corrected; K_tuning is the plan's B with only this path leaking,
    # so the five preprocessing stages run in-fold and the algorithm is picked on the reported folds.
    print("tuning path: %d algorithms" % len(ALGOS), flush=True)
    gpipe = Pipe(pipe.stages, SurvModel("rsf"), grid={"est__kind": ALGOS},
                 scorer=lambda yy, ss: evaluate_surv(yy, ss)["cindex"], inner=3)
    names = [s.name for s in pipe.stages]
    for cond, leaky in [("C_tuning", set(names)), ("K_tuning", {"tuning"})]:
        for seed in SEEDS:
            r = oof(gpipe, M, y, splits(y, "kfold", K, seed), leaky, seed)
            runs.append({**r, "condition": cond, "seed": seed})
        print("  %s done at %.0f s" % (cond, time.time() - t_start), flush=True)

    t = record_surv("N0280", runs, y_all=y, dataset="TCGA-PAAD+GSE57495", model="RSF", ids=ids)
    piv = t.pivot_table(index="condition", columns="metric", values="value", aggfunc="mean")
    print(piv.round(4).to_string(), flush=True)

    conds = sorted({r["condition"] for r in runs})
    res = {
        "published_value": 0.976,
        "published_claim": ("(D) ROC curves showing the predictive performance of the random forest model in "
                            "the TCGA training set. The model achieved AUCs of 0.976, 0.972, and 0.950 for 1-, "
                            "3-, and 5-year survival predictions, respectively."),
        "published_claim_section": "Figure 4 caption",
        "A0": A0,
        "cohort": {k: rep[k] for k in ("tcga_units", "n_tcga", "n_gse57495", "n_samples", "n_genes",
                                      "n_events", "n_pathways", "paper_n_genes", "paper_n_pathways")},
        "cv": {"scheme": "kfold", "k": K, "seeds": list(SEEDS), "n_jobs": NJOBS, "algorithms": ALGOS},
        "conditions": {c: {m: round(float(v), 4) for m, v in
                           piv.loc[c].items() if np.isfinite(v)} for c in conds},
    }

    # per-sample paired bootstrap on the paper's own metric and on the C-index
    res["ci"] = {}
    for other in [c for c in conds if c != "A"]:
        res["ci"][f"A_vs_{other}"] = {}
        for metric in ("auc_1y", "auc_3y", "cindex"):
            try:
                res["ci"][f"A_vs_{other}"][metric] = [round(v, 4) for v in
                                                      paired_ci_surv(runs, metric, y, "A", other)]
            except (KeyError, AssertionError) as exc:
                res["ci"][f"A_vs_{other}"][metric] = f"not computed: {exc}"

    # how many features the supervised screen keeps, and how stable they are
    by = {}
    for r in runs:
        if r["condition"] in ("A", "B_preproc"):
            by.setdefault(r["condition"], []).extend([s for s in r["selected"] if s is not None])
    a_sel = set(np.asarray(by["A"][0]).tolist()) if by.get("A") else set()
    jac = []
    for s in by.get("B_preproc", []):
        s = set(np.asarray(s).tolist())
        jac.append(len(s & a_sel) / max(len(s | a_sel), 1))
    res["n_selected_all_samples"] = A0["n_selected_all_samples"]
    res["n_degs_all_samples"] = A0["n_degs_all_samples"]
    res["n_pathways_all_samples"] = A0["n_pathways_all_samples"]
    # the supervised screen is an in-fold stage in B and in B_preproc alike -- same stages, folds and seeds,
    # only the estimator differs -- so these per-fold counts describe the corrected arm either way.
    res["n_selected_A_per_fold"] = [int(len(s)) for s in by.get("A", [])]
    res["n_selected_B_per_fold"] = [int(len(s)) for s in by.get("B_preproc", [])]
    res["jaccard_B_vs_all_sample_selection"] = {
        "median": round(float(np.median(jac)), 4) if jac else None,
        "min": round(float(np.min(jac)), 4) if jac else None,
        "max": round(float(np.max(jac)), 4) if jac else None,
        "note": "each fold's in-fold selection against condition A's all-sample selection",
    }
    # provisional: taken against B_preproc, because the plan's B is not computed until b_nested.py runs.
    # b_nested.py recomputes this key against the real B and overwrites it.
    res["interaction"] = {}
    for metric in ("auc_1y", "cindex"):
        if "A" in piv.index and "B_preproc" in piv.index and metric in piv.columns:
            tot = float(piv.loc["A", metric] - piv.loc["B_preproc", metric])
            parts = [float(piv.loc["A", metric] - piv.loc[f"C_{s}", metric])
                     for s in names + ["tuning"] if f"C_{s}" in piv.index]
            res["interaction"][metric] = {"A_minus_B": round(tot, 4),
                                          "sum_A_minus_C": round(sum(parts), 4),
                                          "interaction": round(tot - sum(parts), 4),
                                          "note": "against B_preproc; b_nested.py replaces this"}
    res["runtime_seconds"] = round(time.time() - t_start)

    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, "and", ROOT / "results/reproduction/N0280_metrics.tsv", flush=True)
    print("total %.0f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()
