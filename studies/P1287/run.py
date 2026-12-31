"""Reproduce P1287 and move its fitting steps inside the cross-validation.

Two of the paper's twelve profiles are run, both for hepatocellular carcinoma: the primary one, the mRNA
profile GSE45114 (first block of Table 3), and the miRNA profile GSE36915 (second block).

Conditions (leave-one-out, deterministic, one seed):
  A0  the published analysis: both decompositions and the choice of Omega on all samples, L fixed at the
      published value, class priors fixed at 1/2 (prior = rep(1/2,2), Section 3.5)
  A   the same order of operations, but L chosen by the trial-and-error the paper describes, i.e. by
      maximising the same leave-one-out accuracy that is then reported (L6)
  B   probe selection, both decompositions, the choice of Omega and the choice of L all inside the fold,
      with L chosen by an inner stratified 5-fold cross-validation of the training samples
  C_x only step x moved inside the fold; K_x only step x left on all samples

The out-of-fold predictions are cached in /data/rba4/processed/P1287/runs_<accession>.pkl, so the summary
can be rebuilt without rerunning the conditions (delete the file to force a rerun).

usage: run.py [accession ...]      default: both, GSE45114 first
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci       # noqa: E402
from pipeline import SelectOutliers, PCLoadings, LDA, accuracy_scorer        # noqa: E402

D = Path("/data/rba4/processed/P1287")
MODEL = "LDA on the first L PC loadings"
PRIOR = [0.5, 0.5]                 # prior = rep(1/2,2)
N_JOBS = int(os.environ.get("P1287_JOBS", 8))

# The paper only says the optimal L "was found by trial-and-error" and gives no range. The grid is this
# audit's assumption; each one contains the L that Table 3 reports for that profile, which is a published
# setting, not a result, and without it condition A0 could not be run at all.
DATASETS = {
    "GSE45114": dict(kind="mRNA", l_grid=list(range(1, 11)), l_published=4,
                     published_confusion=[[25, 4], [0, 20]], published_correct=45, published_selected=269),
    "GSE36915": dict(kind="miRNA", l_grid=list(range(1, 13)), l_published=10,
                     published_confusion=[[21, 4], [0, 64]], published_correct=85, published_selected=58),
}
LABELS = {
    "A0": "published: all steps on all samples, L at the published value",
    "A": "all steps on all samples, L by the reported leave-one-out",
    "B": "everything inside the fold, L by inner CV",
    "C_select": "only the probe selection inside the fold",
    "C_feat": "only the second decomposition inside the fold",
    "C_tuning": "only the choice of L inside the fold",
    "K_select": "only the probe selection on all samples",
    "K_feat": "only the second decomposition on all samples",
    "K_tuning": "only the choice of L on the reporting CV",
}


def pipe(grid, n_components, use_grid=True):
    return Pipe([Stage("select", SelectOutliers(), leak="L1"),
                 Stage("feat", PCLoadings(n_components), leak="L3")],
                LDA(PRIOR),
                grid={"feat__n_components": grid} if use_grid else {},
                scorer=accuracy_scorer, inner=5)


def conditions(spec):
    g, l = spec["l_grid"], spec["l_published"]
    # condition -> (pipeline, steps fitted on all samples, nested inner CV for L)
    return {
        "A0":       (pipe(g, l, False), ("select", "feat"),            False),
        "A":        (pipe(g, l),        ("select", "feat", "tuning"),  False),
        "B":        (pipe(g, l),        (),                            True),
        "C_select": (pipe(g, l),        ("feat", "tuning"),            False),
        "C_feat":   (pipe(g, l),        ("select", "tuning"),          False),
        "C_tuning": (pipe(g, l),        ("select", "feat"),            True),
        "K_select": (pipe(g, l),        ("select",),                   True),
        "K_feat":   (pipe(g, l),        ("feat",),                     True),
        "K_tuning": (pipe(g, l),        ("tuning",),                   False),
    }


def jac(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


def run_one(acc, spec, append):
    Z = pd.read_pickle(D / f"expr_{acc}.pkl")
    y = pd.read_csv(D / f"labels_{acc}.tsv", sep="\t", index_col=0)["y"].values
    X, probes, ids = Z.values, np.array(Z.columns), np.array(Z.index)
    folds = splits(y, "loo")
    n, lp = len(y), spec["l_published"]

    cache = D / f"runs_{acc}"
    cache.mkdir(exist_ok=True)
    runs = []
    for name, (p, leaky, nested) in conditions(spec).items():
        f = cache / f"{name}.pkl"
        if f.exists():
            r = pd.read_pickle(f)
        else:
            r = oof(p, X, y, folds, leaky, seed=0, nested=nested, n_jobs=N_JOBS)
            r.update(condition=name, seed=0)
            pd.to_pickle(r, f)
        runs.append(r)
        print(f"{acc} {name:10s} correct={int((r['pred'] == r['y']).sum())}/{n} "
              f"L={sorted({c.get('feat__n_components', lp) for c in r['params']})}", flush=True)

    print(f"  {acc}: writing metrics and predictions", flush=True)
    record("P1287", runs, "binary", dataset=acc, model=MODEL, ids=ids,
           suffix="" if acc == "GSE45114" else f"_{acc}", append=append)

    print(f"  {acc}: resubstitution and selection statistics", flush=True)
    # the published analysis recomputed on all samples, with no cross-validation at all
    s = SelectOutliers().fit(X, y)
    F = PCLoadings(lp).fit(S := s.transform(X)).transform(S)
    resub = float((LDA(PRIOR).fit(F, y).predict(F) == y).mean())

    full = set(np.flatnonzero(s.mask_))
    sel_rows = []
    for r in runs:
        v = [x for x in r["selected"] if x is not None]
        if not v:
            continue
        sel_rows.append(dict(dataset=acc, condition=r["condition"],
                             n_median=float(np.median([len(x) for x in v])),
                             n_min=min(len(x) for x in v), n_max=max(len(x) for x in v),
                             jaccard_to_full=float(np.mean([jac(x, full) for x in v])),
                             jaccard_between_folds=float(np.mean([jac(a, b) for i, a in enumerate(v)
                                                                  for b in v[i + 1:]])) if len(v) > 1 else 1.0))
    print(f"  {acc}: paired bootstrap (about ten minutes)", flush=True)
    acc_n = {r["condition"]: int((r["pred"] == r["y"]).sum()) for r in runs}
    out = dict(
        dataset=acc, kind=spec["kind"], n_samples=n, n_tumour=int((y == 1).sum()),
        n_control=int((y == 0).sum()), n_probes=X.shape[1],
        n_selected_all_samples=int(s.mask_.sum()), published_n_selected=spec["published_selected"],
        omega_all_samples=[int(k + 1) for k in s.omega_],
        pc_loading_t_pvalues={f"PC{k + 1}": float(s.pc_p_[k]) for k in range(min(8, len(s.pc_p_)))},
        published_confusion_pred_by_true=spec["published_confusion"],
        published_correct=spec["published_correct"], published_accuracy=spec["published_correct"] / n,
        published_L=lp, L_grid=spec["l_grid"], resubstitution_accuracy=resub, correct=acc_n,
        confusion_pred_by_true={r["condition"]: [[int(((r["y"] == a) & (r["pred"] == b)).sum())
                                                 for a in (0, 1)] for b in (0, 1)] for r in runs},
        chosen_L={r["condition"]: sorted({c.get("feat__n_components", lp) for c in r["params"]})
                  for r in runs},
        accuracy={c: v / n for c, v in acc_n.items()},
        auroc={r["condition"]: float(evaluate(r["y"], r["score"], r["pred"])["auroc"]) for r in runs},
        delta_A_minus_B_pp=100 * float((acc_n["A"] - acc_n["B"]) / n),
        delta_A0_minus_B_pp=100 * float((acc_n["A0"] - acc_n["B"]) / n),
        delta_A_minus_C_pp={g: 100 * float((acc_n["A"] - acc_n[f"C_{g}"]) / n)
                            for g in ("select", "feat", "tuning")},
        ci_A_vs_B={m: [round(v, 6) for v in paired_ci(runs, m)] for m in ("accuracy", "auroc")},
        condition_labels=LABELS,
        selected_probes_all_samples=sorted(probes[s.mask_].tolist()),
    )
    out["interaction_pp"] = round(out["delta_A_minus_B_pp"] - sum(out["delta_A_minus_C_pp"].values()), 3)
    return out, sel_rows


def main(accessions=None):
    results, sel = {}, []
    for i, acc in enumerate(accessions or DATASETS):
        o, rows = run_one(acc, DATASETS[acc], append=i > 0)
        results[acc] = o
        sel += rows
    pd.DataFrame(sel).to_csv(ROOT / "results/reproduction/P1287_selection.tsv", sep="\t", index=False,
                             float_format="%.4g")
    (ROOT / "studies/P1287/results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({a: {k: v for k, v in o.items() if k != "selected_probes_all_samples"}
                      for a, o in results.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
