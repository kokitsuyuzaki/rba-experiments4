"""Reproduce P1287 (HCC mRNA, GSE45114) and move its fitting steps inside the cross-validation.

The out-of-fold predictions of every condition are cached in /data/rba4/processed/P1287/runs.pkl, so the
summary can be rebuilt without rerunning the conditions (delete the file to force a rerun).

Conditions (leave-one-out, deterministic, one seed):
  A0  the published analysis: both PCAs and the choice of Omega on all 49 samples, L fixed at the
      published 4, class priors fixed at 1/2 (prior = rep(1/2,2) in Section 3.5)
  A   same order of operations, but L is chosen by the same trial-and-error the paper describes, i.e.
      by maximising the leave-one-out accuracy that is also the reported number (L6)
  B   probe selection, both PCAs, the choice of Omega and the choice of L all inside the fold, with L
      chosen by an inner stratified 5-fold cross-validation of the 48 training samples
  C_x only step x moved inside the fold; K_x only step x left on all samples
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci       # noqa: E402
from pipeline import SelectOutliers, PCLoadings, LDA, accuracy_scorer, basis, loadings  # noqa: E402

D = Path("/data/rba4/processed/P1287")
DATASET, MODEL = "GSE45114", "LDA on the first L PC loadings"
L_GRID = list(range(1, 11))        # the paper only says "found by trial-and-error"; range is this audit's assumption
L_PUBLISHED = 4                    # Table 3, HCC mRNA
PRIOR = [0.5, 0.5]                 # prior = rep(1/2,2)
N_JOBS = 16


def pipe(grid=True, n_components=L_PUBLISHED):
    return Pipe([Stage("select", SelectOutliers(), leak="L1"),
                 Stage("feat", PCLoadings(n_components), leak="L3")],
                LDA(PRIOR),
                grid={"feat__n_components": L_GRID} if grid else {},
                scorer=accuracy_scorer, inner=5)


# condition -> (pipeline, stages fitted on all 49 samples, nested inner CV for L)
CONDS = {
    "A0":        (pipe(grid=False), ("select", "feat"), False),
    "A":         (pipe(),           ("select", "feat", "tuning"), False),
    "B":         (pipe(),           (),                           True),
    "C_select":  (pipe(),           ("feat", "tuning"),            False),
    "C_feat":    (pipe(),           ("select", "tuning"),          False),
    "C_tuning":  (pipe(),           ("select", "feat"),            True),
    "K_select":  (pipe(),           ("select",),                   True),
    "K_feat":    (pipe(),           ("feat",),                     True),
    "K_tuning":  (pipe(),           ("tuning",),                   False),
}
LABELS = {
    "A0": "published: all on 49 samples, L = 4",
    "A": "all on 49 samples, L by the reported leave-one-out",
    "B": "everything inside the fold, L by inner CV",
    "C_select": "only the probe selection inside the fold",
    "C_feat": "only the second PCA inside the fold",
    "C_tuning": "only the choice of L inside the fold",
    "K_select": "only the probe selection on all samples",
    "K_feat": "only the second PCA on all samples",
    "K_tuning": "only the choice of L on the reporting CV",
}


def main():
    Z = pd.read_pickle(D / "expr.pkl")
    y = pd.read_csv(D / "labels.tsv", sep="\t", index_col=0)["y"].values
    X, probes, ids = Z.values, np.array(Z.columns), np.array(Z.index)
    folds = splits(y, "loo")

    cache = D / "runs.pkl"
    if cache.exists():
        runs = pd.read_pickle(cache)
    else:
        runs = []
        for name, (p, leaky, nested) in CONDS.items():
            r = oof(p, X, y, folds, leaky, seed=0, nested=nested, n_jobs=N_JOBS)
            r.update(condition=name, seed=0)
            runs.append(r)
            print(f"{name:10s} correct={int((r['pred'] == r['y']).sum())}/{len(y)} "
                  f"L={sorted({c.get('feat__n_components', L_PUBLISHED) for c in r['params']})}", flush=True)
        pd.to_pickle(runs, cache)

    record("P1287", runs, "binary", dataset=DATASET, model=MODEL, ids=ids)

    # the published analysis recomputed on all 49 samples, with no cross-validation at all
    s = SelectOutliers().fit(X, y)
    S = s.transform(X)
    f = PCLoadings(L_PUBLISHED).fit(S)
    F = f.transform(S)
    resub = float((LDA(PRIOR).fit(F, y).predict(F) == y).mean())

    d, Vt = basis(X)
    pc_p = {f"PC{k + 1}": float(s.pc_p_[k]) for k in range(min(8, len(s.pc_p_)))}

    def jac(a, b):
        return len(set(a) & set(b)) / len(set(a) | set(b))

    full = set(np.flatnonzero(s.mask_))
    sel_rows = []
    for r in runs:
        v = [x for x in r["selected"] if x is not None]
        if not v:
            continue
        sel_rows.append(dict(condition=r["condition"], n_median=float(np.median([len(x) for x in v])),
                             n_min=min(len(x) for x in v), n_max=max(len(x) for x in v),
                             jaccard_to_full=float(np.mean([jac(x, full) for x in v])),
                             jaccard_between_folds=float(np.mean([jac(a, b) for i, a in enumerate(v)
                                                                 for b in v[i + 1:]])) if len(v) > 1 else 1.0))
    pd.DataFrame(sel_rows).to_csv(ROOT / "results/reproduction/P1287_selection.tsv", sep="\t",
                                  index=False, float_format="%.4g")

    acc = {r["condition"]: int((r["pred"] == r["y"]).sum()) for r in runs}
    cm = {r["condition"]: [[int(((r["y"] == a) & (r["pred"] == b)).sum()) for a in (0, 1)] for b in (0, 1)]
          for r in runs}
    out = dict(
        dataset=DATASET, n_samples=len(y), n_tumour=int((y == 1).sum()), n_control=int((y == 0).sum()),
        n_probes=X.shape[1], n_selected_all_samples=int(s.mask_.sum()),
        omega_all_samples=[int(k + 1) for k in s.omega_], pc_loading_t_pvalues=pc_p,
        published_n_selected=269, published_confusion_pred_by_true=[[25, 4], [0, 20]],
        published_correct_of_49=45, published_accuracy=45 / 49, published_L=L_PUBLISHED,
        resubstitution_accuracy=resub, correct_of_49=acc, confusion_pred_by_true=cm,
        chosen_L={r["condition"]: sorted({c.get("feat__n_components", L_PUBLISHED) for c in r["params"]})
                  for r in runs},
        accuracy={r["condition"]: acc[r["condition"]] / len(y) for r in runs},
        auroc={r["condition"]: float(evaluate(r["y"], r["score"], r["pred"])["auroc"]) for r in runs},
        delta_A_minus_B_pp=100 * float((acc["A"] - acc["B"]) / len(y)),
        delta_A0_minus_B_pp=100 * float((acc["A0"] - acc["B"]) / len(y)),
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc")},
        condition_labels=LABELS, L_grid=L_GRID,
        selected_probes_all_samples=sorted(probes[s.mask_].tolist()),
    )
    (ROOT / "studies/P1287/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "selected_probes_all_samples"}, indent=1))


if __name__ == "__main__":
    main()
