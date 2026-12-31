"""N0084: the enONE normalisation and the age-correlation pre-selection moved inside the fold.

Evaluation set and scheme are the paper's: leave-one-out over the 35 subjects of the discovery cohort, the
cohort assignment taken from the authors' own metadata.csv. The 26 validation-cohort subjects are never
evaluated; they belong to the fit in every condition, so the only thing that changes between A and B is
whether the held-out subject's own libraries and age were used to build the features.

  A0 / A          the published order: both steps on all 61 aging-cohort subjects. The authors' split and
                  order are reproduced exactly, so A0 and A are the same run and both names are written.
  B               both steps on the 60 subjects other than the one being predicted.
  C_norm / K_sel  normalisation inside the fold, age correlation still on all 61.
  C_sel  / K_norm age correlation inside the fold, normalisation still on all 61.

The metric is the paper's: "median absolute error (MAE; unit, years)", reported here as `medae`.
Sign convention of the plan for error metrics: Delta = B - A.

alpha and lambda are chosen once per condition by leave-one-out over the discovery cohort, which is what the
authors did (a caret LOOCV grid search, `glmNetFit` in Analysis/helper.R, over this same grid) and is applied
identically in every condition, so it cannot move A against B. It is recorded in notes.md as a shared
optimism, not as the leak under test.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from joblib import Parallel, delayed
from rba4 import Pipe, Stage, evaluate, record, paired_ci
from pipeline import EnONENorm, AgeCorrelation, enet_grid

D = Path("/data/rba4/processed/N0084")
CACHE = Path("/data/rba4/processed/N0084/genesets")
N_JOBS = int(os.environ.get("N0084_JOBS", 5))
ALPHAS = [0.01, 0.05, 0.1, 0.5, 1.0]
LAMBDAS = [round(float(x), 4) for x in np.linspace(0.1, 10, 10)]
# condition -> (normalisation fitted on all subjects?, age correlation fitted on all subjects?)
CONDS = {"A0": (True, True), "A": (True, True), "B": (False, False),
         "C_norm": (False, True), "K_sel": (False, True),
         "C_sel": (True, False), "K_norm": (True, False)}


def load():
    C = pd.read_pickle(D / "counts.pkl")                     # genes x libraries
    lib = pd.read_csv(D / "libraries.tsv", sep="\t")
    bt = pd.read_csv(D / "gene_biotype.tsv", sep="\t")
    exclude = sorted(set(bt.loc[bt.biotype.isin(["rRNA", "TEC"]), "gene"]) & set(C.index))
    sub = lib.drop_duplicates("sample.id").reset_index(drop=True)
    g = np.array(C.index)
    E = C[[f"{s}.Enrich" for s in sub["sample.id"]]].T.to_numpy(float)
    I = C[[f"{s}.Input" for s in sub["sample.id"]]].T.to_numpy(float)
    X = np.hstack([np.arange(len(sub), dtype=float)[:, None], E, I])
    return X, g, sub, exclude


def one_fold(norm_all, i, X, genes, sub, exclude, y):
    """Fit the normalisation once for this (scope, held-out subject) and predict with both selection scopes."""
    n_genes = (X.shape[1] - 1) // 2
    tr = np.setdiff1d(np.arange(len(y)), [i])
    cache = str(CACHE / "all") if norm_all else str(CACHE / f"wo_{i}")
    nz = EnONENorm(genes=genes, agegroup=sub["age_group"].to_numpy(), exclude=exclude, k=4,
                   cache=cache, n_genes=n_genes)
    nz.fit(X if norm_all else X[tr])
    base = nz.transform(X)
    n_nad = int(nz.nad_mask_.sum())
    out = {}
    for sel_all in (True, False):
        s = AgeCorrelation(n_nad=n_nad)
        s.fit(base if sel_all else base[tr], y if sel_all else y[tr])
        Xtr, Xte = s.transform(base[tr]), s.transform(base[[i]])
        pr, ns = enet_grid(Xtr, y[tr], Xte, ALPHAS, LAMBDAS)
        for k, v in pr.items():
            out[(sel_all,) + k] = float(v[0])
        out[("ncoef", sel_all)] = ns
        out[("nsel", sel_all)] = int(s.get_support().sum())
        out[("fallback", sel_all)] = bool(s.fallback_)
    return dict(preds=out, n_nad=n_nad, n_genes_kept=len(nz.keep_), n_features=int(base.shape[1] - 1))


def main():
    X, genes, sub, exclude = load()
    y = sub["age"].to_numpy(float)
    disc = np.flatnonzero(sub["cohort.group"].to_numpy() == "Discovery")
    ids = sub["sample.id"].to_numpy()
    print("subjects", len(y), "discovery", len(disc), "genes", (X.shape[1] - 1) // 2, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    keys = [(na, int(i)) for na in (True, False) for i in disc]
    res = dict(zip(keys, Parallel(N_JOBS, verbose=5)(
        delayed(one_fold)(na, i, X, genes, sub, exclude, y) for na, i in keys)))

    runs, info = [], {"tuned": {}}
    for c, (norm_all, sel_all) in CONDS.items():
        ks = [(norm_all, int(i)) for i in disc]
        best, bestv = None, np.inf
        for a in ALPHAS:
            for l in LAMBDAS:
                pr = np.array([res[k]["preds"][(sel_all, a, l)] for k in ks])
                v = float(np.median(np.abs(pr - y[disc])))
                if v < bestv:
                    best, bestv = (a, l), v
        pr = np.array([res[k]["preds"][(sel_all, best[0], best[1])] for k in ks])
        runs.append(dict(index=disc, y=y[disc], score=pr, pred=pr, fold=np.arange(len(disc)),
                         params=[{"alpha": best[0], "lambda": best[1]}] * len(disc),
                         selected=[None] * len(disc), condition=c, seed=0))
        info["tuned"][c] = {"alpha": best[0], "lambda": best[1],
                            "n_coef_median": float(np.median([res[k]["preds"][("ncoef", sel_all)][best]
                                                              for k in ks]))}
    record("N0084", runs, "regression", dataset="GSE226636 aging cohort",
           model="elastic net on NAD modification and transcript features", ids=ids)
    info["per_condition"] = {r["condition"]: {k: (float(v) if v == v else None) for k, v in
                                              evaluate(r["y"], r["score"], r["pred"], "regression").items()}
                             for r in runs}
    info["n_genes_kept"] = {"all": res[(True, int(disc[0]))]["n_genes_kept"],
                            "median_in_fold": int(np.median([v["n_genes_kept"] for k, v in res.items()
                                                             if not k[0]]))}
    info["n_nad"] = {"all": res[(True, int(disc[0]))]["n_nad"],
                     "min_in_fold": int(min(v["n_nad"] for k, v in res.items() if not k[0])),
                     "max_in_fold": int(max(v["n_nad"] for k, v in res.items() if not k[0]))}
    info["n_preselected"] = {
        f"norm_all={na},sel_all={sa}": float(np.median([res[(na, int(i))]["preds"][("nsel", sa)] for i in disc]))
        for na in (True, False) for sa in (True, False)}
    info["selection_fallbacks"] = int(sum(v["preds"][("fallback", sa)] for v in res.values()
                                          for sa in (True, False)))
    info["ci_A_vs_B"] = {m: list(map(float, paired_ci(runs, m, "regression")))
                         for m in ("medae", "mae", "rmse", "pearson")}
    (ROOT / "studies/N0084/results.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
