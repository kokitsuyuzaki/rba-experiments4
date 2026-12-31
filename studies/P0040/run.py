"""P0040: reproduce the paper's screen-then-model pipeline and move the fitted steps inside the cross-validation.

Conditions (see docs/analysis_plan.md):
  A            the paper's order: per-gene z-scores and the covariate-adjusted Cox screen both fitted on all 487
               patients and all their survival outcomes, FDR fixed at the published 6%
  B            both steps fitted inside the outer training set only
  C_screen     only the screen moved inside the fold         K_screen   only the screen still on all samples
  C_scale      only the z-scores moved inside the fold       K_scale    only the z-scores still on all samples
  A_fdrchoice  as A, and the FDR threshold (1..6%) also chosen by the same cross-validation that is reported (L6)
  B_fdrchoice  everything inside the fold, the threshold chosen by an inner cross-validation of the training set
  D            the paper's baseline model: the clinical/molecular covariates alone in a Cox model

Published anchors (Table 3): canonical subgroup baseline C-index 0.690 / IBS 0.160, baseline + gene signature
0.800 / 0.115; model without LCA and MYC/MYCN amplification 0.633 / 0.166 and 0.797 / 0.118.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, run_conditions, record, paired_ci, summarise, transform_fold
from rba4.core import seeded
from pipeline import ScreenCox, ZScoreGenes, CoxnetCV, CoxPH, _cindex, bh

D = Path("/data/rba4/processed/P0040")
SEEDS = range(int(os.environ.get("P0040_SEEDS", 5)))    # 5 rather than 20 repetitions: one repetition of
                           # B_fdrchoice takes more than 10 min, which the plan (section 6) allows to be reduced
K = int(os.environ.get("P0040_K", 10))                     # "Each method is evaluated under a 10 fold cross validation design"
FDR = 0.06                 # "the 6% FDR Elastic Net model was selected as the final modeling strategy"
GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
INNER = int(os.environ.get("P0040_INNER", 3))              # inner folds for the honest FDR choice
NJOBS = int(os.environ.get("P0040_JOBS", 10))               # one worker per outer fold; the machine is shared

PRIMARY = "canonical_noamp"   # the covariate set closest to the paper's Model 1B; its predictions are
                             # written to results/predictions/P0040.tsv.gz, the path the study contract checks
COVSETS = {
    # closest reproducible form of the paper's Model 1 (canonical subgroup); MYC/MYCN amplification is not
    # recoverable from public data, see meta.yaml
    "canonical_noamp": ["age_lt3", "met", "sg_Group3", "sg_Group4", "sg_WNT", "lca"],
    # exactly the paper's "Model without histology (LCA) and MYC/MYCN amplification"
    "nodisease": ["age_lt3", "met", "sg_Group3", "sg_Group4", "sg_WNT"],
}
PUBLISHED = {"canonical_noamp": dict(baseline_cindex=0.690, baseline_ibs=0.160, signature_cindex=0.800, signature_ibs=0.115,
                                     note="Table 3, Model 1A / Model 1B; our covariates omit MYC/MYCN amplification"),
             "nodisease": dict(baseline_cindex=0.633, baseline_ibs=0.166, signature_cindex=0.797, signature_ibs=0.118,
                               note="Table 3, 'Model without histology (LCA) and MYC/MYCN amplification'")}

cl = pd.read_csv(D / "clinical.tsv", sep="\t", index_col=0)
EX = pd.read_pickle(D / "expr.pkl").loc[cl.index]
genes = np.array(EX.columns); ids = np.array(cl.index)
y = cl[["time", "event"]].values.astype(float)
ann = pd.read_csv(D / "gene_annotation.tsv", sep="\t", index_col=0)

scorer = lambda yt, s: _cindex(yt, s)


def build(cov, fdr=FDR, grid=False):
    n = len(cov)
    p = Pipe([Stage("scale", ZScoreGenes(n), leak="L2"), Stage("screen", ScreenCox(n, fdr), leak="L1")],
             CoxnetCV(l1_ratio=0.5), scorer=scorer)
    if grid:
        p.grid = {"screen__fdr": GRID}
        p.inner = INNER            # the paper has no inner loop at all, so any value here is an assumption
    return p


def ibs_of(pipe, X, yy, leaky, seeds, times):
    """Pooled out-of-fold integrated Brier score, the paper's primary metric."""
    from sksurv.metrics import integrated_brier_score
    from sksurv.util import Surv
    allS = Surv.from_arrays(yy[:, 1].astype(bool), yy[:, 0])
    out = []
    for sd in seeds:
        P = np.zeros((len(yy), len(times)))
        for tr, te in splits(yy, "kfold", K, sd):
            Xtr, ytr, Xte, _ = transform_fold(pipe, X, yy, tr, te, frozenset(leaky), sd)
            e = seeded(pipe.est, sd).fit(Xtr, ytr)
            P[te] = e.survival_function(Xtr, ytr, Xte, times)
        out.append(float(integrated_brier_score(allS, allS, np.clip(P, 1e-8, 1 - 1e-8), times)))
    return float(np.mean(out)), out


summary = {}
for dsname, cov in COVSETS.items():
    t0 = time.time()
    X = np.hstack([cl[cov].values.astype(float), EX.values])
    ncov = len(cov)

    runs = run_conditions(build(cov), X, y, "kfold", k=K, seeds=SEEDS, n_jobs=NJOBS)

    gp = build(cov, grid=True)
    for name, leaky, nested in [("A_fdrchoice", ("scale", "screen", "tuning"), False), ("B_fdrchoice", (), True)]:
        for sd in SEEDS:
            r = oof(gp, X, y, splits(y, "kfold", K, sd), leaky, seed=sd, nested=nested, n_jobs=NJOBS)
            r.update(condition=name, seed=sd); runs.append(r)

    base = Pipe([], CoxPH())
    for sd in SEEDS:
        r = oof(base, X[:, :ncov], y, splits(y, "kfold", K, sd), (), seed=sd, nested=False, n_jobs=NJOBS)
        r.update(condition="D", seed=sd); runs.append(r)

    tab = record("P0040", runs, task="survival", dataset=dsname, model="ElasticNet-Cox (6% FDR screen)",
                 ids=ids, suffix="" if dsname == PRIMARY else "_" + dsname, append=True)

    # ---- integrated Brier score for the conditions the paper reports -------------------------------------------
    ev = np.sort(y[y[:, 1] == 1, 0])
    times = np.linspace(ev[0] + 1e-6, np.percentile(ev, 95), 50)
    ibs = {}
    ibs["A"], _ = ibs_of(build(cov), X, y, ("scale", "screen"), SEEDS, times)
    ibs["B"], _ = ibs_of(build(cov), X, y, (), SEEDS, times)
    ibs["D"], _ = ibs_of(Pipe([], CoxPH()), X[:, :ncov], y, (), SEEDS, times)

    # ---- diagnostics -------------------------------------------------------------------------------------------
    full = ScreenCox(ncov, FDR).fit(X, y)
    nsel_all = int(full.mask_.sum()) - ncov
    est_all = CoxnetCV(0.5).fit(full.transform(X), y)
    panel = np.flatnonzero(full.mask_[ncov:])[est_all.coef_[ncov:] != 0]
    sym = ann.loc[genes[panel], "HGNC_symbol_from_ensemblv77"].astype(str).tolist()

    byc = {}
    for c in sorted({r["condition"] for r in runs}):
        v = [s for r in runs if r["condition"] == c for s in r["selected"] if s is not None]
        if v:
            byc[c] = dict(n_median=float(np.median([len(s) - ncov for s in v])), n_min=int(min(len(s) for s in v)) - ncov,
                          n_max=int(max(len(s) for s in v)) - ncov)
    jac = []
    v = [s for r in runs if r["condition"] == "B" for s in r["selected"] if s is not None]
    F = set(np.flatnonzero(full.mask_))
    jac = float(np.mean([len(set(s) & F) / len(set(s) | F) for s in v])) if v else None

    # record(append=True) returns the whole accumulated table, so keep this covariate set's rows only
    piv = tab[tab.dataset == dsname].pivot_table(index="condition", columns="metric", values="value", aggfunc="mean")
    cx = piv["cindex"].to_dict()
    summary[dsname] = dict(
        n=len(y), n_events=int(y[:, 1].sum()), n_covariates=ncov, n_genes=X.shape[1] - ncov,
        published=PUBLISHED[dsname], seeds=len(list(SEEDS)), folds=K,
        cindex=cx, ibs=ibs, genes_selected_all_samples_at_6pct=nsel_all,
        elastic_net_panel_size_all_samples=int(len(panel)), elastic_net_panel_symbols=sorted(sym),
        genes_per_fold=byc, mean_jaccard_B_vs_all_samples=jac,
        delta_A_minus_B_cindex=cx.get("A", np.nan) - cx.get("B", np.nan),
        ci_A_vs_B_cindex=[float(x) for x in paired_ci(runs, "cindex", task="survival", a="A", b="B")],
        ci_Afdr_vs_Bfdr_cindex=[float(x) for x in paired_ci(runs, "cindex", task="survival", a="A_fdrchoice", b="B_fdrchoice")],
        ci_A_vs_D_cindex=[float(x) for x in paired_ci(runs, "cindex", task="survival", a="A", b="D")],
        ci_B_vs_D_cindex=[float(x) for x in paired_ci(runs, "cindex", task="survival", a="B", b="D")],
        fdr_chosen_on_reporting_cv=sorted({tuple(sorted(p.items()))[0][1] for r in runs if r["condition"] == "A_fdrchoice" for p in r["params"]}),
        fdr_chosen_in_inner_cv=pd.Series([list(p.values())[0] for r in runs if r["condition"] == "B_fdrchoice" for p in r["params"]]).value_counts().to_dict(),
        runtime_s=round(time.time() - t0, 1))
    print(dsname, json.dumps({k: v for k, v in summary[dsname].items() if k != "elastic_net_panel_symbols"}, indent=1, default=str))

(Path(__file__).parent / "results.json").write_text(json.dumps(summary, indent=1, default=str))
