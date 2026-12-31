"""N0080 — positive control: the authors published the apparent, the nested and the bootstrap-corrected estimate.

Conditions
  A0        the published analysis: the whole pipeline fitted on all 290 patients and the risk score
            evaluated on the same 290 (the paper's "apparent" C-index, 0.752)
  A         the paper's order of operations on a ten-fold outer split: the z-score, the univariate Cox
            screen and the penalty all come from the whole cohort, the LASSO and the multivariable Cox
            coefficients are fitted in the training fold  (= the authors' own "Arm P")
  B         everything inside the training fold, the penalty re-selected by an inner ten-fold CV
            (= the authors' own "Arm N1", their primary cross-validated estimate)
  C_<step>  A with one step corrected;  K_<step>  B with one step put back on all samples
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from joblib import Parallel, delayed
from lifelines.utils import concordance_index
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci
from pipeline import ZScoreImpute, CoxScreen, LassoCox, LAM_PUBLISHED, LAMS

D = Path("/data/rba4/processed/N0080")
SEEDS = [20261011 + r for r in range(5)]      # the authors' BASE_SEED + rep, ten outer folds x five repeats
N_JOBS = 6

Xdf = pd.read_pickle(D / "expr.pkl")
S = pd.read_pickle(D / "surv.pkl")
X = Xdf.values
y = np.column_stack([S.OS_months.values, S.event.values.astype(float)])
genes = np.array(Xdf.columns)
ids = np.array(Xdf.index)
assert X.shape == (290, 187) and int(y[:, 1].sum()) == 71, (X.shape, y[:, 1].sum())


def pipe(lam_mode):
    return Pipe([Stage("zscore", ZScoreImpute(), leak="L2"),
                 Stage("screen", CoxScreen(alpha=0.05), leak="L1")],
                LassoCox(penalizer=LAM_PUBLISHED, lam_mode=lam_mode, lams=LAMS, inner_k=10))


# (pipeline, stages fitted on all 290 patients). "lam" is the penalty: "fixed" = the value chosen once in
# the whole cohort (lambda.1se = 0.070, the paper's L6 path), "inner" = re-selected inside the training fold.
CONDS = {
    "A":        ("fixed", ("zscore", "screen")),
    "B":        ("inner", ()),
    "C_zscore": ("fixed", ("screen",)),
    "C_screen": ("fixed", ("zscore",)),
    "C_lam":    ("inner", ("zscore", "screen")),
    "K_zscore": ("inner", ("zscore",)),
    "K_screen": ("inner", ("screen",)),
    "K_lam":    ("fixed", ()),
}


def job(name, seed):
    lam_mode, leaky = CONDS[name]
    t0 = time.time()
    r = oof(pipe(lam_mode), X, y, splits(y, "kfold", 10, seed), leaky, seed=seed, nested=False)
    r.update(condition=name, seed=seed, seconds=time.time() - t0)
    print(f"  {name:9s} seed {seed} {time.time() - t0:7.1f}s", flush=True)
    return r


if __name__ == "__main__":
    # ---------------- A0: the published apparent C-index, no split at all ----------------
    z = ZScoreImpute().fit(X); Z = z.transform(X)
    sc = CoxScreen(alpha=0.05).fit(Z, y); Zs = sc.transform(Z)
    est = LassoCox(penalizer=LAM_PUBLISHED, lam_mode="fixed").fit(Zs, y)
    risk = est.predict(Zs)
    cand = genes[sc.mask_]
    signature = [str(cand[i]) for i in est.sel_]
    apparent = float(concordance_index(y[:, 0], -risk, y[:, 1]))
    a0 = dict(index=np.arange(len(y)), y=y, score=risk, pred=risk,
              fold=np.zeros(len(y), int), params=[{}], selected=[np.flatnonzero(sc.mask_)],
              condition="A0", seed=0, seconds=0.0)
    print(f"A0 apparent C-index {apparent:.6f}; {len(cand)} candidates; signature {signature}", flush=True)

    # ---------------- A, B and the per-step conditions ----------------
    runs = Parallel(N_JOBS)(delayed(job)(c, s) for c in CONDS for s in SEEDS)
    runs = list(runs) + [a0]

    record("N0080", runs, "survival", dataset="TCGA-CESC", model="seven-gene VM LASSO-Cox score", ids=ids)

    # ---------------- summaries ----------------
    def fold_cindex(r):
        """Per-fold C-index; the paper reports the mean and SD of these (0.665 +- 0.098, 0.655 +- 0.131)."""
        v = []
        for f in np.unique(r["fold"]):
            m = r["fold"] == f
            if r["y"][m, 1].sum() > 0:
                try: v.append(concordance_index(r["y"][m, 0], -np.asarray(r["score"])[m], r["y"][m, 1]))
                except ZeroDivisionError: pass
        return v

    def fold_mean(r):
        v = fold_cindex(r)
        return float(np.mean(v)) if v else float("nan")

    def rank_pooled(r):
        rk = pd.Series(np.asarray(r["score"], float)).rank(pct=True).values
        return float(concordance_index(r["y"][:, 0], -rk, r["y"][:, 1]))

    per = {}
    for c in list(CONDS) + ["A0"]:
        rs = [r for r in runs if r["condition"] == c]
        fm = [fold_mean(r) for r in rs]
        allf = [v for r in rs for v in fold_cindex(r)]
        per[c] = dict(
            n_folds=len(allf),
            fold_cindex_sd=float(np.std(allf, ddof=1)) if len(allf) > 1 else float("nan"),
            pooled_oof_cindex=float(np.mean([evaluate(r["y"], r["score"], r["pred"], "survival")["cindex"] for r in rs])),
            rank_pooled_oof_cindex=float(np.mean([rank_pooled(r) for r in rs])),
            fold_mean_cindex=float(np.mean(fm)),
            fold_mean_sd_over_seeds=float(np.std(fm, ddof=1)) if len(fm) > 1 else float("nan"),
            n_candidates_median=float(np.median([len(s) for r in rs for s in r["selected"] if s is not None])),
            seconds=float(np.sum([r["seconds"] for r in rs])))
    out = dict(
        n_samples=int(len(y)), n_deaths=int(y[:, 1].sum()), n_genes=int(X.shape[1]),
        published=dict(apparent=0.752, nested=0.655, bootstrap_corrected=0.671,
                       simpler_tenfold=0.665, paired_difference=-0.009),
        authors_released=dict(apparent=0.7522927449378007, arm_P_published=0.6639817880077683,
                              arm_N1_nested_1se=0.6552392743582781, arm_N2_nested_min=0.673067912610046,
                              bootstrap_corrected=0.6710729434363214,
                              source="Supplementary_Code.zip 07_Supplementary_Code/results/"
                                     "结果_嵌套CV_汇总_20261106.csv and 结果_Bootstrap汇总_20261106_fixed.csv"),
        A0_apparent_cindex=apparent, n_candidate_genes=int(sc.mask_.sum()), signature=signature,
        candidates=[str(g) for g in cand], per_condition=per,
        delta_A_minus_B_cindex=per["A"]["pooled_oof_cindex"] - per["B"]["pooled_oof_cindex"],
        delta_A_minus_B_fold_mean=per["A"]["fold_mean_cindex"] - per["B"]["fold_mean_cindex"],
        ci_A_vs_B=dict(cindex=list(map(float, paired_ci(runs, "cindex", "survival")))),
        seeds=SEEDS, lams=list(LAMS), lam_published=LAM_PUBLISHED)
    inter = out["delta_A_minus_B_cindex"] - sum(per["A"]["pooled_oof_cindex"] - per[f"C_{s}"]["pooled_oof_cindex"]
                                               for s in ("zscore", "screen", "lam"))
    out["interaction_cindex"] = float(inter)
    (ROOT / "studies/N0080/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "candidates"}, indent=1))
