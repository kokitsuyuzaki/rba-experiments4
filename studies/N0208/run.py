"""N0208: separate the ComBat harmonisation (L2) from the choice of algorithm pair on the reported AUC (L6).

The paper harmonises the training series (GSE32863) together with all seven validation series with ComBat and
then picks the winning pair out of 113 algorithm combinations "by calculating the Area Under the Receiver
Operating Characteristic Curve (AUC) for each algorithm across all datasets".  Two things therefore cross
from the validation samples into the fitted model: the harmonisation, and the choice of model.

The authors' own split (GSE32863 -> seven validation series) cannot carry condition B, because ComBat has no
out-of-sample extension for a batch that is absent from the fitting rows: with GSE32863 alone as the training
set there is no honest way to place the seven other series in its space.  A and B therefore share a pooled
stratified 10-fold cross-validation over the merged cohort, in which every series contributes rows to both
sides of every fold; the authors' split is reported separately as condition A0.

The differential-expression step is fitted on the GSE32863 rows of the fold's training set in every
condition, because in the paper's own design GSE32863 *is* the training set and that step is not a leak.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci
from rba4.core import transform_fold, seeded, set_params, configs
from sklearn import metrics as M
from pipeline import ComBatKeep, DEGSelect, Selector, Model

D = Path("/data/rba4/processed/N0208")
TRAIN = "GSE32863"
SEEDS = range(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5)
NJOBS = 4
K_CORE = 4                      # the paper reports four core genes
GRID = {"sel__kind": ["rf", "lasso", "ridge"], "est__kind": ["rf", "nb", "svm", "lda"]}


def auroc(y, s): return M.roc_auc_score(y, s)


def build():
    Z = pd.read_pickle(D / "merged.pkl"); S = pd.read_csv(D / "samples.tsv", sep="\t", index_col=0).loc[Z.index]
    series = sorted(S.series.unique()); code = {g: float(i) for i, g in enumerate(series)}
    X = np.hstack([S.series.map(code).values[:, None], Z.values.astype(float)])
    return X, S.label.values.astype(int), S, np.array(Z.columns), code


def pipe(train_code):
    return Pipe([Stage("combat", ComBatKeep(n_cov=0), leak="L2"),
                 Stage("deg", DEGSelect(train_batch=train_code), leak=""),
                 Stage("sel", Selector(k=K_CORE), leak="")],
                Model(), grid=GRID, scorer=auroc, inner=3)


def main():
    X, y, S, genes, code = build()
    p = pipe(code[TRAIN])
    print(f"samples {X.shape[0]}  genes {X.shape[1]-1}  LUAD {y.sum()}  normal {(y==0).sum()}", flush=True)

    # ---- A0: the authors' split, their order of operations -------------------------------------------
    tr = np.flatnonzero((S.series == TRAIN).values)
    te = np.flatnonzero((S.series != TRAIN).values)
    a0 = {}
    for cfg in configs(GRID):
        q = set_params(p, cfg)
        Xtr, ytr, Xte, fitted = transform_fold(q, X, y, tr, te, leaky={"combat"}, seed=0)
        e = seeded(q.est, 0).fit(Xtr, ytr); s = e.predict_proba(Xte)[:, 1]
        per = {g: float(M.roc_auc_score(y[te][(S.series.values[te] == g)], s[S.series.values[te] == g]))
               for g in sorted(S.series.unique()) if g != TRAIN}
        # the training series' own AUC, as the paper reports it for the training set as well
        str_ = e.predict_proba(Xtr)[:, 1]
        per[TRAIN] = float(M.roc_auc_score(ytr, str_))
        name = f"{cfg['sel__kind']}+{cfg['est__kind']}"
        a0[name] = dict(per_dataset=per, mean_auc=float(np.mean(list(per.values()))),
                        pooled_validation_auc=float(M.roc_auc_score(y[te], s)),
                        n_deg=int(dict(fitted)["deg"].get_support().sum()),
                        core_genes=sorted(genes[dict(fitted)["deg"].get_support()][dict(fitted)["sel"].get_support()].tolist()))
        print(f"A0 {name:12s} mean AUC over the 8 datasets {a0[name]['mean_auc']:.4f} "
              f"(pooled validation {a0[name]['pooled_validation_auc']:.4f}, {a0[name]['n_deg']} DEGs) "
              f"{a0[name]['core_genes']}", flush=True)
    best = max(a0, key=lambda k: a0[k]["mean_auc"])
    print("A0 winner by mean AUC across all datasets:", best, a0[best]["mean_auc"], flush=True)

    # ---- A, B and the per-step conditions ------------------------------------------------------------
    CONDS = {"A": {"combat", "tuning"}, "B": set(), "C_combat": {"tuning"}, "C_tuning": {"combat"}}
    ALIAS = {"K_tuning": "C_combat", "K_combat": "C_tuning"}   # identical by construction with two stages
    runs = []
    for name, leaky in CONDS.items():
        for s in SEEDS:
            t0 = time.time()
            r = oof(p, X, y, splits(y, "stratified", 10, s), leaky, seed=s,
                    nested=("tuning" not in leaky), n_jobs=NJOBS)
            r.update(condition=name, seed=s); runs.append(r)
            print(f"{name:9s} seed {s}  AUROC {evaluate(r['y'], r['score'], r['pred'])['auroc']:.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
    for alias, src in ALIAS.items():
        for r in [r for r in runs if r["condition"] == src]:
            runs.append({**r, "condition": alias})

    record("N0208", runs, "binary", dataset="eight GEO LUAD series, merged",
           model="selector + classifier pair, chosen by AUC", ids=np.array(S.index))

    tab = {}
    for c in list(CONDS) + list(ALIAS):
        v = [evaluate(r["y"], r["score"], r["pred"]) for r in runs if r["condition"] == c]
        tab[c] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
    chosen = {c: pd.Series([f"{d['sel__kind']}+{d['est__kind']}" for r in runs if r["condition"] == c
                            for d in r["params"]]).value_counts().to_dict() for c in list(CONDS)}
    out = dict(n_samples=int(X.shape[0]), n_genes=int(X.shape[1] - 1),
               n_luad=int(y.sum()), n_normal=int((y == 0).sum()),
               seeds=len(list(SEEDS)), grid={k: v for k, v in GRID.items()}, k_core_genes=K_CORE,
               published_value=1.00,
               published_claim="The RF + NaiveBayes model demonstrated superior performance, achieving a mean AUC of 100%",
               A0=a0, A0_best=best,
               conditions=tab,
               delta_A_minus_B_pp={m: 100 * (tab["A"][m] - tab["B"][m]) for m in ("auroc", "accuracy")},
               delta_A_minus_C_pp={c: {m: 100 * (tab["A"][m] - tab[c][m]) for m in ("auroc", "accuracy")}
                                   for c in ("C_combat", "C_tuning")},
               ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("auroc", "accuracy")},
               ci_A_vs_C_combat={m: list(map(float, paired_ci(runs, m, b="C_combat"))) for m in ("auroc",)},
               ci_A_vs_C_tuning={m: list(map(float, paired_ci(runs, m, b="C_tuning"))) for m in ("auroc",)},
               chosen_pairs=chosen)
    (ROOT / "studies/N0208/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "A0"}, indent=1))


if __name__ == "__main__":
    main()
