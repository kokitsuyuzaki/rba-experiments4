"""N0028: reproduce the 0.8:0.2 internal-validation AUC and move the fitted steps inside the training part.

Conditions (analysis_plan section 2): A = the paper's order (quantile normalisation, ComBat and the whole
gene-selection cascade fitted on all 153 samples, then the 0.8:0.2 split); B = all three fitted on the training
80 % only; C_<step> / K_<step> for each of the three. No A0: no code was released, so the authors' own split
cannot be rerun.

Reported metric: AUROC on the held-out fifth, pooled over the samples of each repetition (analysis_plan section 6).
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore", category=FutureWarning)
from rba4 import Pipe, Stage, run_conditions, record, paired_ci, summarise, evaluate
from pipeline import QuantileNorm, ComBatStage, HRGSelect, CaretSVM

D = Path("/data/rba4/processed/N0028")
E = pd.read_pickle(D / "combined.pkl")                      # 153 samples x 10997 genes, log2, merged by symbol
lab = pd.read_csv(D / "labels.tsv", sep="\t")
y, batch, ids = lab.y.values, lab.batch.values, lab["sample"].values
genes = np.array(E.columns)
deg83 = set(pd.read_csv(D / "deg_GSE83148.tsv", sep="\t")["gene"])
external = np.array([g in deg83 for g in genes])            # fixed CBI list, from a different cohort
X = np.hstack([batch[:, None].astype(float), E.values])     # column 0 = series code, consumed by ComBat

PUBLISHED_HRG = ["USP10", "ERAL1", "ECM1", "CTSD", "BRD4", "LCP2", "PLAUR", "NCKAP1L", "EGR2",
                 "GPR56", "GSN", "CDC42EP3", "FPR3", "ARL4C", "RCAN2", "AIM2", "GNMT", "SCD5"]
TASK, DATASET, MODEL, METRIC = "binary", "GSE56815+GSE56814", "SVM (radial) on the LASSO-selected HRGs", "auroc"

pipe = Pipe([Stage("qnorm", QuantileNorm(1), leak="L2"),
             Stage("combat", ComBatStage(), leak="L2"),
             Stage("select", HRGSelect(external=external), leak="L1")], CaretSVM())

SEEDS = range(20)
runs = run_conditions(pipe, X, y, "holdout", seeds=SEEDS, test_size=0.2, n_jobs=8)
record("N0028", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)

# --- the selection cascade on all 153 samples, i.e. the numbers the paper prints ---
Z = QuantileNorm(1).fit(X).transform(X)
Z = ComBatStage().fit(Z).transform(Z)
sel = HRGSelect(external=external).fit(Z, y)
chosen = sorted(genes[sel.mask_].tolist())

S = summarise(runs, TASK)
auc = S[S.metric == METRIC].groupby("condition").value.agg(["mean", "std", "min", "max"])
acc = S[S.metric == "accuracy"].groupby("condition").value.mean()
nsel = {}
for r in runs:
    v = [len(x) for x in r["selected"] if x is not None]
    if v: nsel[r["condition"]] = dict(median=float(np.median(v)), min=int(min(v)), max=int(max(v)))
jac = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
full = set(np.flatnonzero(sel.mask_))
jacc = {r["condition"]: float(np.mean([jac(set(x), full) for x in r["selected"] if x is not None]))
        for r in runs if any(x is not None for x in r["selected"])}

out = dict(
    n_samples=int(len(y)), n_genes=int(E.shape[1]),
    class_counts=dict(osteoporosis=int(y.sum()), control=int((y == 0).sum())),
    published=dict(n_deg_combined=822, n_deg_GSE83148=776, n_intersect=43, n_hrg=18,
                   auc_training=0.92, auc_internal_validation=0.83, auc_GSE7429=0.74, auc_GSE7158=0.70,
                   hrg=PUBLISHED_HRG),
    selection_on_all_samples=dict(n_deg_P005=int(sel.n_deg_), n_common_with_CBI_list=int(sel.n_common_),
                                  n_lasso_selected=int(sel.mask_.sum()), lasso_C=float(sel.C_), genes=chosen,
                                  n_published_hrg_in_gene_space=int(len(set(PUBLISHED_HRG) & set(genes))),
                                  published_hrg_recovered=sorted(set(PUBLISHED_HRG) & set(chosen))),
    n_selected_by_condition=nsel, jaccard_to_all_sample_selection=jacc,
    auroc_by_condition={c: {k: float(v) for k, v in row.items()} for c, row in auc.iterrows()},
    accuracy_by_condition={c: float(v) for c, v in acc.items()},
    ci_A_vs_B={m: list(map(float, paired_ci(runs, m, TASK))) for m in ("auroc", "accuracy", "auprc")},
    ci_A_vs_C={c: list(map(float, paired_ci(runs, METRIC, TASK, a="A", b=c)))
               for c in ("C_qnorm", "C_combat", "C_select")},
    ci_B_vs_K={c: list(map(float, paired_ci(runs, METRIC, TASK, a=c, b="B")))
               for c in ("K_qnorm", "K_combat", "K_select")},
)
(ROOT / "studies/N0028/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "selection_on_all_samples"}, indent=1))
print("selected on all samples:", out["selection_on_all_samples"]["n_lasso_selected"],
      out["selection_on_all_samples"]["published_hrg_recovered"])
