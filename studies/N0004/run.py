"""N0004: the MSPJ top-ten classifier on GSE10072, with gene selection on all samples (A) and inside the fold (B).

The evaluation loop is the released Chunk07: ten outer folds drawn with `split(sample(1:n), 1:folds)`, an
`e1071::svm(kernel='radial', prob=TRUE)` refitted per fold, the held-out probabilities pooled, and one ROC over
the pooled probabilities. Only one step is fitted (the gene selection), so the plan's C and K conditions coincide
with B and A (analysis_plan section 10).

Because the paper's claim is a ranking claim ("among these methods MSPJ had the best performance in most small
gene expression datasets"), the same two conditions are run for the comparison methods of Chunk08 that are
defined precisely enough to reimplement, each selecting its own top ten genes.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, run_conditions, record, paired_ci, summarise
from pipeline import MSPJ, Univariate, E1071SVM, svm_rfe_rank

D = Path("/data/rba4/processed/N0004")
X = pd.read_pickle(D / "expr.pkl")
lab = pd.read_csv(D / "labels.tsv", sep="\t")
y, ids, genes = lab.y.values, lab["sample"].values, np.array(X.columns)
A = X.values.astype(float)
TASK, DATASET, METRIC, K, SEEDS = "binary", "GSE10072", "auroc", 10, range(20)

METHODS = [("MSPJ", lambda: MSPJ(top=10, order="pvalue")),
           ("limma", lambda: Univariate("limma", 10)),
           ("t-test", lambda: Univariate("ttest", 10)),
           ("Wilcoxon", lambda: Univariate("wilcoxon", 10)),
           ("SNR", lambda: Univariate("snr", 10)),
           ("RF", lambda: Univariate("rf", 10))]

allruns, tables = {}, {}
for i, (name, make) in enumerate(METHODS):
    t = time.time()
    p = Pipe([Stage("select", make(), leak="L1")], E1071SVM())
    r = run_conditions(p, A, y, "kfold", k=K, seeds=SEEDS, n_jobs=8)
    record("N0004", r, TASK, dataset=DATASET, ids=ids, model=f"SVM(radial) on the top 10 genes of {name}",
           suffix="" if name == "MSPJ" else f"_{name}", append=i > 0)
    allruns[name] = r
    S = summarise(r, TASK)
    tables[name] = {m: {c: float(v) for c, v in S[S.metric == m].groupby("condition").value.mean().items()}
                    for m in ("auroc", "accuracy", "sensitivity", "specificity")}
    print(f"{name}: {time.time() - t:.0f}s  A={tables[name]['auroc'].get('A'):.4f}  "
          f"B={tables[name]['auroc'].get('B'):.4f}", flush=True)

# ---------------------------------------------------------------- the selection on all 107 samples
m_pv = MSPJ(top=10, order="pvalue").fit(A, y)
m_row = MSPJ(top=10, order="row").fit(A, y)
sel_full = {name: genes[make().fit(A, y).get_support()].tolist() for name, make in METHODS[1:]}
sel_full["MSPJ"] = genes[m_pv.chosen_].tolist()

# does the ten-gene set survive the top-30 % cut-off of the SVM-RFE ranking? (the third MSPJ list)
rfe = svm_rfe_rank(A, y, k=5, halve_above=1000, cost=10.0, random_state=1)
cut = int(round(0.30 * len(genes)))
top30 = set(rfe[:cut].tolist())
in_top30 = {g: bool(i in top30) for g, i in zip(genes[m_pv.chosen_], m_pv.chosen_)}

jac = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
stab = {}
for name, r in allruns.items():
    for c in ("A", "B"):
        v = [x for rr in r if rr["condition"] == c for x in rr["selected"] if x is not None]
        full = set(np.flatnonzero(np.isin(genes, sel_full[name])))
        stab[f"{name}/{c}"] = dict(jaccard_to_all_sample_set=float(np.mean([jac(set(x), full) for x in v])),
                                   n=int(np.median([len(x) for x in v])))

ranking = {c: sorted(((n, t["auroc"][c]) for n, t in tables.items()), key=lambda z: -z[1]) for c in ("A", "B")}
out = dict(
    n_samples=int(len(y)), n_genes=int(A.shape[1]), class_counts=dict(tumour=int(y.sum()), normal=int((y == 0).sum())),
    published=dict(value="", note=("the AUC, accuracy, sensitivity and specificity of the eleven methods on the "
                                   "real datasets are shown only in figure panels (Fig. 3G-H, 4C-F, 6F-I) and in "
                                   "the appendix tables A.1-A.3, which are not in the open-access record, so no "
                                   "printed number can be quoted"),
                   claim="MSPJ had the best performance in most small gene expression datasets"),
    mspj_on_all_samples=dict(n_meta_list=int(m_pv.n_meta_), n_permutation_list=int(m_pv.n_perm_),
                             n_intersection=int(m_pv.n_intersect_), n_subsets_used=int(m_pv.n_sets_used_),
                             top10_by_pvalue=genes[m_pv.chosen_].tolist(),
                             top10_by_released_code_row_order=genes[m_row.chosen_].tolist(),
                             top10_inside_svmrfe_top30pct=in_top30),
    selected_on_all_samples=sel_full,
    metrics=tables, ranking_by_auroc=ranking,
    ci_A_vs_B={n: list(map(float, paired_ci(r, METRIC, TASK))) for n, r in allruns.items()},
    ci_A_vs_B_accuracy={n: list(map(float, paired_ci(r, "accuracy", TASK))) for n, r in allruns.items()},
    selection_stability=stab,
)
(ROOT / "studies/N0004/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "selected_on_all_samples"}, indent=1))
