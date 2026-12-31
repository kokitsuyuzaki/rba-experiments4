"""N0119 — RMA and the batch corrections were computed over all 735 arrays before the 367/368 split.

The split is the DREAM challenge's own: patient-level, fixed, and the test gestational ages were blinded
to the participants. It is kept exactly, so there is one fold and one repeat; the model (an SVD gene
ranking and a ridge regression) is deterministic.

Conditions
  A         RMA, removeBatchEffect and team 1's per-batch gene standardisation all over all 735 arrays
  B         RMA fitted on the 367 training arrays with the held-out arrays extended against the training
            probe affinities, and both batch steps fitted on the training arrays
  C_/K_     one of the three steps moved at a time
  D         ridge on all 32,830 genes with no batch step, everything in the training set
There is no A0: the participating team's code is on Synapse behind a login, so the reproduction is a
re-implementation from the paper's description of the pipeline (fidelity F3).
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from scipy import stats
from sklearn.linear_model import Ridge
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci
from pipeline import RemoveBatch, BatchZ, SvdRank, N_GENES_TEAM1

D = Path("/data/rba4/processed/N0119")
S = pd.read_csv(D / "samples.csv")
y = S.gestational_age.values.astype(float)
batch = S.batch.values.astype(float)
tr = np.flatnonzero(S.train.values == 1)
te = np.flatnonzero(S.train.values == 0)
FOLD = [(tr, te)]
assert len(tr) == 367 and len(te) == 368
ids = S.gsm.values

GENES = (D / "probesets.txt").read_text().split()


def matrix(which):
    """(735 arrays x 32830 genes) with the batch code in column 0."""
    E = np.load(D / f"expr_{which}.npy")                     # genes x arrays
    return np.column_stack([batch, E.T.astype(float)])


def pipe():
    return Pipe([Stage("batch", RemoveBatch(), leak="L2"),
                 Stage("zbatch", BatchZ(), leak="L2"),
                 Stage("rank", SvdRank(k=N_GENES_TEAM1), leak="")],   # stated to use training samples only
                Ridge())


CONDS = {                       # (which RMA matrix, stages fitted on all 735 arrays)
    "A":        ("all",   ("batch", "zbatch")),
    "B":        ("train", ()),
    "C_rma":    ("train", ("batch", "zbatch")),
    "C_batch":  ("all",   ("zbatch",)),
    "C_zbatch": ("all",   ("batch",)),
    "K_rma":    ("all",   ()),
    "K_batch":  ("train", ("batch",)),
    "K_zbatch": ("train", ("zbatch",)),
}


def run_one(name, cache):
    which, leaky = CONDS[name]
    t0 = time.time()
    r = oof(pipe(), cache[which], y, FOLD, leaky, seed=0, nested=False)
    r.update(condition=name, seed=0, seconds=time.time() - t0)
    e = evaluate(r["y"], r["score"], r["pred"], "regression")
    print(f"  {name:9s} {time.time() - t0:6.1f}s  r={e['pearson']:.4f}  RMSE={e['rmse']:.3f}", flush=True)
    return r


def baseline(cache):
    m = Ridge().fit(cache["train"][tr, 1:], y[tr])
    p = m.predict(cache["train"][te, 1:])
    return dict(index=te, y=y[te], score=p, pred=p, fold=np.zeros(len(te), int),
                params=[{}], selected=[None], condition="D", seed=0, seconds=0.0)


if __name__ == "__main__":
    cache = {w: matrix(w) for w in ("all", "train")}

    # ---- does the RMA implemented here agree with the matrix the authors deposited? ----
    dep = np.load(D / "deposited.npy")
    dg = (D / "deposited_genes.txt").read_text().split()
    assert dg == GENES, "gene order differs from the deposited matrix"
    mine = cache["all"][:, 1:].T
    adj = RemoveBatch().fit(cache["all"]).transform(cache["all"])[:, 1:].T
    agree = dict(note="the deposited matrix is the organisers' own RMA (oligo) followed by limma "
                      "removeBatchEffect, so the batch-adjusted row is the like-for-like comparison")
    for tag, M in (("rma_only", mine), ("rma_plus_batch", adj)):
        pg = np.array([stats.pearsonr(M[i], dep[i])[0] for i in range(0, len(dg), 7)])
        pa = np.array([stats.pearsonr(M[:, j], dep[:, j])[0] for j in range(0, dep.shape[1], 5)])
        agree[tag] = dict(gene_correlation_median=float(np.nanmedian(pg)),
                          gene_correlation_q10=float(np.nanpercentile(pg, 10)),
                          gene_correlation_frac_above_0_9=float(np.mean(pg > 0.9)),
                          array_correlation_median=float(np.nanmedian(pa)),
                          median_abs_difference=float(np.median(np.abs(M[::7] - dep[::7]))))
    print(json.dumps(agree, indent=1), flush=True)

    runs = [run_one(c, cache) for c in CONDS] + [baseline(cache)]
    record("N0119", runs, "regression", dataset="GSE149440 DREAM sub-challenge 1",
           model="ridge regression on SVD-ranked genes (M_GA_Team1)", ids=ids)

    per = {}
    for r in runs:
        e = evaluate(r["y"], r["score"], r["pred"], "regression")
        per[r["condition"]] = {k: float(v) for k, v in e.items()}
        per[r["condition"]]["seconds"] = r["seconds"]
        sel = [s for s in r["selected"] if s is not None]
        if sel:
            per[r["condition"]]["n_genes_selected"] = int(len(sel[-1]))
    jac = None
    sa = [s for s in runs[0]["selected"] if s is not None]
    sb = [s for s in runs[1]["selected"] if s is not None]
    if sa and sb:
        jac = len(set(sa[-1]) & set(sb[-1])) / len(set(sa[-1]) | set(sb[-1]))
    out = dict(n_arrays=int(len(y)), n_train=int(len(tr)), n_test=int(len(te)),
               n_genes=int(len(GENES)), n_individuals=int(S.individual.nunique()),
               n_batches=int(S.batch.nunique()),
               published=dict(pearson_r=0.83, rmse_weeks=4.5),
               deposited_matrix_agreement=agree, per_condition=per,
               gene_set_jaccard_A_vs_B=jac,
               delta_A_minus_B=dict(pearson=per["A"]["pearson"] - per["B"]["pearson"],
                                    rmse=per["B"]["rmse"] - per["A"]["rmse"],
                                    r2=per["A"]["r2"] - per["B"]["r2"]),
               ci_A_vs_B={m: list(map(float, paired_ci(runs, m, "regression")))
                          for m in ("pearson", "rmse", "r2")},
               interaction_pearson=float((per["A"]["pearson"] - per["B"]["pearson"])
                                         - sum(per["A"]["pearson"] - per[f"C_{s}"]["pearson"]
                                               for s in ("rma", "batch", "zbatch"))),
               assumptions=["ridge alpha at the scikit-learn default of 1.0; the paper does not give it",
                            "the gene count is fixed at 6000, the figure the paper reports; the paper "
                            "says the count was chosen by cross-validation on the training set, which is "
                            "a training-only choice and so is correct in every condition",
                            "the SVD gene score is the squared length of the gene's projection onto "
                            "the leading left singular vectors, sum_k (d_k V[g,k])^2, over the "
                            "components whose squared singular value is above the average",
                            "removeBatchEffect is implemented as recentring each batch on the mean of "
                            "the fitting rows",
                            "team 1 'filtered out samples considered as outliers'; no list of the excluded "
                            "arrays is published, so all 735 are kept here. This cannot favour either "
                            "condition, since the same arrays are used in all of them."])
    (ROOT / "studies/N0119/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
