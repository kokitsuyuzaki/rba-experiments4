"""N0119 — RMA and the two batch corrections were computed over all 735 arrays before the 367/368 split.

The split is the DREAM challenge's own: patient-level, fixed, and the test gestational ages were blinded
to the participants. It is kept exactly, so there is one fold and one repeat; the model (an SVD gene
ranking and a ridge regression) is deterministic.

Three unsupervised steps precede the model, and because the split is a single fixed holdout each of them
is a choice of input matrix rather than a stage refitted per fold:

  rma     "all": the quantile reference and the probe-level median polish over all 735 arrays, the order
          the organisers used. "train": fitted on the 367 training arrays, with the held-out arrays
          placed against the training probe affinities (the frozen-RMA out-of-sample extension).
  batch   limma removeBatchEffect over the eleven Detroit batches, fitted on all 735 arrays or on the 367.
  zbatch  team 1's standardisation of each gene within each microarray batch. "split": each half of each
          batch standardised on its own rows - a leak, since the test arrays' own location and scale are
          used, and the reading that reproduces the team's published values. "train": the training rows'
          per-batch location and scale applied to both halves, the corrected version. The third reading,
          standardising all 735 arrays of a batch jointly, is reported as the A_joint/B_joint variants
          and in sensitivity.json.

The only step fitted inside the training set is the SVD gene ranking, which the paper states was computed
"across the training samples" and which is therefore correct in every condition.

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

CONDS = {                      # (RMA fitting set, removeBatchEffect fitting set, standardisation reading)
    "A":        ("all",   "all",   "split"),
    "B":        ("train", "train", "train"),
    "C_rma":    ("train", "all",   "split"),
    "C_batch":  ("all",   "train", "split"),
    "C_zbatch": ("all",   "all",   "train"),
    "K_rma":    ("all",   "train", "train"),
    "K_batch":  ("train", "all",   "train"),
    "K_zbatch": ("train", "train", "split"),
}
VARIANTS = {                   # declared variants, not plan conditions; see notes.md
    "A_joint":  ("all",   "all",   "joint"),
    "B_joint":  ("train", "train", "joint"),
}
_cache = {}


def matrix(rma, bfit, z):
    """(735 arrays x 32830 genes) after the three unsupervised steps, each fitted as asked.
    Column 0 carries the batch code, which RemoveBatch and BatchZ read and SvdRank drops."""
    key = (rma, bfit, z)
    if key in _cache:
        return _cache[key]
    M = np.column_stack([batch, np.load(D / f"expr_{rma}.npy").T.astype(float)])
    M = RemoveBatch().fit(M if bfit == "all" else M[tr]).transform(M)
    if z == "train":
        M = BatchZ().fit(M[tr]).transform(M)
    elif z == "joint":
        M = BatchZ().fit(M).transform(M)
    elif z == "split":                       # each half standardised on its own rows
        out = np.empty_like(M)
        for part in (tr, te):
            out[part] = BatchZ().fit(M[part]).transform(M[part])
        M = out
    else:
        raise ValueError(z)
    _cache.clear()                           # keep one 193 MB matrix at a time
    _cache[key] = M
    return M


def pipe():
    """Only the gene ranking is fitted per fold; the paper states it used the training samples."""
    return Pipe([Stage("rank", SvdRank(k=N_GENES_TEAM1), leak="")], Ridge())


def run_one(name, spec):
    t0 = time.time()
    r = oof(pipe(), matrix(*spec), y, FOLD, (), seed=0, nested=False)
    r.update(condition=name, seed=0, seconds=time.time() - t0, spec=spec)
    e = evaluate(r["y"], r["score"], r["pred"], "regression")
    print(f"  {name:9s} {time.time() - t0:6.1f}s  r={e['pearson']:.4f}  RMSE={e['rmse']:.3f}  {spec}",
          flush=True)
    return r


def baseline():
    """Ridge on all 32,830 genes, every step taken inside the training set."""
    M = matrix("train", "train", "train")[:, 1:]
    m = Ridge().fit(M[tr], y[tr])
    p = m.predict(M[te])
    return dict(index=te, y=y[te], score=p, pred=p, fold=np.zeros(len(te), int),
                params=[{}], selected=[None], condition="D", seed=0, seconds=0.0, spec=("train",) * 3)


def agreement():
    """The all-735 RMA against the gene-level matrix the organisers deposited in GEO."""
    dep = np.load(D / "deposited.npy")
    dg = (D / "deposited_genes.txt").read_text().split()
    assert dg == GENES, "gene order differs from the deposited matrix"
    raw = np.load(D / "expr_all.npy")
    M = np.column_stack([batch, raw.T.astype(float)])
    adj = RemoveBatch().fit(M).transform(M)[:, 1:].T
    out = dict(note="the deposited matrix is the organisers' own RMA (oligo) followed by limma "
                    "removeBatchEffect, so the batch-adjusted row is the like-for-like comparison")
    for tag, Z in (("rma_only", raw), ("rma_plus_batch", adj)):
        pg = np.array([stats.pearsonr(Z[i], dep[i])[0] for i in range(0, len(dg), 7)])
        pa = np.array([stats.pearsonr(Z[:, j], dep[:, j])[0] for j in range(0, dep.shape[1], 5)])
        out[tag] = dict(gene_correlation_median=float(np.nanmedian(pg)),
                        gene_correlation_q10=float(np.nanpercentile(pg, 10)),
                        gene_correlation_frac_above_0_9=float(np.mean(pg > 0.9)),
                        array_correlation_median=float(np.nanmedian(pa)),
                        median_abs_difference=float(np.median(np.abs(Z[::7] - dep[::7]))))
    return out


if __name__ == "__main__":
    agree = agreement()
    print(json.dumps(agree, indent=1), flush=True)

    runs = [run_one(c, s) for c, s in CONDS.items()] + [baseline()]
    var = [run_one(c, s) for c, s in VARIANTS.items()]
    record("N0119", runs, "regression", dataset="GSE149440 DREAM sub-challenge 1",
           model="ridge regression on SVD-ranked genes (M_GA_Team1)", ids=ids)

    per = {}
    for r in runs + var:
        e = evaluate(r["y"], r["score"], r["pred"], "regression")
        per[r["condition"]] = {k: float(v) for k, v in e.items()}
        per[r["condition"]].update(seconds=r["seconds"], spec=list(r["spec"]))
        sel = [s for s in r["selected"] if s is not None]
        if sel:
            per[r["condition"]]["n_genes_selected"] = int(len(sel[-1]))
    sa = [s for s in runs[0]["selected"] if s is not None]
    sb = [s for s in runs[1]["selected"] if s is not None]
    jac = len(set(sa[-1]) & set(sb[-1])) / len(set(sa[-1]) | set(sb[-1])) if sa and sb else None

    out = dict(n_arrays=int(len(y)), n_train=int(len(tr)), n_test=int(len(te)),
               n_genes=int(len(GENES)), n_individuals=int(S.individual.nunique()),
               n_batches=int(S.batch.nunique()),
               batch_composition={int(k): dict(train=int(((batch == k) & (S.train.values == 1)).sum()),
                                               test=int(((batch == k) & (S.train.values == 0)).sum()))
                                  for k in np.unique(batch)},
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
               assumptions=[
                   "ridge alpha at the scikit-learn default of 1.0; the paper does not give it",
                   "the gene count is fixed at 6000, the figure the paper reports; the paper says the "
                   "count was chosen by cross-validation on the training set, which is a training-only "
                   "choice and so is correct in every condition",
                   "the SVD gene score is the squared length of the gene's projection onto the leading "
                   "left singular vectors, sum_k (d_k V[g,k])^2, over the components whose squared "
                   "singular value is above the average",
                   "removeBatchEffect is implemented as recentring each batch on the mean of the "
                   "fitting rows",
                   "team 1's per-batch standardisation is read as standardising each half of each batch "
                   "on its own rows; standardising all 735 arrays of a batch jointly is reported as the "
                   "A_joint and B_joint variants and in sensitivity.json, and is almost certainly not "
                   "what the team did - it gives r = 0.590 against their published 0.83",
                   "team 1 'filtered out samples considered as outliers'; no list of the excluded arrays "
                   "is published, so all 735 are kept here. This cannot favour either condition, since "
                   "the same arrays are used in all of them."])
    (ROOT / "studies/N0119/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
