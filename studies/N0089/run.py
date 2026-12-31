"""N0089: the cohort-wide low-expression filter and the best-epoch choice moved inside the fold.

Conditions (two fitted/選択 steps, so C_<x> and K_<y> coincide and both names are written):
  A                  filter on all 76 participants; epoch chosen on the partition that is then reported.
  B                  filter on the fold's training participants; epoch chosen on an inner validation split.
  C_filter / K_epoch filter inside the fold, epoch still chosen on the reported partition.
  C_epoch  / K_filter filter on all 76, epoch chosen on the inner validation split.
A0 is condition A: the authors' split is a random twin-aware group-stratified 5-fold repeated 20 times and is
reproduced as such, not read from a file.

Sample dependence. 32 of the 76 participants are 16 discordant monozygotic twin pairs. The folds here put both
twins of a pair on the same side of the boundary (`StratifiedGroupKFold` on the pair identifier), which is what
the paper says it does; the dependence is therefore respected and is recorded separately from the preprocessing
leak, as the plan requires.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from joblib import Parallel, delayed
from rba4 import Pipe, Stage, evaluate, record, paired_ci
from rba4.core import transform_fold
from pipeline import LowExpression, Log2, DropGenes, TopVariance, ZScore, Y_GENES, build_graph, train_epochs

D = Path("/data/rba4/processed/N0089")
EPOCHS = int(os.environ.get("N0089_EPOCHS", 150))
SEEDS = range(int(os.environ.get("N0089_SEEDS", 20)))
N_JOBS = int(os.environ.get("N0089_JOBS", 6))
KIND = os.environ.get("N0089_KIND", "gat")
CONDS = {"A0": (True, True), "A": (True, True), "B": (False, False),
         "C_filter": (False, True), "K_epoch": (False, True),
         "C_epoch": (True, False), "K_filter": (True, False)}   # (filter on all rows?, epoch read off the test set?)


def load():
    expr = pd.read_pickle(D / "gene_counts.pkl")            # genes x participants, replicate-averaged raw counts
    part = pd.read_csv(D / "participants.tsv", sep="\t")
    # the fixed Y-linked panel is excluded up front: it is a fixed list, so removing it here is identical to
    # removing it just before the variance ranking, and it keeps every fitted step on one gene axis
    expr = expr.loc[~expr.index.isin(Y_GENES)]
    X = expr.T.to_numpy(float)                              # participants x genes
    genes = np.array(expr.index)
    y = (part["label"].to_numpy() == "ADHD").astype(int)
    groups = part["group"].to_numpy()
    ids = part["participant"].to_numpy()
    e = pd.read_csv(D / "string_edges.tsv.gz", sep="\t")
    return X, genes, y, groups, ids, e


def pipe():
    return Pipe([Stage("filter", LowExpression(1.0, 0.2), leak="L2"),
                 Stage("log2", Log2(), leak=""),
                 Stage("top300", TopVariance(300), leak=""),
                 Stage("zscore", ZScore(), leak="")], est=None)


def surviving(fitted, n_genes):
    keep = np.arange(n_genes)
    for _, o in fitted:
        if hasattr(o, "get_support"):
            keep = keep[o.get_support()]
    return keep


def one_fold(X, genes, y, groups, string_by_gene, tr, te, leaky, seed, fold):
    p = pipe()
    Xtr, ytr, Xte, fitted = transform_fold(p, X, y, tr, te, frozenset(leaky), seed)
    keep = surviving(fitted, X.shape[1])
    gsel = genes[keep]
    ea, eb, ec, gname = string_by_gene          # endpoints as positions in the full gene axis
    kept = np.zeros(len(gname), bool); kept[keep] = True
    m = kept[ea] & kept[eb]
    ei, ew = build_graph(Xtr, gsel, list(zip(gname[ea[m]], gname[eb[m]], ec[m])))
    # inner validation partition for the honest epoch choice: one group-stratified fifth of the training rows
    inner = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=seed * 97 + fold)
                      .split(tr, y[tr], groups[tr])))
    itr, iva = tr[inner[0]], tr[inner[1]]
    pos = {int(v): k for k, v in enumerate(tr)}
    Xitr = Xtr[[pos[int(v)] for v in itr]]
    Xiva = Xtr[[pos[int(v)] for v in iva]]
    per_epoch = train_epochs(Xtr, ytr, [Xte], ei, ew, EPOCHS, seed=seed * 1000 + fold, kind=KIND)
    test_scores = np.array([e[0] for e in per_epoch])                       # epochs x n_test
    inner_epoch = train_epochs(Xitr, y[itr], [Xiva], ei, ew, EPOCHS, seed=seed * 1000 + fold + 7, kind=KIND)
    val_auc = np.array([_safe_auc(y[iva], e[0]) for e in inner_epoch])
    te_auc = np.array([_safe_auc(y[te], s) for s in test_scores])
    return dict(te=te, test_scores=test_scores, val_auc=val_auc, te_auc=te_auc, nodes=tuple(sorted(gsel)),
                n_genes_after_filter=int(fitted[0][1].get_support().sum()), edges=int(ei.shape[1] // 2))


def _safe_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def main():
    X, genes, y, groups, ids, edf = load()
    pos = {g: i for i, g in enumerate(genes)}
    ia = edf["a"].map(pos).to_numpy(); ib = edf["b"].map(pos).to_numpy()
    ok = ~(pd.isna(ia) | pd.isna(ib))
    string_by_gene = (ia[ok].astype(int), ib[ok].astype(int), edf["confidence"].to_numpy(float)[ok], genes)
    print("participants", X.shape, "ADHD", int(y.sum()), "twin groups",
          int(sum(g.startswith("pair_") for g in np.unique(groups))), flush=True)

    # one training per (filter variant, seed, fold); the epoch rule only reads a different point of the curve
    jobs = []
    for filt_all in (True, False):
        for seed in SEEDS:
            folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
            for k, (tr, te) in enumerate(folds):
                assert not set(groups[tr]) & set(groups[te]), "a twin pair was split across the boundary"
                jobs.append((filt_all, seed, k, tr, te))
    print(len(jobs), "fold trainings", flush=True)
    res = Parallel(N_JOBS)(delayed(one_fold)(X, genes, y, groups, string_by_gene, tr, te,
                                             ("filter",) if fa else (), seed, k)
                           for fa, seed, k, tr, te in jobs)
    by = {(fa, seed, k): r for (fa, seed, k, _, _), r in zip(jobs, res)}

    runs, fold_auc = [], {}
    for c, (filt_all, epoch_leaky) in CONDS.items():
        for seed in SEEDS:
            idx, sc, fo, aucs = [], [], [], []
            for k in range(5):
                r = by[(filt_all, seed, k)]
                e = int(np.nanargmax(r["te_auc"] if epoch_leaky else r["val_auc"]))
                s = r["test_scores"][e]
                idx.append(r["te"]); sc.append(s); fo.append(np.full(len(r["te"]), k))
                aucs.append(_safe_auc(y[r["te"]], s))
            idx = np.concatenate(idx); sc = np.concatenate(sc); fo = np.concatenate(fo)
            runs.append(dict(index=idx, y=y[idx], score=sc, pred=(sc >= 0.5).astype(int), fold=fo,
                             params=[{}] * 5, selected=[None] * 5, condition=c, seed=seed))
            fold_auc.setdefault(c, []).append(float(np.nanmean(aucs)))

    record("N0089", runs, "binary", dataset="GSE159104", model=f"{KIND.upper()} on 300 gene nodes", ids=ids)
    info = {
        "n_participants": int(len(y)), "n_adhd": int(y.sum()), "n_twin_pairs": 16,
        "genes_after_filter_all_76": int(LowExpression(1.0, 0.2).fit(X).get_support().sum()),
        "genes_after_filter_in_fold": {
            "median": float(np.median([r["n_genes_after_filter"] for (fa, _, _), r in by.items() if not fa])),
            "min": int(min(r["n_genes_after_filter"] for (fa, _, _), r in by.items() if not fa)),
            "max": int(max(r["n_genes_after_filter"] for (fa, _, _), r in by.items() if not fa))},
        "node_set_overlap_all_vs_in_fold": {
            "median_shared_of_300": float(np.median(
                [len(set(by[(True, sd, k)]["nodes"]) & set(by[(False, sd, k)]["nodes"]))
                 for sd in SEEDS for k in range(5)])),
            "folds_with_an_identical_node_set": int(sum(
                by[(True, sd, k)]["nodes"] == by[(False, sd, k)]["nodes"] for sd in SEEDS for k in range(5))),
            "folds_compared": int(len(SEEDS) * 5)},
        "edges_per_fold": {"median": float(np.median([r["edges"] for r in res])),
                           "min": int(min(r["edges"] for r in res)), "max": int(max(r["edges"] for r in res))},
        "mean_fold_auc": {c: float(np.mean(v)) for c, v in fold_auc.items()},
        "sd_fold_auc": {c: float(np.std(v, ddof=1)) for c, v in fold_auc.items()},
        "pooled_auc": {c: float(np.mean([evaluate(r["y"], r["score"], r["pred"])["auroc"]
                                         for r in runs if r["condition"] == c])) for c in CONDS},
        "selected_epoch": {
            "leaky_median": float(np.median([int(np.nanargmax(r["te_auc"])) for r in res])),
            "honest_median": float(np.median([int(np.nanargmax(r["val_auc"])) for r in res])),
            "final_epoch_auc_mean": float(np.nanmean([r["te_auc"][-1] for r in res]))},
        "ci_A_vs_B": {m: list(map(float, paired_ci(runs, m))) for m in ("auroc", "accuracy", "balanced_accuracy")},
    }
    (ROOT / f"studies/N0089/results{'' if KIND == 'gat' else '_' + KIND}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
