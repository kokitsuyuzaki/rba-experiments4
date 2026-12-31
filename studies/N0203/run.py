"""N0203: three stacked leaks around a 5-fold cross-validation that reports 100% accuracy.

  sva      KnowSeq batchEffectRemoval(method = "sva") is fitted on every quality sample, and its
           design matrix is model.matrix(~labels), so it uses every sample's class as well.
  genes    the three-gene signature VWCE / CLDN15 / ADCYAP1R1 was chosen "After inspecting the MRMR
           rankings from each fold" of the very cross-validation that is then rerun to score it.
  minmax   "The original source code of this function was modified to perform min-max normalization
           on the training and test sets jointly."

Each path is moved inside the fold on its own (C_*) and returned to the full data on its own (K_*).
The matrices and signatures that the sva and genes paths need are precomputed per fold by folds.R,
because SVA has to be refitted and its held-out samples placed by frozen SVA; see notes.md.

  condition   sva                genes                      minmax
  A           all samples        published signature        train + test jointly
  B           in fold (fsva)     in-fold DEG + MRMR top 3   training rows
  C_sva       in fold            published                  jointly
  C_genes     all samples        in fold                    jointly
  C_minmax    all samples        published                  training rows
  K_sva       all samples        in fold                    training rows
  K_genes     in fold            published                  training rows
  K_minmax    in fold            in fold                    jointly
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import evaluate, record, paired_ci
from rba4.metrics import summarise

D = Path("/data/rba4/processed/N0203")
PUBLISHED = ["VWCE", "CLDN15", "ADCYAP1R1"]
KGRID = list(range(5, 25, 2))          # caret method="knn", tuneLength=10
CONDS = {
    "A":        ("all", "published", "all"),
    "B":        ("fold", "fold", "train"),
    "C_sva":    ("fold", "published", "all"),
    "C_genes":  ("all", "fold", "all"),
    "C_minmax": ("all", "published", "train"),
    "K_sva":    ("all", "fold", "train"),
    "K_genes":  ("fold", "published", "train"),
    "K_minmax": ("fold", "fold", "all"),
}


def minmax(V, rows):
    """KnowSeq's rescaling to [-1, 1], with the minimum and maximum taken over `rows`."""
    lo, hi = V[rows].min(0), V[rows].max(0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    return np.where(hi > lo, (V - lo) / rng * 2 - 1, V)


def best_k(V, y, tr, seed):
    """knn_trn: min-max on the training rows, centre and scale, repeated 10-fold CV, 3 repeats."""
    Z = minmax(V, tr)[tr]
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    yt = y[tr]
    cv = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=seed).split(Z, yt))
    best = (-1.0, KGRID[0])
    for k in KGRID:
        acc = []
        for a, b in cv:
            m = KNeighborsClassifier(n_neighbors=min(k, len(a))).fit(Z[a], yt[a])
            acc.append((m.predict(Z[b]) == yt[b]).mean())
        v = float(np.mean(acc))
        if v > best[0] + 1e-12:
            best = (v, k)
    return best[1]


def main():
    genes = np.array((D / "genes.txt").read_text().split())
    samples = (D / "samples.txt").read_text().split()
    labels = np.array((D / "labels.txt").read_text().split())
    classes = np.unique(labels)
    y = np.searchsorted(classes, labels)
    shape = (len(genes), len(samples))
    gpos = {g: i for i, g in enumerate(genes)}

    def rd(name):
        return np.fromfile(D / name, dtype=np.float32).reshape(shape, order="F").T
    BATCH = rd("batch_matrix.f32")
    folds = pd.read_csv(D / "folds.tsv", sep="\t")

    fold_sig, fold_mat = {}, {}
    for _, r in folds.iterrows():
        tag = f"s{r.seed}_f{r.fold}"
        ln = (D / f"sig_{tag}.txt").read_text().split("\n")
        fold_sig[tag] = dict(from_all=ln[0].split("\t"), from_fold=ln[1].split("\t"),
                             n_degs=[int(x) for x in ln[2].split("\t")])
        fold_mat[tag] = f"sva_{tag}.f32"

    runs = {c: {} for c in CONDS}
    for _, r in folds.iterrows():
        tag = f"s{r.seed}_f{r.fold}"
        tr = np.array([int(x) for x in r.train.split(",")])
        te = np.setdiff1d(np.arange(len(y)), tr)
        MF = rd(fold_mat[tag])
        for cond, (sv, gs, mm) in CONDS.items():
            M = BATCH if sv == "all" else MF
            sig = PUBLISHED if gs == "published" else fold_sig[tag]["from_all" if sv == "all" else "from_fold"]
            idx = [gpos[g] for g in sig if g in gpos]
            V = M[:, idx].astype(np.float64)
            Z = minmax(V, np.arange(len(y)) if mm == "all" else tr)
            k = best_k(V, y, tr, int(r.seed))
            m = KNeighborsClassifier(n_neighbors=min(k, len(tr))).fit(Z[tr], y[tr])
            d = runs[cond].setdefault(int(r.seed), dict(index=[], y=[], score=[], pred=[], fold=[],
                                                        params=[], selected=[]))
            d["index"].append(te); d["y"].append(y[te]); d["score"].append(m.predict_proba(Z[te]))
            d["pred"].append(m.predict(Z[te])); d["fold"].append(np.full(len(te), int(r.fold)))
            d["params"].append(dict(k=int(k), genes=list(sig)))
            d["selected"].append(np.array(idx))
        del MF

    out_runs = []
    for cond, byseed in runs.items():
        for seed, d in byseed.items():
            out_runs.append(dict(index=np.concatenate(d["index"]), y=np.concatenate(d["y"]),
                                 score=np.vstack(d["score"]), pred=np.concatenate(d["pred"]),
                                 fold=np.concatenate(d["fold"]), params=d["params"],
                                 selected=d["selected"], condition=cond, seed=seed))

    record("N0203", out_runs, "binary", dataset="TCGA CESC/UCEC/SARC uterine samples, 3 classes",
           model="kNN on the gene signature", ids=np.array(samples))

    mean = lambda c, m: float(np.mean([evaluate(r["y"], r["score"], r["pred"])[m]
                                       for r in out_runs if r["condition"] == c]))
    pub = json.loads((D / "prepare_report.json").read_text())
    acc = {c: mean(c, "accuracy") for c in CONDS}
    out = dict(
        published_value=1.00,
        published_claim="The mean training and test accuracy values achieved through 5-fold "
                        "cross-validation using VWCE, CLDN15, and ADCYAP1R1 as selected features were "
                        "100%. This optimal result remained constant across the 20 iterations",
        A0="identical to condition A: the authors' preprocessing, their published signature and their "
           "joint min-max; only the fold generator differs (sklearn StratifiedKFold, 5 seeds)",
        cohort=dict(n=len(y), classes={c: int((labels == c).sum()) for c in classes},
                    paper_quality_samples=pub["paper_quality_samples"], n_genes=len(genes),
                    seeds=pub["seeds"], k=pub["k"], n_sv=pub["n_sv"]),
        accuracy=acc,
        f1_macro={c: mean(c, "f1_macro") for c in CONDS},
        balanced_accuracy={c: mean(c, "balanced_accuracy") for c in CONDS},
        auroc={c: mean(c, "auroc") for c in CONDS},
        ci={f"A_vs_{b}": {m: list(map(float, paired_ci(out_runs, m, a="A", b=b)))
                          for m in ("accuracy", "f1_macro", "balanced_accuracy")}
            for b in ("B", "C_sva", "C_genes", "C_minmax")},
        interaction_accuracy=(acc["A"] - acc["B"]) - sum(acc["A"] - acc[f"C_{s}"]
                                                         for s in ("sva", "genes", "minmax")),
        degs_all_samples=pub["degs_all_samples"],
        mrmr_top3_all_samples=pub["mrmr_top3_all_samples"],
        fold_signatures={t: v for t, v in fold_sig.items()},
        best_k_counts={c: pd.Series([p["k"] for r in out_runs if r["condition"] == c
                                     for p in r["params"]]).value_counts().to_dict() for c in CONDS},
        prepare_report=pub,
    )
    (ROOT / "studies/N0203/results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("fold_signatures", "prepare_report")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
