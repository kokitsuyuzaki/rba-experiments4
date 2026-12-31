"""N0124: conditions A, B, C_* and K_* on the deposited fungal Raman database.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts:studies/N0124 \
        /data/conda/envs/rba4-py/bin/python studies/N0124/run.py [--reps N] [--algos] [--jobs N]

A  = `scale` and `pca` fitted on all 115,129 spectra, the paper's stated order.
B  = both fitted inside the outer training set (the 80 training patients' sampled spectra).
C_scale / C_pca = only that stage moved inside the fold; K_* = only that stage left leaking.
With two stages C_scale is the same condition as K_pca and C_pca the same as K_scale, so the
four distinct conditions are run once each and the identity is recorded rather than recomputed.
"""
from __future__ import annotations

import argparse
import zlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path[:0] = [str(Path(__file__).resolve().parents[1].parent / "scripts"), str(Path(__file__).resolve().parent)]

from rba4 import Pipe, Stage, oof, record, evaluate, paired_ci, ROOT  # noqa: E402
import pipeline as P  # noqa: E402

PROC = Path("/data/rba4/processed/N0124")
STUDY = "N0124"
CONDS = {"A": {"scale", "pca"}, "B": set(), "C_scale": {"pca"}, "C_pca": {"scale"}}
SAME = {"K_pca": "C_scale", "K_scale": "C_pca"}  # identical conditions, not rerun


def load():
    X = np.load(PROC / "X.npy", mmap_mode="r")
    meta = pd.read_csv(PROC / "meta.tsv", sep="\t")
    assert X.shape[0] == len(meta) == P.N_ALL, (X.shape, len(meta))
    y = meta["Species"].to_numpy()
    return X, meta, y


def pipe(which="lda"):
    return Pipe(
        stages=[Stage("scale", P.Standardize(), leak="L2"), Stage("pca", P.PCA100(100), leak="L3")],
        est=P.AlgoChoice(which),
    )


def job(cond, seed, which, X, y, strain, species):
    folds, test_strains = P.make_folds(strain, species, seed)
    r = oof(pipe(which), X, y, folds, leaky=CONDS[cond], seed=seed, nested=False, n_jobs=1)
    r["condition"] = cond if which == "lda" else f"{cond}_{which}"
    r["seed"] = seed
    return r


def patient_table(runs, strain, seed_offset=1000):
    """One patient-level decision per (condition, seed, fold, held-out strain)."""
    rows = []
    for r in runs:
        st = np.asarray(strain)[r["index"]]
        for f in np.unique(r["fold"]):
            m = r["fold"] == f
            # the spectrum order of the feedback loop depends on (repetition, fold) only, never on
            # the condition, so A and B decide on the same patients from the same spectra in the
            # same order and differ only in the labels the model gave them
            key = f"{r['seed']}|{f}".encode()
            call, lab, used, un = P.patient_level(
                r["pred"][m], r["y"][m], st[m], seed=seed_offset + (zlib.crc32(key) % 100000)
            )
            for c, l, u, v, g in zip(call, lab, used, un, dict.fromkeys(st[m].tolist())):
                rows.append((r["condition"], r["seed"], int(f), g, l, c, int(u), bool(v)))
    return pd.DataFrame(rows, columns=["condition", "seed", "fold", "strain", "y", "call", "n_used", "unresolved"])


def patient_ci(pt, a="A", b="B", n=1000, seed=0):
    """Paired bootstrap over patient-level decisions: the same resampled patients score both arms."""
    g = np.random.default_rng(seed)
    seeds = sorted(pt.loc[pt.condition == a, "seed"].unique())
    A = {s: pt[(pt.condition == a) & (pt.seed == s)].sort_values(["fold", "strain"]) for s in seeds}
    B = {s: pt[(pt.condition == b) & (pt.seed == s)].sort_values(["fold", "strain"]) for s in seeds}
    for s in seeds:
        assert list(A[s].strain) == list(B[s].strain), "A and B decide on different patients"
    acc = lambda d, i: float((d.call.values[i] == d.y.values[i]).mean())
    point = float(np.mean([acc(A[s], slice(None)) - acc(B[s], slice(None)) for s in seeds]))
    bs = []
    for t in range(n):
        s = seeds[t % len(seeds)]
        m = len(A[s])
        i = g.integers(0, m, m)
        bs.append(acc(A[s], i) - acc(B[s], i))
    return point, *np.percentile(bs, [2.5, 97.5])


def subspace_agreement(X, strain, species, seeds):
    """How far the per-fold 100-component basis sits from the all-spectra basis.

    Reported as principal angles between the two 100-dimensional subspaces (the mean cosine,
    i.e. the mean canonical correlation, and the largest angle in degrees). Feature-selection
    Jaccard does not apply here: nothing is selected, a basis is rotated.
    """
    sc = P.Standardize().fit(X)
    Vall = P.PCA100(100).fit(sc.transform(X)).V_
    out = []
    for seed in seeds:
        folds, _ = P.make_folds(strain, species, seed)
        for tr, _ in folds:
            Xi = np.asarray(X[np.sort(tr)])
            s = P.Standardize().fit(Xi)
            V = P.PCA100(100).fit(s.transform(Xi)).V_
            sv = np.linalg.svd(Vall.T @ V, compute_uv=False)
            sv = np.clip(sv, -1, 1)
            out.append((float(sv.mean()), float(np.degrees(np.arccos(sv.min())))))
    c = np.array(out)
    return {
        "mean_canonical_correlation": {"mean": float(c[:, 0].mean()), "min": float(c[:, 0].min()), "max": float(c[:, 0].max())},
        "largest_principal_angle_deg": {"mean": float(c[:, 1].mean()), "min": float(c[:, 1].min()), "max": float(c[:, 1].max())},
        "n_folds_compared": len(out),
    }


#: the two statistics Supplementary Note 1 defines, as they appear in the metrics TSV's `metric` column
PAPER_METRICS = ("patient_level_accuracy", "single_cell_accuracy_94x5")


def append_paper_metrics(dataset="fungi_94_isolates", model="LDA on 100 PCs", cap=15):
    """Add the paper's own two statistics to results/reproduction/N0124_metrics.tsv.

    `record()` writes only the metrics `rba4.metrics.evaluate` knows, which are all spectrum-level. The
    paper's headline statistic is patient-level accuracy by majority vote with the feedback loop, and its
    single-cell figure uses a 94 x 5 denominator (Supplementary Note 1); neither is an `evaluate` metric.
    Both are recomputed here from the stored out-of-fold predictions, one row per condition x repetition,
    in the same columns as the rest of the file. Rerunning replaces only these metrics' rows.
    """
    import paper_metric as PM

    meta = pd.read_csv(PROC / "meta.tsv", sep="\t")
    d = pd.read_csv(ROOT / "results/predictions" / f"{STUDY}.tsv.gz", sep="\t",
                    usecols=["index", "condition", "seed", "fold", "y", "pred"])
    t = PM.table(PM.pools(d, meta["Strain"].to_numpy()), cap)

    rows = []
    for (cond, seed), g in t.groupby(["condition", "seed"], sort=True):
        rows.append((STUDY, dataset, model, cond, seed, "patient_level_accuracy",
                     float((g.call == g.y).mean()), "binary"))
        rows.append((STUDY, dataset, model, cond, seed, "single_cell_accuracy_94x5",
                     float(g.n_ok_of_5.sum() / (len(g) * PM.BLOCK)), "binary"))
    new = pd.DataFrame(rows, columns=["study_id", "dataset", "model", "condition", "seed", "metric",
                                      "value", "task"])

    f = ROOT / "results/reproduction" / f"{STUDY}_metrics.tsv"
    prev = pd.read_csv(f, sep="\t")
    prev = prev[~prev.metric.isin(PAPER_METRICS)]
    pd.concat([prev, new]).to_csv(f, sep="\t", index=False, float_format="%.6g")
    print(f"appended {len(new)} rows for {PAPER_METRICS} over {new.condition.nunique()} conditions")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--algos", action="store_true", help="also run the four-algorithm comparison")
    ap.add_argument("--algo-reps", type=int, default=5)
    ap.add_argument("--metrics-only", action="store_true",
                    help="recompute the paper's own metrics from the stored predictions and stop")
    a = ap.parse_args()

    if a.metrics_only:
        append_paper_metrics()
        return

    X, meta, y = load()
    strain, species = meta["Strain"].to_numpy(), meta["Species"].to_numpy()
    seeds = list(range(a.reps))

    tasks = [(c, s, "lda") for s in seeds for c in CONDS]
    runs = Parallel(a.jobs, verbose=5)(delayed(job)(c, s, w, X, y, strain, species) for c, s, w in tasks)

    # the two conditions that are identical by construction, recorded without recomputation
    extra = []
    for k, src in SAME.items():
        for r in runs:
            if r["condition"] == src:
                d = dict(r)
                d["condition"] = k
                extra.append(d)
    allruns = runs + extra

    t = record(STUDY, allruns, task="binary", dataset="fungi_94_isolates", model="LDA on 100 PCs",
               ids=meta["Sample"].to_numpy())
    print(t.pivot_table(index="condition", columns="metric", values="value").round(4))

    pt = patient_table(runs, strain)
    pt.to_csv(ROOT / "results/predictions" / f"{STUDY}_patient_level.tsv.gz", sep="\t", index=False)

    # the paper's own two statistics, into the same metrics TSV as everything else
    append_paper_metrics()

    # --------------------------------------------------------------------------- summaries
    res = {}
    pooled, foldmean, patient = {}, {}, {}
    for c in sorted({r["condition"] for r in allruns}):
        rs = [r for r in allruns if r["condition"] == c]
        pooled[c] = {k: float(np.mean([evaluate(r["y"], r["score"], r["pred"])[k] for r in rs]))
                     for k in ["accuracy", "balanced_accuracy", "f1_macro", "mcc", "auroc"]}
        fm = []
        for r in rs:
            fm.append(np.mean([(r["pred"][r["fold"] == f] == r["y"][r["fold"] == f]).mean()
                               for f in np.unique(r["fold"])]))
        foldmean[c] = float(np.mean(fm))
        d = pt[pt.condition == c] if c in set(pt.condition) else pt[pt.condition == SAME.get(c, c)]
        patient[c] = {
            "accuracy": float((d.call == d.y).mean()),
            "per_seed_mean": float(d.groupby("seed")[["call", "y"]].apply(lambda g: (g.call == g.y).mean()).mean()),
            "n_decisions": int(len(d)),
            "mean_spectra_used": float(d.n_used.mean()),
            "frac_needing_more_than_5": float((d.n_used > 5).mean()),
            "frac_unresolved_at_15": float(d.unresolved.mean()),
        }
    res["pooled_single_cell"] = pooled
    res["fold_mean_single_cell_accuracy"] = foldmean
    res["patient_level"] = patient

    res["ci_vs_B"] = {}
    for c in ["A", "C_scale", "C_pca", "K_scale", "K_pca"]:
        for m in ["accuracy", "balanced_accuracy", "f1_macro", "auroc"]:
            res["ci_vs_B"][f"{c}_vs_B_{m}"] = [float(v) for v in paired_ci(allruns, m, a=c, b="B")]
    res["ci_patient_level"] = {"A_vs_B": [float(v) for v in patient_ci(pt)]}
    for c in ["C_scale", "C_pca"]:
        res["ci_patient_level"][f"{c}_vs_B"] = [float(v) for v in patient_ci(pt, a=c, b="B")]

    # confusion matrix of condition A, to compare with Figure 4A
    from sklearn.metrics import confusion_matrix
    rsA = [r for r in allruns if r["condition"] == "A"]
    labs = sorted(np.unique(y).tolist())
    cm = sum(confusion_matrix(r["y"], r["pred"], labels=labs) for r in rsA)
    res["confusion_A"] = {"labels": labs, "counts": cm.tolist(),
                          "recall": dict(zip(labs, (cm.diagonal() / cm.sum(1)).round(4).tolist()))}
    cmB = sum(confusion_matrix(r["y"], r["pred"], labels=labs) for r in allruns if r["condition"] == "B")
    res["confusion_B"] = {"labels": labs, "counts": cmB.tolist(),
                          "recall": dict(zip(labs, (cmB.diagonal() / cmB.sum(1)).round(4).tolist()))}

    res["n_selected_all_samples"] = None
    res["n_selected_note"] = (
        "No feature-selection step exists in this analysis: all 960 channels enter the scaling, "
        "centering and PCA, and the PCA keeps a fixed 100 components in every condition. There is "
        "no selected-feature set, so no count and no Jaccard overlap can be reported; the "
        "comparable quantity is the agreement between the all-spectra and per-fold 100-component "
        "subspaces, recorded under pca_subspace_agreement."
    )
    res["n_components"] = 100
    res["n_channels"] = int(X.shape[1])
    res["n_spectra"] = int(X.shape[0])
    res["n_strains"] = int(len(np.unique(strain)))
    res["reps"] = a.reps
    res["folds_per_rep"] = 10
    res["pca_subspace_agreement"] = subspace_agreement(X, strain, species, seeds[:3])
    res["conditions_identical_by_construction"] = SAME
    res["published"] = {
        "patient_level_accuracy": 1.00,
        "single_cell_accuracy_text": 0.910,
        "single_cell_accuracy_suppl_table_S2_LDA": 0.912,
        "figure_4A_per_species_recall": {
            "Candida albicans": 0.81, "Candida glabrata": 0.86, "Candida guilliermondii": 0.83,
            "Candida tropicalis": 0.79, "Candida krusei": 0.96, "Candida parapsilosis": 0.98,
            "Cryptococcus neoformans": 0.98,
        },
    }

    if a.algos:
        res["algorithms"] = algo_study(X, y, strain, species, a.algo_reps, a.jobs, meta)

    (Path(__file__).parent / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({k: res[k] for k in ["pooled_single_cell", "patient_level", "ci_patient_level"]}, indent=1))


def algo_study(X, y, strain, species, reps, jobs, meta):
    """The paper's other fitted-on-the-reported-CV step: which of four algorithms to use.

    "SVM and LDA both achieved very high performance on classifying single cells (91.1 and 91.2%),
     outperforming the other two algorithms (82.6 and 84.4%)." ... "LDA was employed in all
     further classification."
    """
    seeds = list(range(reps))
    tasks = [(c, s, w) for s in seeds for c in ("A", "B") for w in ("lda", "svm", "knn", "lr")]
    runs = Parallel(jobs, verbose=5)(delayed(job)(c, s, w, X, y, strain, species) for c, s, w in tasks)
    record("N0124", runs, task="binary", dataset="fungi_94_isolates", model="four algorithms",
           ids=meta["Sample"].to_numpy(), suffix="_algorithms", append=True)
    pt = patient_table(runs, strain)
    out = {"reps": reps, "pooled_accuracy": {}, "patient_level_accuracy": {}}
    for c in sorted({r["condition"] for r in runs}):
        rs = [r for r in runs if r["condition"] == c]
        out["pooled_accuracy"][c] = float(np.mean([evaluate(r["y"], r["score"], r["pred"])["accuracy"] for r in rs]))
        d = pt[pt.condition == c]
        out["patient_level_accuracy"][c] = float((d.call == d.y).mean())
    return out


if __name__ == "__main__":
    main()
