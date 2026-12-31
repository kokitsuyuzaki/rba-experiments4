"""N0123 - run the conditions and write the metrics, the predictions and results.json.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0123/run.py

Two arms:

  ICI_LMC_cluster     the paper's own task: predict which LMC-proportion cluster a sample falls in, from the
                      5000 most variably methylated CpGs.  Conditions A, C_varsel, C_label, B and D.
  ICI_iRECIST_DCvsPD  the external outcome the paper argues the clusters stand for: iRECIST disease control
                      versus progressive disease, on the 61 patients with radiological follow-up.  Secondary,
                      and reported as such; it is not the paper's primary claim.

Everything the two arms share - samples, folds, seeds, model, penalty grid, search budget, metric - is held
identical between A and B by construction; only the fit scope of the named steps moves.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P                              # noqa: E402
from rba4.metrics import ROOT, paired_ci, record   # noqa: E402

ROOTD = Path("/data/rba4/processed/N0123/medecom")
SEEDS = range(5)          # plan section 6 allows 5 instead of 20 when one repetition exceeds 10 minutes
K = 10                    # the paper's nested 10-fold cross-validation
N_JOBS = 2


def oof_records(B, y_by_cond, sel_by_cond, seeds, k, conditions):
    """One out-of-fold record per condition x seed, in the shape rba4.metrics expects."""
    out = []
    for cond in conditions:
        for seed in seeds:
            folds = P.folds_for(y_ref_global, seed, k)
            idx, ys, scores, preds, fold_id, nnz, params = [], [], [], [], [], [], []
            for fi, (tr, te) in enumerate(folds):
                sel = sel_by_cond[cond](B, tr)
                ytr, yte = y_by_cond[cond](seed, fi, tr, te)
                X = B[sel].T                                   # samples x features
                m = P.tune_and_fit(X[tr], ytr, seed)
                s = m.predict_proba(X[te])[:, 1]
                idx.append(te); ys.append(yte); scores.append(s)
                preds.append(m.predict(X[te])); fold_id.append(np.full(len(te), fi))
                nnz.append(int((m.coef_ != 0).sum())); params.append({"C": float(m.C)})
            out.append(dict(
                index=np.concatenate(idx), y=np.concatenate(ys), score=np.concatenate(scores),
                pred=np.concatenate(preds), fold=np.concatenate(fold_id),
                params=params, selected=[None] * len(folds), condition=cond, seed=seed,
                n_nonzero=nnz,
            ))
    return out


def fold_mean_accuracy(run):
    """The mean of the per-fold accuracies, which is a different statistic from the pooled one and is the
    one some papers report.  Computed directly rather than through evaluate(), because a fold of six or
    seven samples drawn from a 13/52 split is often single-class and the threshold metrics are then
    undefined for it while accuracy is not."""
    return float(np.mean([
        (run["pred"][run["fold"] == f] == run["y"][run["fold"] == f]).mean()
        for f in np.unique(run["fold"])
    ]))


def main() -> None:
    global y_ref_global
    B, cpgs, pheno = P.load()
    ids = np.array([p["sample"] for p in pheno])
    rep: dict = {"cohort": {"n_samples": int(B.shape[1]), "n_cpgs_after_filtering": int(B.shape[0])}}

    # ---------------------------------------------------------------- the authors' all-sample chain
    y_ref, sel_all, Z_ref = P.reference_labels(B, ROOTD)
    y_ref_global = y_ref
    resp = np.array([p["ici_response"] for p in pheno])
    rep["reference_chain"] = {
        "cluster_sizes": np.bincount(y_ref).tolist(),
        "n_selected_all_samples": int(len(sel_all)),
        "dc_pd_by_cluster": {
            str(c): {v: int(((y_ref == c) & (resp == v)).sum()) for v in ("DC", "PD", "UNK")} for c in (0, 1)
        },
    }

    # ---------------------------------------------------------------- per-fold MeDeCom fits
    jobs = P.plan_jobs(B, y_ref, sel_all, SEEDS, ROOTD, K)
    P.run_jobs(ROOTD, [v[0] for v in jobs.values()], n_jobs=N_JOBS)

    # label agreement between the in-fold target and the published all-sample target
    agree_held, agree_all, jac = [], [], []
    for (seed, fi, scope), (tag, sel, tr, te) in jobs.items():
        lab_tr, lab_te = P.labels_in_fold(ROOTD, tag, tr, te, y_ref)
        agree_held.append(float((lab_te == y_ref[te]).mean()))
        agree_all.append(float((np.concatenate([lab_tr, lab_te]) ==
                                np.concatenate([y_ref[tr], y_ref[te]])).mean()))
        if scope == "fold":
            s = set(sel.tolist()); a = set(sel_all.tolist())
            jac.append(len(s & a) / len(s | a))
    rep["label_stability"] = {
        "agreement_heldout_vs_published": [float(np.mean(agree_held)), float(np.min(agree_held)), float(np.max(agree_held))],
        "agreement_all_vs_published": [float(np.mean(agree_all)), float(np.min(agree_all)), float(np.max(agree_all))],
        "note": "fraction of samples whose in-fold cluster id equals the published all-sample cluster id",
    }
    rep["jaccard_selection_fold_vs_all_samples"] = [float(np.mean(jac)), float(np.min(jac)), float(np.max(jac))]
    rep["n_selected_all_samples"] = int(len(sel_all))
    rep["n_selected_per_fold"] = int(P.N_VARIABLE)

    # ---------------------------------------------------------------- the cluster-allocation arm
    def labels_for(scope):
        out = {}
        for s in SEEDS:
            for f in range(K):
                tag, _sel, tr, te = jobs[(s, f, scope)]
                out[(s, f)] = P.labels_in_fold(ROOTD, tag, tr, te, y_ref)
        return out

    labcache, labcache_fold = labels_for("all"), labels_for("fold")

    sel_by_cond = {
        "A":        lambda B, tr: sel_all,
        "C_varsel": lambda B, tr: P.top_variable(B, tr),
        "C_label":  lambda B, tr: sel_all,
        "B":        lambda B, tr: P.top_variable(B, tr),
    }
    y_by_cond = {
        "A":        lambda s, f, tr, te: (y_ref[tr], y_ref[te]),
        "C_varsel": lambda s, f, tr, te: (y_ref[tr], y_ref[te]),
        "C_label":  lambda s, f, tr, te: labcache[(s, f)],
        "B":        lambda s, f, tr, te: labcache_fold[(s, f)],
    }
    # The out-of-fold predictions are cached, so that a change to the summary below does not cost another
    # pass over 200 nested-cross-validation fits.  Delete the file to force a recomputation.
    cache = ROOTD / "runs_cluster.pkl"
    if cache.exists():
        runs = pickle.loads(cache.read_bytes())
    else:
        runs = oof_records(B, y_by_cond, sel_by_cond, SEEDS, K, list(sel_by_cond))
        cache.write_bytes(pickle.dumps(runs))

    # D: the majority class of the published labels, scored on the same folds
    for seed in SEEDS:
        folds = P.folds_for(y_ref, seed, K)
        idx = np.concatenate([te for _, te in folds])
        maj = np.bincount(y_ref).argmax()
        runs.append(dict(index=idx, y=y_ref[idx], score=np.full(len(idx), float(maj)),
                         pred=np.full(len(idx), maj), fold=np.concatenate(
                             [np.full(len(te), i) for i, (_, te) in enumerate(folds)]),
                         params=[{}] * len(folds), selected=[None] * len(folds),
                         condition="D", seed=seed, n_nonzero=[0] * len(folds)))

    # D_permuted: the same 5000 CpGs and the same folds, predicting a RANDOM split with the same class
    # marginal as the published clusters.  This separates "the target is a deterministic function of the
    # features" from "the target is simply imbalanced": a permuted label carries no information about the
    # methylation, so anything A gains over this is what the circularity is worth.
    for seed in SEEDS:
        y_perm = np.random.default_rng(1000 + seed).permutation(y_ref)
        folds = P.folds_for(y_ref, seed, K)
        idx, ys, sc, pr, fid, params = [], [], [], [], [], []
        for fi, (tr, te) in enumerate(folds):
            X = B[sel_all].T
            m = P.tune_and_fit(X[tr], y_perm[tr], seed)
            idx.append(te); ys.append(y_perm[te]); sc.append(m.predict_proba(X[te])[:, 1])
            pr.append(m.predict(X[te])); fid.append(np.full(len(te), fi)); params.append({"C": float(m.C)})
        runs.append(dict(index=np.concatenate(idx), y=np.concatenate(ys), score=np.concatenate(sc),
                         pred=np.concatenate(pr), fold=np.concatenate(fid), params=params,
                         selected=[None] * len(folds), condition="D_permuted", seed=seed,
                         n_nonzero=[0] * len(folds)))

    # the plan's K_<step> names, for a two-path grid where they coincide with the C_<step> of the other path
    for alias, same in P.ALIASES.items():
        for r in [x for x in runs if x["condition"] == same]:
            runs.append({**r, "condition": alias})

    # ---------------------------------------------------------------- the iRECIST arm (secondary)
    ev = np.flatnonzero((resp == "DC") | (resp == "PD"))
    y_ev = (resp[ev] == "DC").astype(int)
    rep["irecist_arm"] = {"n": int(len(ev)), "DC": int(y_ev.sum()), "PD": int((1 - y_ev).sum())}

    cache_ir = ROOTD / "runs_irecist.pkl"
    runs_ir = pickle.loads(cache_ir.read_bytes()) if cache_ir.exists() else []
    arms = [] if runs_ir else [("A", lambda B, tr: sel_all), ("B", lambda B, tr: P.top_variable(B, ev[tr]))]
    for cond, selfn in arms:
        for seed in SEEDS:
            folds = [(np.asarray(a), np.asarray(b)) for a, b in
                     StratifiedKFold(K, shuffle=True, random_state=seed).split(np.zeros(len(ev)), y_ev)]
            idx, ys, sc, pr, fid, params = [], [], [], [], [], []
            for fi, (tr, te) in enumerate(folds):
                sel = selfn(B, tr)
                X = B[sel][:, ev].T
                m = P.tune_and_fit(X[tr], y_ev[tr], seed)
                idx.append(ev[te]); ys.append(y_ev[te]); sc.append(m.predict_proba(X[te])[:, 1])
                pr.append(m.predict(X[te])); fid.append(np.full(len(te), fi)); params.append({"C": float(m.C)})
            runs_ir.append(dict(index=np.concatenate(idx), y=np.concatenate(ys), score=np.concatenate(sc),
                                pred=np.concatenate(pr), fold=np.concatenate(fid), params=params,
                                selected=[None] * len(folds), condition=cond, seed=seed))
    if not cache_ir.exists():
        cache_ir.write_bytes(pickle.dumps(runs_ir))

    # ---------------------------------------------------------------- write
    record("N0123", runs_ir, task="binary", dataset="ICI_iRECIST_DCvsPD",
           model="lasso_logistic", ids=ids, suffix="_irecist", append=False)
    t = record("N0123", runs, task="binary", dataset="ICI_LMC_cluster",
               model="lasso_logistic", ids=ids, suffix="", append=True)

    byc = t[t.metric == "accuracy"].groupby("condition").value.mean()
    rep["accuracy"] = {c: float(v) for c, v in byc.items()}
    rep["accuracy_fold_mean"] = {
        c: float(np.mean([fold_mean_accuracy(r) for r in runs if r["condition"] == c])) for c in sel_by_cond
    }
    rep["auroc"] = {c: float(v) for c, v in t[t.metric == "auroc"].groupby("condition").value.mean().items()}
    rep["n_nonzero_coefficients"] = {
        c: float(np.mean([n for r in runs if r["condition"] == c for n in r["n_nonzero"]]) ) for c in sel_by_cond
    }
    rep["ci"] = {}
    for b in ("C_varsel", "C_label", "B"):
        rep["ci"][f"A_vs_{b}"] = {
            m: list(paired_ci(runs, m, a="A", b=b)) for m in ("accuracy", "auroc", "balanced_accuracy")
        }
    full = pd.read_csv(ROOT / "results/reproduction/N0123_metrics.tsv", sep="\t")
    ir = full[full.dataset == "ICI_iRECIST_DCvsPD"]
    rep["irecist_arm"].update({
        "accuracy": {c: float(v) for c, v in ir[ir.metric == "accuracy"].groupby("condition").value.mean().items()},
        "auroc": {c: float(v) for c, v in ir[ir.metric == "auroc"].groupby("condition").value.mean().items()},
        "majority_class_accuracy": float(max(y_ev.mean(), 1 - y_ev.mean())),
        "ci_A_vs_B": {m: list(paired_ci(runs_ir, m, a="A", b="B")) for m in ("accuracy", "auroc")},
    })

    rep["interaction_accuracy"] = float(
        (rep["accuracy"]["A"] - rep["accuracy"]["B"])
        - ((rep["accuracy"]["A"] - rep["accuracy"]["C_varsel"]) + (rep["accuracy"]["A"] - rep["accuracy"]["C_label"]))
    )
    rep["seeds"] = list(SEEDS)
    rep["k_folds"] = K
    rep["medecom"] = {"kappa": P.KAPPA, "lambda": P.LAMBDA, "ninit": P.NINIT, "itermax": P.ITERMAX,
                      "implementation": "MeDeCom 1.0.1, factorize.alternate + factorize.regr"}
    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("accuracy", "accuracy_fold_mean", "label_stability",
                                          "jaccard_selection_fold_vs_all_samples", "irecist_arm")}, indent=1))


if __name__ == "__main__":
    main()
