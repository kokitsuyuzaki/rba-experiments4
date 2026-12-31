"""N0263 - conditions A, B, C and K for the glioma immune-related signature (IRS).

Two fitted steps are audited, both of which the paper runs with the validation cohorts in view:

  cox     the univariate Cox screen that turns the subtype DEG pool into the prognostic gene set
          ("we firstly performed univariate cox regression analysis on the DEGs in all cohorts")
  tuning  the choice of machine-learning combination, made on the C-index of the reporting cohorts
          ("to determine an optimal IRS with highest C-index value")

The paper's own design is used as the outer split: the model is fitted on TCGA and reported on the
external cohorts.  Both arms therefore score exactly the same external samples, which is what makes
the paired bootstrap legitimate.

  A   cox fitted on every cohort's survival; combination chosen by mean per-cohort C-index over
      TCGA + GSE16011 + GSE43378.  This is the published order of operations.
  B   cox fitted on TCGA only; combination chosen by inner cross-validation inside TCGA only.
  C_cox / K_tuning   cox corrected, combination still chosen on the reporting cohorts.
  C_tuning / K_cox   combination corrected, cox still fitted on every cohort.

With exactly two audited steps C_cox and K_tuning denote the same leaking set, as do C_tuning and
K_cox; both names are written out so the condition table has the shape the aggregation expects.

Run: cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0263/run.py
"""
from __future__ import annotations

import json
import sys
import time as T
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from coxfast import cindex                                    # noqa: E402
from pipeline import COMBOS, Combo, CoxFilter, ScreenCache    # noqa: E402
from rba4.metrics import ROOT, paired_ci, record              # noqa: E402

PROC = Path("/data/rba4/processed/N0263")
SEEDS = range(5)          # plan section 6: one repetition is ~50 min of CPU, so 5 not 20 (recorded)
INNER_K = 5
N_JOBS = 2
TRAIN = "TCGA"


# ---------------------------------------------------------------- data

def load():
    X = np.load(PROC / "X.npy").astype(float)
    genes = (PROC / "genes.txt").read_text().split()
    pool = [g for g in (PROC / "pool.txt").read_text().split() if g in set(genes)]
    s = pd.read_csv(PROC / "samples.tsv", sep="\t")
    idx = [genes.index(g) for g in pool]
    return X[:, idx], pool, s


def inner_folds(n, event, k, seed):
    from sklearn.model_selection import StratifiedKFold
    ev = np.asarray(event, int)
    return list(StratifiedKFold(min(k, max(2, ev.sum())), shuffle=True,
                                random_state=seed).split(np.arange(n), ev))


# ---------------------------------------------------------------- one condition

def one(X, s, cohorts, leaky, cond, seed, combos):
    """Fit one condition and return the rba4 run dict over the external samples."""
    t0 = T.time()
    time_, event = s["OS.time"].values.astype(float), s["OS"].values.astype(int)
    tr = np.flatnonzero((s.cohort == TRAIN).values)
    te = np.flatnonzero((s.cohort != TRAIN).values)
    assert not set(tr) & set(te)

    # --- step 1: the univariate Cox screen, kept in every cohort the fitting rows contain
    coh = s.cohort.values
    rows = np.arange(len(X)) if "cox" in leaky else tr
    filt = CoxFilter().fit(X[rows], time_[rows], event[rows], groups=coh[rows])
    keep = np.flatnonzero(filt.get_support())
    Xf = X[:, keep]

    cache = ScreenCache()

    def fit_on(rows_idx, name, key):
        return Combo(name, seed, cache, key).fit(Xf[rows_idx], time_[rows_idx], event[rows_idx])

    # --- step 2: the choice of combination
    scores = {}
    if "tuning" in leaky:
        # the paper's rule: C-index in every cohort, the best mean wins
        for name in combos:
            try:
                m = fit_on(tr, name, "train")
                per = []
                for c in cohorts:
                    i = np.flatnonzero((s.cohort == c).values)
                    per.append(cindex(time_[i], event[i], m.risk(Xf[i])))
                scores[name] = float(np.mean(per))
            except Exception:
                scores[name] = np.nan
    else:
        # honest alternative: inner cross-validation inside the training cohort only
        folds = inner_folds(len(tr), event[tr], INNER_K, seed)
        for name in combos:
            per = []
            for a, b in folds:
                ia, ib = tr[a], tr[b]
                try:
                    if "cox" in leaky:
                        Xi, ja = Xf, np.arange(Xf.shape[1])
                    else:
                        # B refits the screen inside each inner training fold as well
                        fi = CoxFilter().fit(X[ia], time_[ia], event[ia], groups=coh[ia])
                        ja = np.flatnonzero(fi.get_support())
                        Xi = X[:, ja]
                    mi = Combo(name, seed, cache, f"in{a[0]}_{len(a)}_{len(ja)}").fit(
                        Xi[ia], time_[ia], event[ia])
                    per.append(cindex(time_[ib], event[ib], mi.risk(Xi[ib])))
                except Exception:
                    pass
            scores[name] = float(np.mean(per)) if per else np.nan

    best = max((v, k) for k, v in scores.items() if np.isfinite(v))[1]
    model = fit_on(tr, best, "train")
    risk = model.risk(Xf[te])

    sel = np.asarray(model.support())
    return dict(index=te, y=np.column_stack([time_[te], event[te]]), score=np.asarray(risk, float),
                pred=np.asarray(risk, float), fold=np.zeros(len(te), int),
                params=[{"combination": best}], selected=[keep[sel] if len(sel) else keep],
                condition=cond, seed=seed,
                aux=dict(n_cox_kept=int(len(keep)), cox_kept=[int(i) for i in keep],
                         n_passing=int(filt.n_passing_),
                         best=best, scores=scores, signature=[int(i) for i in keep[sel]],
                         per_cohort={c: float(cindex(time_[np.flatnonzero((s.cohort == c).values)],
                                                     event[np.flatnonzero((s.cohort == c).values)],
                                                     model.risk(Xf[np.flatnonzero((s.cohort == c).values)])))
                                     for c in cohorts},
                         seconds=round(T.time() - t0, 1)))


# ---------------------------------------------------------------- A0

def a0(X_all, genes, s, cohorts):
    """The authors' own final model on their own eight genes, against Supplementary Table 2."""
    from pipeline import StepCox, SuperPC
    sig = pd.read_csv(PROC / "published_signature.tsv", sep="\t")
    have = [g for g in sig.gene if g in set(genes)]
    if len(have) < len(sig.gene):
        return {"status": "incomplete", "missing": [g for g in sig.gene if g not in set(genes)]}
    cols = [genes.index(g) for g in have]
    Xs = X_all[:, cols]
    time_, event = s["OS.time"].values.astype(float), s["OS"].values.astype(int)
    tr = np.flatnonzero((s.cohort == TRAIN).values)
    sc = StepCox("both").fit(Xs[tr], time_[tr], event[tr])
    kept = [have[i] for i in sc.support()]
    sp = SuperPC(random_state=0).fit(Xs[tr][:, sc.support()], time_[tr], event[tr])
    coef = dict(zip(kept, np.asarray(sp.coef_, float)))
    pub = dict(zip(sig.gene, sig.cox_coef.astype(float)))
    both = [g for g in have if g in coef]
    r = float(np.corrcoef([coef[g] for g in both], [pub[g] for g in both])[0, 1]) if len(both) > 2 else float("nan")
    sign = float(np.mean([np.sign(coef[g]) == np.sign(pub[g]) for g in both])) if both else float("nan")
    risk = sp.risk(Xs[:, sc.support()])
    return {"status": "ok", "stepcox_kept": kept,
            "superpc_threshold": float(sp.thr_), "superpc_components": int(sp.ncomp_),
            "implied_gene_coefficients": {k: round(v, 6) for k, v in coef.items()},
            "published_cox_coefficients": {k: round(v, 6) for k, v in pub.items()},
            "coefficient_correlation": r, "sign_agreement": sign,
            "per_cohort_cindex": {c: round(float(cindex(
                time_[np.flatnonzero((s.cohort == c).values)],
                event[np.flatnonzero((s.cohort == c).values)],
                risk[np.flatnonzero((s.cohort == c).values)])), 4) for c in cohorts}}


# ---------------------------------------------------------------- main

def main():
    X, pool, s = load()
    genes_all = (PROC / "genes.txt").read_text().split()
    X_all = np.load(PROC / "X.npy").astype(float)
    cohorts = [c for c in s.cohort.unique()]
    combos = sorted(COMBOS())
    print(f"pool={X.shape[1]} genes, samples={len(s)}, cohorts={dict(s.cohort.value_counts())}, "
          f"combinations={len(combos)}", flush=True)

    conds = {"A": {"cox", "tuning"}, "B": set(),
             "C_cox": {"tuning"}, "K_tuning": {"tuning"},
             "C_tuning": {"cox"}, "K_cox": {"cox"}}
    # C_cox and K_tuning are the same leaking set, as are C_tuning and K_cox; compute each set once
    distinct = {"A": {"cox", "tuning"}, "B": set(), "C_cox": {"tuning"}, "C_tuning": {"cox"}}

    jobs = [(c, sd) for sd in SEEDS for c in distinct]
    out = Parallel(N_JOBS, verbose=10)(
        delayed(one)(X, s, cohorts, distinct[c], c, sd, combos) for c, sd in jobs)

    runs = list(out)
    for r in list(runs):                       # mirror the duplicate condition names
        if r["condition"] == "C_cox":
            runs.append({**r, "condition": "K_tuning"})
        if r["condition"] == "C_tuning":
            runs.append({**r, "condition": "K_cox"})

    aux = {}
    for r in runs:
        aux.setdefault(r["condition"], {})[r["seed"]] = r.pop("aux")

    ids = s["sample"].values
    record("N0263", runs, task="survival", dataset="TCGA_train_external_test",
           model="IRS combination framework", ids=ids)

    res = {"design": {
        "train_cohort": TRAIN, "test_cohorts": [c for c in cohorts if c != TRAIN],
        "n_train": int((s.cohort == TRAIN).sum()), "n_test": int((s.cohort != TRAIN).sum()),
        "n_combinations": len(combos), "paper_n_combinations": 101,
        "repetitions": len(list(SEEDS)), "inner_k": INNER_K,
        "pool_genes": len(pool)}}

    # the plan's primary statistic, plus the paper's own per-cohort statistic
    tab = pd.read_csv(ROOT / "results/reproduction/N0263_metrics.tsv", sep="\t")
    res["pooled_cindex"] = {c: round(float(tab[(tab.condition == c) & (tab.metric == "cindex")].value.mean()), 4)
                            for c in conds}
    res["per_cohort_cindex"] = {c: {k: round(float(np.mean([aux[c][sd]["per_cohort"][k] for sd in SEEDS])), 4)
                                    for k in cohorts} for c in conds}
    res["chosen_combination"] = {c: [aux[c][sd]["best"] for sd in SEEDS] for c in conds}
    res["seconds"] = {c: [aux[c][sd]["seconds"] for sd in SEEDS] for c in conds}

    # --- the keys the aggregation reads
    res["n_selected_all_samples"] = int(np.mean([aux["A"][sd]["n_cox_kept"] for sd in SEEDS]))
    res["n_selected_per_fold"] = {c: [aux[c][sd]["n_cox_kept"] for sd in SEEDS] for c in conds}
    res["n_passing_p05_uncapped"] = {c: [aux[c][sd]["n_passing"] for sd in SEEDS] for c in conds}
    res["paper_n_selected"] = 42
    jac = []
    for sd in SEEDS:
        a, b = set(aux["A"][sd]["cox_kept"]), set(aux["B"][sd]["cox_kept"])
        jac.append(len(a & b) / max(len(a | b), 1))
    res["jaccard_selection_A_vs_B"] = round(float(np.mean(jac)), 4)
    res["signature_size"] = {c: [len(aux[c][sd]["signature"]) for sd in SEEDS] for c in conds}

    res["ci"] = {}
    for a, b in (("A", "B"), ("C_cox", "B"), ("C_tuning", "B"), ("A", "C_cox"), ("A", "C_tuning")):
        try:
            res["ci"][f"{a}_vs_{b}_cindex"] = [round(v, 5) for v in
                                               paired_ci(runs, "cindex", "survival", a, b, n=1000)]
        except Exception as e:
            res["ci"][f"{a}_vs_{b}_cindex"] = f"not computed: {type(e).__name__}: {e}"

    res["A0"] = a0(X_all, genes_all, s, cohorts)
    res["prepare_check"] = json.loads((HERE / "prepare_check.json").read_text())
    res["combination_scores"] = {c: aux[c][min(SEEDS)]["scores"] for c in distinct}

    # the paper reports a per-cohort C-index, not a pooled one, so the per-cohort and cohort-mean
    # rows are appended to the metrics file from the predictions just written (plan section 6)
    from metrics_rows import append_rows
    append_rows()

    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("combination_scores", "prepare_check")}, indent=1, default=str))


if __name__ == "__main__":
    main()
