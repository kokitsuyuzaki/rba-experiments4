"""N0223 — conditions A0, A, B, C_de, C_corr and D on the TCGA-THCA immune-related eRNA signature.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0223/run.py

What the paper does, and what moves between conditions
------------------------------------------------------
"All patients were randomly divided into a training cohort (n=251) and a validation cohort (n=251) at 1:1
ratio." Before that split it builds the candidate pool out of every sample:

  DE    tumour-versus-normal differential expression over all samples, intersected with the ImmPort and
        InnateDB immune gene lists -> the paper's 362 DE-IRGs, narrowed by WGCNA to 271
  CORR  Pearson correlation of the eRNA universe against those genes, |R| > 0.4 and p < 0.001 -> the
        paper's 125 immune-related eRNAs

and only then runs the univariate Cox screen and the LASSO-Cox fit, both of which it already confines to
the training half. So the two relocatable steps are DE and CORR:

  A        DE and CORR on every sample, the paper's order of operations      (leaking)
  B        DE and CORR inside the training half                             (corrected)
  C_de     DE inside the training half, CORR on every sample                (only DE corrected)
  C_corr   DE on every sample, CORR inside the training half                (only CORR corrected)
  D        the published nine genes with the published coefficients, a fixed baseline refitted nowhere
  A0       those same nine genes and coefficients scored on the whole cohort, which is how the paper's
           headline total-cohort AUC of 0.813 was produced

With two stages, C_de is also K_corr and C_corr is also K_de.

Every condition shares the folds, the seeds, the Cox screen, the LASSO grid and the metric; the only thing
that differs is which samples the pool steps saw. Rows that are never held out -- the 59 normals, the 8
metastatic samples and the second vial of a doubly-sampled patient -- are in the fitting set of every
condition in both arms: they have no survival time, so they cannot carry a test patient's outcome, and the
differential-expression step cannot run at all without the normals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["scripts", str(Path(__file__).resolve().parent)]

from rba4.core import Pipe, Stage, oof                                     # noqa: E402
from rba4.metrics import ROOT, record                                      # noqa: E402
from pipeline import CoxScreen, LassoCox, Pool, cox_score_p, td_auc, uno_auc   # noqa: E402

PROC = Path("/data/rba4/processed/N0223")
STUDY = Path(__file__).resolve().parent
SEEDS = list(range(20))
HORIZONS = (3, 5, 10)
DAY = 365.0

PUBLISHED_SIGNATURE = ["FAAHP1", "TP73-AS1", "WDFY3-AS2", "LINC01184", "AL365259.1",
                       "TMEM184A", "AC007255.1", "IQANK1", "AC084375.1"]
PUBLISHED_BETA = np.array([0.1087, 0.0749, 0.3578, 0.3184, -0.4084, 0.1747, -0.0476, 0.3280, -0.1432])
PUBLISHED_AUC = {"training": {3: 0.829, 5: 0.716, 10: 0.721},
                 "test": {3: 0.764, 5: 0.885, 10: 0.889},
                 "total": {3: 0.813, 5: 0.819, 10: 0.824}}
PUBLISHED_POOL = {"n_eRNA_universe_retrieved": 1565, "n_DEG": 3451, "n_DE_IRG": 362,
                  "n_grey_module": 271, "n_pool": 125, "n_cox_screen": 16, "n_signature": 9}

CONDITIONS = {"A": ("all", "all"), "B": ("fit", "fit"), "C_de": ("fit", "all"), "C_corr": ("all", "fit")}


# ------------------------------------------------------------------ data

def load():
    X = np.load(PROC / "expr.npy")
    genes = pd.read_csv(PROC / "genes.tsv", sep="\t")
    s = pd.read_csv(PROC / "samples.tsv", sep="\t")
    universe = np.load(PROC / "universe_mask.npy")
    immune = np.load(PROC / "immune_mask.npy")

    surv = s.in_surv.values.astype(bool)
    aux = ~surv
    y = np.column_stack([s["OS.time"].values[surv], s["OS"].values[surv]]).astype(float)
    return dict(X=X[surv], y=y, aux_X=X[aux], aux_is_tumour=(s.sample_type.values[aux] != "normal"),
                genes=genes, samples=s, universe=universe, immune=immune,
                ids=s.barcode.values[surv], sig_idx=[int(np.flatnonzero(genes.symbol.values == g)[0])
                                                     for g in PUBLISHED_SIGNATURE],
                X_all=X, surv_mask=surv)


def holdout_folds(y, seeds, min_events=3):
    """The paper's own 1:1 random split, repeated. Unstratified, as 'randomly divided' says."""
    n = len(y)
    folds, kept, ev = [], [], []
    for sd in seeds:
        perm = np.random.default_rng(1000 + sd).permutation(n)
        tr, te = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
        e = (int(y[tr, 1].sum()), int(y[te, 1].sum()))
        ev.append(e)
        if min(e) >= min_events:
            folds.append([(tr, te)])
            kept.append(sd)
    return folds, kept, ev


# ------------------------------------------------------------------ the paper's metric

def auc_set(time, event, marker, tr_time=None, tr_event=None):
    out = {}
    for h in HORIZONS:
        out[f"auc_{h}y"] = td_auc(time, event, marker, h * DAY)
    if tr_time is not None:
        for h in HORIZONS:
            out[f"uno_{h}y"] = uno_auc(tr_time, tr_event, time, event, marker, h * DAY)
    from lifelines.utils import concordance_index
    out["cindex"] = (concordance_index(time, -np.asarray(marker), event)
                     if np.ptp(marker) > 0 else float("nan"))
    return out


# ------------------------------------------------------------------ conditions

def run_condition(d, name, folds, seeds):
    de_scope, corr_scope = CONDITIONS[name]
    runs = []
    for sd, f in zip(seeds, folds):
        pool = Pool(universe=d["universe"], immune=d["immune"], aux_X=d["aux_X"],
                    aux_is_tumour=d["aux_is_tumour"], all_X=d["X"],
                    scope=corr_scope, de_scope=de_scope)
        pipe = Pipe(stages=[Stage("pool", pool, leak="L1_L2" if "all" in (de_scope, corr_scope) else ""),
                            Stage("cox", CoxScreen(alpha=0.05, min_k=2, max_k=200), leak="")],
                    est=LassoCox(random_state=sd))
        r = oof(pipe, d["X"], d["y"], f, leaky=(), seed=sd, nested=False, n_jobs=1)
        r["condition"], r["seed"] = name, sd
        runs.append(r)
        print(f"  {name} seed {sd}: pool kept {len(r['selected'][0]) if r['selected'][0] is not None else 0}"
              f" after the Cox screen", flush=True)
    return runs


def run_D(d, folds, seeds):
    """The published nine genes and coefficients: fixed, so only the evaluation rows change."""
    runs = []
    E = d["X"][:, d["sig_idx"]]
    marker = E @ PUBLISHED_BETA
    for sd, f in zip(seeds, folds):
        tr, te = f[0]
        runs.append(dict(index=te, y=d["y"][te], score=marker[te], pred=marker[te],
                         fold=np.zeros(len(te), int), params=[{}], selected=[np.asarray(d["sig_idx"])],
                         condition="D", seed=sd))
    return runs


# ------------------------------------------------------------------ evaluation

def evaluate_runs(runs, d):
    rows = []
    for r in runs:
        y = r["y"]
        m = auc_set(y[:, 0], y[:, 1], np.asarray(r["score"], float))
        rows.append(dict(condition=r["condition"], seed=r["seed"], n_test=len(y),
                         events=int(y[:, 1].sum()),
                         n_features=int(len(r["selected"][0])) if r["selected"][0] is not None else 0, **m))
    return pd.DataFrame(rows)


def paired(tab, metric, a="A", b="B"):
    """Paired difference across the shared splits, with a split-level bootstrap interval."""
    A = tab[tab.condition == a].set_index("seed")[metric]
    B = tab[tab.condition == b].set_index("seed")[metric]
    common = sorted(set(A.index) & set(B.index))
    dif = np.asarray([A[s] - B[s] for s in common], float)
    dif = dif[np.isfinite(dif)]
    if len(dif) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    g = np.random.default_rng(0)
    bs = [np.mean(g.choice(dif, len(dif), replace=True)) for _ in range(10000)]
    return float(dif.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(dif)


def append_paper_metric_rows():
    """Add the paper's own statistic to results/reproduction/N0223_metrics.tsv.

    `rba4.metrics.evaluate(task="survival")` knows only the C-index, so the time-dependent AUC this paper
    actually reports would otherwise live only in results.json, and plan section 10 aggregates by metric
    family out of the TSV. Rather than change the shared library, the extra rows are recomputed here from
    the stored out-of-fold predictions and concatenated onto whatever the file already holds; the existing
    `cindex` rows are kept untouched.

    Each repetition of this design is a single 1:1 hold-out, so there is exactly one fold per condition and
    seed and the fold mean of the paper's statistic is identical to the pooled value. Plan section 6 asks
    for both when they differ; here they cannot, and `fold_mean_equals_pooled` in results.json records that
    rather than storing a duplicate column.
    """
    f = ROOT / "results/reproduction/N0223_metrics.tsv"
    pred = pd.read_csv(ROOT / "results/predictions/N0223.tsv.gz", sep="\t")
    prev = pd.read_csv(f, sep="\t")
    keep = prev[~prev.metric.astype(str).str.startswith("td_auc_")]

    rows = []
    for (cond, seed), grp in pred.groupby(["condition", "seed"]):
        t = grp["y"].astype(str).str.split("|").str[0].astype(float).to_numpy()
        e = grp["y"].astype(str).str.split("|").str[1].astype(float).to_numpy()
        marker = grp["score"].astype(float).to_numpy()
        assert grp["fold"].nunique() == 1, "this design has one hold-out fold per repetition"
        for h in HORIZONS:
            rows.append(dict(study_id="N0223", dataset=keep.dataset.iloc[0], model=keep.model.iloc[0],
                             condition=cond, seed=int(seed), metric=f"td_auc_{h}y",
                             value=td_auc(t, e, marker, h * DAY), task="survival"))
    out = pd.concat([keep, pd.DataFrame(rows)[keep.columns]], ignore_index=True)
    out.to_csv(f, sep="\t", index=False, float_format="%.6g")
    print(f"metrics TSV: {len(keep)} existing rows kept, {len(rows)} td_auc rows appended "
          f"({sorted(out.metric.unique())})")
    return out


def jaccard(sets):
    out = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = set(sets[i]), set(sets[j])
            out.append(len(a & b) / max(1, len(a | b)))
    return float(np.mean(out)) if out else float("nan")


def main() -> None:
    d = load()
    folds, seeds, ev = holdout_folds(d["y"], SEEDS)
    n_ev = int(d["y"][:, 1].sum())
    print(f"survival cohort {len(d['y'])} patients, {n_ev} events "
          f"({[int(((d['y'][:,0] <= h*DAY) & (d['y'][:,1] == 1)).sum()) for h in HORIZONS]} by {HORIZONS} years)")
    print(f"{len(folds)} of {len(SEEDS)} 1:1 splits usable (>=3 events each side); events per split: {ev}")
    print(f"auxiliary rows in every fitting set: {len(d['aux_X'])} "
          f"({int((~d['aux_is_tumour']).sum())} normal, {int(d['aux_is_tumour'].sum())} tumour)")

    # ---------------- A0: the published signature and coefficients on the whole cohort
    E = d["X"][:, d["sig_idx"]]
    t, e = d["y"][:, 0], d["y"][:, 1]
    a0 = {"total_cohort": auc_set(t, e, E @ PUBLISHED_BETA),
          "published_total_cohort": PUBLISHED_AUC["total"],
          "n_cohort": int(len(t)), "n_events": n_ev}
    print("A0 total cohort:", {k: round(v, 4) for k, v in a0["total_cohort"].items()})

    # ---------------- the all-sample pool, for n_selected_all_samples
    pool_all = Pool(universe=d["universe"], immune=d["immune"], aux_X=d["aux_X"],
                    aux_is_tumour=d["aux_is_tumour"], all_X=d["X"], scope="all", de_scope="all").fit(d["X"])
    pool_all_idx = np.flatnonzero(pool_all.get_support())
    cox_all = CoxScreen(alpha=0.05, min_k=2, max_k=200).fit(d["X"][:, pool_all_idx], d["y"])
    print(f"all-sample pool: {pool_all.n_deg_} DEG, {pool_all.n_de_immune_} DE immune, "
          f"{len(pool_all_idx)} pool, {int(cox_all.get_support().sum())} after the Cox screen")

    # ---------------- conditions
    runs = []
    for name in CONDITIONS:
        print(f"condition {name} ({CONDITIONS[name]})", flush=True)
        runs += run_condition(d, name, folds, seeds)
    runs += run_D(d, folds, seeds)

    tab = evaluate_runs(runs, d)
    tab.to_csv(STUDY / "condition_table.tsv", sep="\t", index=False, float_format="%.6g")
    print(tab.groupby("condition")[["auc_3y", "auc_5y", "auc_10y", "cindex", "n_features"]].mean().round(4))

    # ---------------- result files the audit expects
    record("N0223", runs, task="survival", dataset="TCGA-THCA_surrogate_universe",
           model="LASSO-Cox eRNA risk score", ids=d["ids"])
    append_paper_metric_rows()        # the C-index alone is not the statistic this paper reported

    # Per-split selected gene sets, in ORIGINAL gene coordinates. rba4's `selected` holds the last
    # get_support() in the column space that stage was handed, which for the Cox screen is the pool-reduced
    # space, so it has to be composed back through the pool's mask before it can be compared with the
    # all-sample selection. The stages are cheap, so they are simply refitted here.
    sel_pool, sel_cox = {}, {}
    for c, (de_scope, corr_scope) in CONDITIONS.items():
        sel_pool[c], sel_cox[c] = [], []
        for sd, f in zip(seeds, folds):
            tr = f[0][0]
            p = Pool(universe=d["universe"], immune=d["immune"], aux_X=d["aux_X"],
                     aux_is_tumour=d["aux_is_tumour"], all_X=d["X"],
                     scope=corr_scope, de_scope=de_scope).fit(d["X"][tr])
            pidx = np.flatnonzero(p.get_support())
            cs = CoxScreen(alpha=0.05, min_k=2, max_k=200).fit(d["X"][np.ix_(tr, pidx)], d["y"][tr])
            sel_pool[c].append(pidx.tolist())
            sel_cox[c].append(pidx[cs.get_support()].tolist())
        print(f"  {c}: pool {np.mean([len(s) for s in sel_pool[c]]):.0f} genes, "
              f"after Cox screen {np.mean([len(s) for s in sel_cox[c]]):.0f}", flush=True)

    cox_all_idx = set(pool_all_idx[cox_all.get_support()].tolist())
    pool_all_set = set(pool_all_idx.tolist())
    jac = {c: {"pool_between_splits": jaccard(sel_pool[c]),
               "cox_selection_between_splits": jaccard(sel_cox[c])} for c in CONDITIONS}
    jac_vs_all = {c: {"pool_vs_all_sample_pool":
                      float(np.mean([len(pool_all_set & set(s)) / max(1, len(pool_all_set | set(s)))
                                     for s in sel_pool[c]])),
                      "cox_selection_vs_all_sample_selection":
                      float(np.mean([len(cox_all_idx & set(s)) / max(1, len(cox_all_idx | set(s)))
                                     for s in sel_cox[c]]))} for c in CONDITIONS}

    out = {
        "published": {"auc": PUBLISHED_AUC, "pool_chain": PUBLISHED_POOL,
                      "signature": PUBLISHED_SIGNATURE, "coefficients": PUBLISHED_BETA.tolist(),
                      "primary_published_value": 0.813,
                      "primary_published_value_note":
                          "total-cohort 3-year AUC; the total cohort contains the 251 training patients the "
                          "LASSO was fitted on, so the paper's headline value is partly in-sample"},
        "A0": a0,
        "metric_rows_in_tsv": ["cindex", "td_auc_3y", "td_auc_5y", "td_auc_10y"],
        "fold_mean_equals_pooled": True,
        "fold_mean_note": ("one hold-out fold per condition and seed, so the fold mean of the paper's "
                           "statistic is identical to the pooled value (plan section 6)"),
        "events_source": ("/data/rba4/raw/N0223/TCGA-THCA.survival.tsv.gz, columns OS (event indicator) "
                          "and OS.time (days), joined to the STAR-counts barcodes in prepare.py"),
        "cohort": {"n_patients": int(len(t)), "n_events": n_ev,
                   "events_by_horizon": {f"{h}y": int(((t <= h * DAY) & (e == 1)).sum()) for h in HORIZONS},
                   "n_aux_rows": int(len(d["aux_X"])),
                   "n_splits_requested": len(SEEDS), "n_splits_used": len(folds),
                   "events_per_split": ev},
        "n_selected_all_samples": int(len(pool_all_idx)),
        "n_selected_all_samples_detail": {
            "n_DEG_all_samples": int(pool_all.n_deg_),
            "n_DE_immune_all_samples": int(pool_all.n_de_immune_),
            "n_pool_all_samples": int(len(pool_all_idx)),
            "n_after_cox_screen_all_samples": int(cox_all.get_support().sum()),
            "paper_equivalents": PUBLISHED_POOL},
        "jaccard_between_splits": jac,
        "jaccard_vs_all_sample_selection": jac_vs_all,
        "n_selected_per_split": {c: {"pool": [len(s) for s in sel_pool[c]],
                                     "after_cox_screen": [len(s) for s in sel_cox[c]]}
                                 for c in CONDITIONS},
        "conditions": {c: {k: float(v) for k, v in
                           tab[tab.condition == c][["auc_3y", "auc_5y", "auc_10y", "cindex", "n_features"]]
                           .mean().items()} for c in tab.condition.unique()},
        "deltas": {},
    }
    for metric in ("auc_3y", "auc_5y", "auc_10y", "cindex"):
        for b in ("B", "C_de", "C_corr", "D"):
            pt, lo, hi, n = paired(tab, metric, "A", b)
            out["deltas"][f"A_minus_{b}_{metric}"] = [pt, lo, hi, n]
    (STUDY / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["deltas"], indent=1, default=float))


if __name__ == "__main__":
    # --metrics-only recomputes the paper's statistic from the stored predictions and rewrites the metrics
    # TSV, without rerunning the conditions. Everything it needs is in results/predictions/N0223.tsv.gz.
    if "--metrics-only" in sys.argv:
        append_paper_metric_rows()
    else:
        main()
