"""N0187: the lesional-versus-non-lesional bulk classifier, with the two selection steps fitted on all samples
(A, the paper's order) and inside the training 70% (B).

Conditions (analysis_plan section 2)
  A0        there is no separate A0: the paper applies no resampling and evaluates no synthetic sample, and
            its "held-out test set (30%; n = 14)" is exactly the evaluation set of condition A. The published
            0.98 comes from one unstated random split, so A over 20 repetitions is what it is compared with.
  A         the differential-expression screen and the LASSO fitted on all 48 AD samples, then the 70:30 split
  B         both fitted inside the training 70% only
  C_de / C_lasso, K_de / K_lasso     one step moved at a time

Three things are reported beside the conditions:
  * the drop-one-lesional diagnostic, because GEO holds 21 AD lesional samples and the paper reports 20;
  * a fidelity arm in which the candidate set is fixed to the authors' own 29 genes (Supplementary Table S2),
    which pins the LASSO step to the paper's own input;
  * a patient-grouped arm, because 21 patients contribute both a lesional and a non-lesional sample. The
    authors say they split "at random without grouping by patient", so the sample-level split is the faithful
    one; the grouped arm is recorded separately (analysis_plan section 13 keeps split defects apart from the
    preprocessing leak).

Metric: AUROC on the held-out 30% (analysis_plan section 5 - the abstract's own metric for the best model).
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.model_selection import GroupShuffleSplit
from rba4 import Pipe, Stage, oof, record, run_conditions, paired_ci, splits, summarise
from rba4.metrics import ROOT as RB
from pipeline import DEScreen, FixedKeep, LassoSelect, logistic

D = Path("/data/rba4/processed/N0187")
Xdf = pd.read_pickle(D / "expr.pkl")
S = pd.read_csv(D / "samples.tsv", sep="\t")
gs = pd.read_csv(D / "ad_gene_set.tsv", sep="\t")
assert list(Xdf.index) == list(S.title), "sample order"

X = Xdf.to_numpy(float)
y = S.y.to_numpy(int)
genes = np.array(Xdf.columns)
ids = np.array(S.title)
groups = S.patient.to_numpy()
CANDIDATES = set(gs.gene[gs.candidate_fig7a])
LASSO14 = set(gs.gene[gs.lasso_selected])

TASK, DATASET, MODEL, METRIC = "binary", "GSE121212 AD skin (n=48)", "logistic regression on the LASSO features", "auroc"
TEST_SIZE = 0.3
SEEDS = range(20)
N_JOBS = 6
PUBLISHED = dict(auc_logistic=0.98, auc_plsda=0.96, auc_knn=0.86, auc_glmboost=0.85, auc_rf=0.83,
                 auc_svm=0.77, auc_dts=0.75, auc_nnet=0.70, accuracy_logistic=0.93,
                 n_train=33, n_test=14, n_test_lesional=6, n_test_non_lesional=8,
                 n_ad_gene_set=134, n_candidates=29, n_lasso=14,
                 lasso_features=sorted(LASSO14), candidate_features=sorted(CANDIDATES))


def pipe(restrict=None):
    """restrict: a boolean mask over the columns of X fixing the candidate set, for the fidelity arm."""
    stages = [Stage("de", DEScreen(alpha=0.05), leak="L1"),
              Stage("lasso", LassoSelect(cv=10), leak="L1")]
    if restrict is not None:
        stages = [Stage("fixed", FixedKeep(mask=restrict)), stages[1]]
    return Pipe(stages, logistic())


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


if __name__ == "__main__":
    t0 = time.time()

    # ---------------- which lesional sample the paper dropped ----------------
    # For each of the 21 candidate drops, how well does the screen reproduce the authors' own 29 candidates?
    les = np.flatnonzero(y == 1)
    drop_one = []
    for i in list(les) + [-1]:
        keep = np.ones(len(y), bool)
        if i >= 0:
            keep[i] = False
        d = DEScreen(alpha=0.05).fit(X[keep], y[keep])
        sel = set(genes[d.mask_])
        drop_one.append(dict(dropped=(str(ids[i]) if i >= 0 else "none (all 21 kept)"),
                             n_screened=int(d.mask_.sum()),
                             n_of_the_29_recovered=int(len(sel & CANDIDATES)),
                             jaccard_with_29=round(jac(sel, CANDIDATES), 4)))
    best = max(drop_one, key=lambda r: (r["n_of_the_29_recovered"], -abs(r["n_screened"] - 29)))
    print("drop-one diagnostic: best =", best, flush=True)

    # ---------------- the cascade under the authors' order ----------------
    de = DEScreen(alpha=0.05).fit(X, y)
    screened = genes[de.mask_]
    ls = LassoSelect(cv=10).fit(de.transform(X), y)
    chosen = screened[ls.mask_]
    print(f"all-sample cascade: 129 -> {len(screened)} screened -> {len(chosen)} LASSO", flush=True)

    # ---------------- A, B, C, K ----------------
    runs = run_conditions(pipe(), X, y, "holdout", seeds=SEEDS, test_size=TEST_SIZE, n_jobs=N_JOBS)
    t = record("N0187", runs, TASK, dataset=DATASET, model=MODEL, ids=ids)

    # ---------------- fidelity arm: the authors' own 29 candidates as the input to the LASSO ----------
    mask29 = np.array([g in CANDIDATES for g in genes])
    arms = [(s, c) for s in SEEDS for c in ("A", "B")]
    fid = Parallel(N_JOBS)(delayed(oof)(pipe(restrict=mask29), X, y,
                                        splits(y, "holdout", 10, s, None, TEST_SIZE),
                                        ({"lasso"} if c == "A" else set()), s)
                           for s, c in arms)
    fid = [{**r, "condition": c, "seed": s} for r, (s, c) in zip(fid, arms)]
    record("N0187", fid, TASK, dataset=DATASET,
           model="logistic regression, candidate set fixed to the authors' 29 genes", ids=ids,
           suffix="_fixed29", append=True)

    # ---------------- patient-grouped arm ----------------
    def gsplit(seed):
        return [(a, b) for a, b in GroupShuffleSplit(1, test_size=TEST_SIZE, random_state=seed)
                .split(X, y, groups)]

    grp = Parallel(N_JOBS)(delayed(oof)(pipe(), X, y, gsplit(s),
                                        ({"de", "lasso"} if c == "A" else set()), s)
                           for s, c in arms)
    grp = [{**r, "condition": c, "seed": s} for r, (s, c) in zip(grp, arms)]
    record("N0187", grp, TASK, dataset=DATASET,
           model="logistic regression, patient-grouped 70:30 split", ids=ids, suffix="_grouped", append=True)
    print(f"all arms done in {time.time() - t0:.0f}s", flush=True)

    # ---------------- summaries ----------------
    Sm = summarise(runs, TASK)
    Sf = summarise(fid, TASK)
    Sg = summarise(grp, TASK)
    by = lambda tab, m: tab[tab.metric == m].groupby("condition").value.agg(["mean", "std"]).to_dict("index")

    nsel, jacc = {}, {}
    for r in runs:
        v = [x for x in r["selected"] if x is not None]
        if v:
            nsel.setdefault(r["condition"], []).extend(len(x) for x in v)
            jacc.setdefault(r["condition"], []).append(
                float(np.mean([jac(set(x), set(np.flatnonzero(ls.mask_))) for x in v])))

    out = dict(
        n_samples=int(len(y)), n_lesional=int(y.sum()), n_non_lesional=int((y == 0).sum()),
        n_patients=int(S.patient.nunique()), n_patients_with_both=int((S.groupby("patient").size() == 2).sum()),
        n_genes_in_ad_set_present=int(X.shape[1]),
        published=PUBLISHED,
        drop_one_lesional_diagnostic=drop_one,
        cascade_on_all_samples=dict(
            n_screened=int(de.mask_.sum()), screened=[str(g) for g in screened],
            n_lasso=int(ls.mask_.sum()), lasso_C=float(ls.C_), lasso_features=[str(g) for g in chosen],
            n_of_the_29_recovered=int(len(set(screened) & CANDIDATES)),
            jaccard_screen_with_29=round(jac(set(screened), CANDIDATES), 4),
            n_of_the_14_recovered=int(len(set(chosen) & LASSO14)),
            jaccard_lasso_with_14=round(jac(set(chosen), LASSO14), 4)),
        n_selected_all_samples=int(ls.mask_.sum()),
        n_screened_all_samples=int(de.mask_.sum()),
        n_selected_by_condition={c: dict(median=float(np.median(v)), min=int(min(v)), max=int(max(v)))
                                 for c, v in nsel.items()},
        jaccard_to_all_sample_selection={c: float(np.mean(v)) for c, v in jacc.items()},
        metrics_by_condition={m: by(Sm, m) for m in ("auroc", "accuracy", "balanced_accuracy", "auprc",
                                                     "sensitivity", "specificity", "mcc")},
        metrics_fixed29={m: by(Sf, m) for m in ("auroc", "accuracy")},
        metrics_patient_grouped={m: by(Sg, m) for m in ("auroc", "accuracy")},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m, TASK))) for m in ("auroc", "accuracy", "balanced_accuracy")},
        ci_A_vs_C={c: list(map(float, paired_ci(runs, METRIC, TASK, a="A", b=c))) for c in ("C_de", "C_lasso")},
        ci_B_vs_K={c: list(map(float, paired_ci(runs, METRIC, TASK, a=c, b="B"))) for c in ("K_de", "K_lasso")},
        ci_A_vs_B_fixed29={m: list(map(float, paired_ci(fid, m, TASK))) for m in ("auroc", "accuracy")},
        ci_A_vs_B_patient_grouped={m: list(map(float, paired_ci(grp, m, TASK))) for m in ("auroc", "accuracy")},
        n_test=int(np.mean([len(r["y"]) for r in runs if r["condition"] == "A"])),
        seeds=list(SEEDS), test_size=TEST_SIZE, seconds=float(time.time() - t0),
    )
    a = out["metrics_by_condition"]["auroc"]
    out["delta_A_minus_B_auroc"] = float(a["A"]["mean"] - a["B"]["mean"])
    out["interaction_auroc"] = float(out["delta_A_minus_B_auroc"]
                                     - sum(a["A"]["mean"] - a[f"C_{s}"]["mean"] for s in ("de", "lasso")))
    (ROOT / "studies/N0187/results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("published", "drop_one_lesional_diagnostic", "cascade_on_all_samples")},
                     indent=1, default=float))
