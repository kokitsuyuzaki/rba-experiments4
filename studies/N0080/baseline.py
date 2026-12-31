"""N0080: condition D, the plan's simple baseline, on the same folds and seeds as run.py.

A Cox model on the three clinical covariates the paper itself adjusts for - age at diagnosis, FIGO
clinical stage and whether radiotherapy was given - with nothing learned from the expression matrix. It
answers the question the signature's C-index on its own does not: how much of the discrimination needs
the 187 genes at all.

Kept out of run.py because the condition set there takes about 2.5 hours and this was added afterwards;
the folds, seeds and scoring are identical, and the rows are appended to the study's metrics file under
their own model name so the A/B rows are untouched.

  PYTHONPATH=scripts python studies/N0080/baseline.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import evaluate, record, splits                               # noqa: E402

D = Path("/data/rba4/processed/N0080")
surv = pd.read_pickle(D / "surv.pkl")
y = surv[["OS_months", "event"]].values.astype(float)
ids = np.array(surv.index)
SEEDS = [20261011 + r for r in range(5)]          # the authors' BASE_SEED + rep, as in run.py
STAGES = sorted({s for s in surv.stage if s})


def design():
    """Age in years, FIGO stage as its ordinal rank, radiotherapy as 0/1. Missing values get the
    cohort median, which is a fixed rule and not a fitted step."""
    age = pd.to_numeric(surv.age, errors="coerce").values.astype(float)
    age = np.where(np.isnan(age), np.nanmedian(age), age)
    stage = np.array([STAGES.index(s) if s in STAGES else -1 for s in surv.stage], float)
    stage = np.where(stage < 0, np.median(stage[stage >= 0]), stage)
    radio = np.array([1.0 if r == "YES" else 0.0 for r in surv.radiotherapy])
    return np.column_stack([age, stage, radio])


def cox_fit(X, t, e):
    """Multivariable Cox PH on three covariates. lifelines rather than pipeline.cox_univariate, which is
    a per-column univariate solver; three columns over fifty folds is cheap either way."""
    from lifelines import CoxPHFitter
    d = pd.DataFrame(X, columns=["age", "stage", "radio"])
    d["T"], d["E"] = t, e
    m = CoxPHFitter(penalizer=1e-4).fit(d, "T", "E")
    return m.params_.values


if __name__ == "__main__":
    X = design()
    print(f"{X.shape[0]} patients, covariates age / stage ({len(STAGES)} levels) / radiotherapy",
          flush=True)
    runs = []
    for seed in SEEDS:
        t0 = time.time()
        idx, sc = [], []
        for tr, te in splits(y[:, 1], "kfold", 10, seed):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd < 1e-9, 1.0, sd)
            b = cox_fit((X[tr] - mu) / sd, y[tr, 0], y[tr, 1].astype(int))
            idx.append(te)
            sc.append((X[te] - mu) / sd @ b)
        i = np.concatenate(idx)
        runs.append(dict(index=i, y=y[i], score=np.concatenate(sc), pred=np.concatenate(sc),
                         fold=np.concatenate([[k] * len(a) for k, a in enumerate(idx)]),
                         params=[{}], selected=[None], condition="D", seed=seed,
                         seconds=time.time() - t0))
        print(f"  D seed {seed} cindex {evaluate(runs[-1]['y'], runs[-1]['score'], None, 'survival')['cindex']:.4f}",
              flush=True)
    record("N0080", runs, "survival", dataset="TCGA-CESC", model="clinical Cox baseline (age, stage, "
           "radiotherapy)", ids=ids, suffix="_D", append=True)
    per = [evaluate(r["y"], r["score"], None, "survival")["cindex"] for r in runs]
    out = dict(n_samples=int(len(y)), covariates=["age", "clinical_stage", "radiotherapy"],
               stage_levels=STAGES, seeds=SEEDS,
               pooled_oof_cindex_per_seed=[float(v) for v in per],
               pooled_oof_cindex_mean=float(np.mean(per)), sd_over_seeds=float(np.std(per, ddof=1)),
               note="condition D of the plan: a Cox model on the paper's own clinical covariates, every "
                    "step inside the training fold, on the same ten-fold splits and seeds as run.py")
    (Path(__file__).parent / "baseline.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
