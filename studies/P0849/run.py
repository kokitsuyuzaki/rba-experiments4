"""P0849: reproduce the SMENN-Hybrid evaluation and move the steps fitted on all samples inside the split.

usage: PYTHONPATH=scripts python studies/P0849/run.py [dataset ...]   (default: pima diab2019 dpd)
"""
import json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker: the host is shared
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.ensemble import GradientBoostingClassifier
from rba4 import Pipe, Stage, evaluate, paired_ci, record, run_conditions, splits
from rba4.metrics import delta
from pipeline import ColMean, EnnFit, Smote, dyn_k, paper_split

D = Path("/data/rba4/processed/P0849")
# the primary row of the aggregate tables is matched on this exact string (see scripts/statistics/aggregate.py),
# so only the primary dataset of the paper carries the bare name
MODEL = {"pima": "Gradient Boosting + SMOTE-ENN",
         "diab2019": "Gradient Boosting + SMOTE-ENN (secondary dataset)",
         "dpd": "Gradient Boosting + SMOTE-ENN (secondary dataset)"}
# Published values, Table 18/21/23 (identical in all three), 80/20 split of the SMOTE-ENN balanced table.
PUB = {"pima": dict(accuracy=0.9725, precision=0.9661, sensitivity=0.9828, f1=0.9744, auroc=0.9986),
       "diab2019": dict(accuracy=0.9881, precision=0.9909, sensitivity=0.9820, f1=0.9864, auroc=0.9998),
       "dpd": dict(accuracy=0.9903, precision=0.9990, sensitivity=0.9815, f1=0.9902, auroc=0.9990)}
JOBS = int(os.environ.get("RBA4_JOBS", 4))
SEEDS = {"pima": 20, "diab2019": 20, "dpd": 5}     # holdout: 20 repetitions; 5 for the 100,000-row table (runtime)
if os.environ.get("RBA4_SEEDS"):                   # smoke tests only
    SEEDS = {k: int(os.environ["RBA4_SEEDS"]) for k in SEEDS}


def build(imp):
    st = ([Stage("impute", ColMean(imp), leak="L2")] if len(imp) else []) + \
         [Stage("balance", Smote(), kind="resample", leak="L5")]
    return Pipe(st, EnnFit(GradientBoostingClassifier()))


def a0_sweep(X, y, imp):
    """A0 under the readings the text leaves open. Reported as provenance, never used to pick the main figure.

    The paper's own numbers imply, for PIMA, a balanced table of ~543 rows and a test part of 109
    (precision 0.9661 = 57/59, recall 0.9828 = 57/58, accuracy 0.9725 = 106/109).
    """
    out = []
    for zim in (False, True):
        for k in (None, 5):
            for st in ("all", "auto"):
                r = paper_split(X, y, imp, GradientBoostingClassifier(), seed=42, k=k, enn_strategy=st, zero_in_mean=zim)
                m = evaluate(r["y"], r["score"], r["pred"])
                out.append(dict(column_mean="with zeros" if zim else "of valid values",
                                smote_k=k or "paper rule", enn_sampling_strategy=st,
                                n_balanced=r["n_balanced"], n_test=r["n_test"],
                                **{a: round(float(m[a]), 4) for a in ("accuracy", "precision", "sensitivity", "f1", "auroc")}))
    return out


def one(name, append):
    z = np.load(D / f"{name}.npz", allow_pickle=True)
    X, y, imp = z["X"].astype(float), z["y"].astype(int), z["impute_cols"]
    t0 = time.time()
    runs = run_conditions(build(imp), X, y, "holdout", seeds=range(SEEDS[name]), test_size=0.2, n_jobs=JOBS)
    secs = time.time() - t0

    # Condition A0: the authors' own order and evaluation set, synthetic test samples included.
    a0, a0_real = [], []
    for s in [42] + list(range(SEEDS[name])):
        r = paper_split(X, y, imp, GradientBoostingClassifier(), seed=s)
        m = r.pop("real_mask")
        a0.append({**r, "condition": "A0", "seed": s})
        k = np.flatnonzero(m)
        a0_real.append({**{a: (np.asarray(b)[k] if a in ("index", "y", "score", "pred", "fold") else b)
                           for a, b in r.items()}, "condition": "A0_real_only", "seed": s})
    runs += a0 + a0_real

    tab = record("P0849", runs, "binary", dataset=name, model=MODEL[name], suffix="" if name == "pima" else f"_{name}", append=append)
    tab = tab[tab.dataset == name]              # record() returns every dataset in the file, not just this one
    piv = tab.pivot_table(index="metric", columns="condition", values="value")
    out = dict(dataset=name, n=int(len(y)), n_pos=int(y.sum()), n_features=int(X.shape[1]),
               smote_k_neighbors=dyn_k(y), n_seeds=SEEDS[name], seconds=round(secs, 1),
               published=PUB[name], conditions=sorted({r["condition"] for r in runs}),
               metrics={m: {c: round(float(v), 4) for c, v in piv.loc[m].dropna().items()} for m in piv.index},
               a0_random_state_42={k: round(float(v), 4) for k, v in
                                   evaluate(a0[0]["y"], a0[0]["score"], a0[0]["pred"]).items()},
               a0_balanced_rows=a0[0]["n_balanced"], a0_real_rows_in_balanced=a0[0]["n_real_balanced"],
               a0_test_rows=a0[0]["n_test"], a0_real_test_rows=int(len(a0_real[0]["y"])),
               a0_sweep=a0_sweep(X, y, imp),
               delta_A_minus_B={m: list(map(float, paired_ci(runs, m))) for m in ("f1", "accuracy", "auroc")},
               delta_P_minus_A0={m: round(float(delta(m, PUB[name][m], piv.loc[m, "A0"])), 4)
                                 for m in PUB[name] if m in piv.index})
    for c in out["conditions"]:
        if c in piv.columns and c not in ("A", "A0", "A0_real_only"):
            out.setdefault("delta_A_minus_cond_f1", {})[c] = round(float(delta("f1", piv.loc["f1", "A"], piv.loc["f1", c])), 4)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["pima", "diab2019", "dpd"]
    f = ROOT / "studies/P0849/results.json"
    for n in names:
        r = one(n, append=True)        # replaces only this dataset's rows, so each dataset can be rerun alone
        print(json.dumps(r, indent=1), flush=True)
        old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**old, n: r}, indent=1))     # written per dataset, so a later one cannot lose it
