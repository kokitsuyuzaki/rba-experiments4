"""N0266 - compute pending (condition, repetition) units of the grid, within a time budget.

Long processes are not reliably kept alive on this shared machine, so the condition grid is
computed in bounded slices: each run of this script picks up whatever units are still missing from
/data/rba4/processed/N0266/ckpt/ and stops when its budget is spent.  run.py then assembles
results.json from the checkpoints.

    PYTHONPATH=scripts python studies/N0266/grid.py [budget_seconds]
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rba4.core import oof, splits                                   # noqa: E402
from pipeline import kegg_pool_mask                                 # noqa: E402
import run as R                                                     # noqa: E402


def main(budget: float) -> None:
    d = np.load(R.PROC / "merged.npz", allow_pickle=True)
    X, y, batch, genes = d["X"], d["y"].astype(int), d["batch"], d["genes"]
    pool = kegg_pool_mask(genes, R.PROC / "kegg_pool.txt")

    units = []
    for labelled, name in ((False, "merged"), (True, "labelled")):
        seeds = list(R.SEEDS)[:2] if labelled else list(R.SEEDS)
        pipe = R.build(pool, labelled)
        for s in seeds:
            for c in R.conditions(pipe):
                units.append((name, labelled, c, s))

    start = time.time()
    done = todo = 0
    for name, labelled, c, s in units:
        ck = R.CKPT / f"{name}_{c}_seed{s}.pkl"
        if ck.exists():
            continue
        todo += 1
        if time.time() - start > budget:
            continue
        Xd = R.design(X, batch, y, labelled)
        pipe = R.build(pool, labelled)
        t0 = time.time()
        r = oof(pipe, Xd, y, splits(y, "stratified", R.K_FOLDS, s), R.conditions(pipe)[c], s,
                n_jobs=R.N_JOBS)
        ck.write_bytes(pickle.dumps({**r, "condition": c, "seed": s}))
        done += 1
        print(f"{name} {c} seed {s}: {time.time() - t0:.0f}s", flush=True)
    remaining = sum(1 for n, _, c, s in units if not (R.CKPT / f"{n}_{c}_seed{s}.pkl").exists())
    print(f"done {done} this slice; {remaining} of {len(units)} units still missing", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 480.0)
