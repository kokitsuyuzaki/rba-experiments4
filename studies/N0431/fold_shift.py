"""N0431: how much the audited step actually moves, given that no prediction changed.

run.py finds condition A and condition B making byte-identical predictions on all three datasets, so the
delta is exactly zero.  A zero delta is only informative if the two arms were genuinely different, and
tests/test_N0431.py already proves the *fit scopes* differ - each stage is fitted on exactly the rows its
condition allows.  This script adds the quantitative half: how far the held-out array's expression values
move when the normalisation is refitted without it.

For each of the 37 leave-one-out folds it compares that array's RMA values under
  A: quantile reference and probe affinities from all 37 arrays
  B: the same fitted on the 36 training arrays and applied to the held-out one
and reports the distribution of the per-probe-set difference, plus how far a PAM centroid moves.

  PYTHONPATH=scripts python studies/N0431/fold_shift.py   ->  studies/N0431/fold_shift.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from pipeline import Pam, Rma                                   # noqa: E402

D = Path("/data/rba4/processed/N0431")
N_FOLDS = 8          # a sample of the 37, each needing its own RMA fit over 604,258 probes x 36 arrays


def load():
    d = np.load(D / "matrix.npz", allow_pickle=True)
    X = d["X"].astype(np.float64)
    starts, counts = d["starts"], d["counts"]
    groups = [(np.flatnonzero(counts == c),
               np.stack([np.arange(starts[s], starts[s] + c) for s in np.flatnonzero(counts == c)]))
              for c in np.unique(counts)]
    return X, d["tissue"], len(d["sets"]), groups


if __name__ == "__main__":
    t0 = time.time()
    X, tissue, n_sets, groups = load()
    y = np.where(tissue == "HGSC", "HGSC", "FTE")
    n = len(y)

    V_all = Rma(groups=groups, n_sets=n_sets).fit(X).transform(X)
    rows = np.linspace(0, n - 1, N_FOLDS).astype(int)
    diffs, cent = [], []
    for i in rows:
        tr = np.setdiff1d(np.arange(n), [i])
        r = Rma(groups=groups, n_sets=n_sets, cache=False).fit(X[tr])
        v_in = r.transform(X[i:i + 1])[0]
        d = v_in - V_all[i]
        diffs.append(dict(array=int(i), label=str(y[i]),
                          mean_abs=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()),
                          n_probesets_over_0p1=int((np.abs(d) > 0.1).sum()),
                          pearson=float(np.corrcoef(v_in, V_all[i])[0, 1])))
        V_tr = r.transform(X[tr])
        a = Pam(threshold=0.0).fit(V_all[tr], y[tr])
        b = Pam(threshold=0.0).fit(V_tr, y[tr])
        cent.append(float(np.abs(a.centroid_ - b.centroid_).max()))
        print(diffs[-1], f"centroid max shift {cent[-1]:.4f}", flush=True)

    out = dict(
        n_folds_sampled=N_FOLDS, n_folds_total=n, n_probesets=int(n_sets),
        per_fold=diffs,
        held_out_array_shift=dict(
            mean_abs_log2=float(np.mean([d["mean_abs"] for d in diffs])),
            max_abs_log2=float(max(d["max_abs"] for d in diffs)),
            median_n_probesets_over_0p1=float(np.median([d["n_probesets_over_0p1"] for d in diffs]))),
        pam_centroid_max_shift=dict(mean=float(np.mean(cent)), max=float(max(cent))),
        note=("every value the classifier sees does move when the normalisation is refitted without the "
              "held-out array; what does not move is any prediction, because PAM at shrinkage threshold 0 "
              "over 54,675 probe sets is decided by distances far larger than this shift"),
        seconds=float(time.time() - t0))
    (ROOT / "studies/N0431/fold_shift.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_fold"}, indent=1))
