"""N0124: the two statistics exactly as Supplementary Note 1 defines them.

Supplementary Note 1 (Data_Sheet_1.docx) is explicit about both denominators:

    for resampling <- 1 : 10
      Randomly select 5 predictions for each patient
      For single-cell accuracies calculation:
        single-cell accuracy = # of correctly predicted spectra for 94 patients / (94 x 5)
      For patient-level accuracies calculation:
        if max(freq) >= 3 for 5 predictions: compute the final diagnosis via majority vote
        if max(freq) <= 2 for 5 predictions: resample another 5 spectra and predict again
                                            until max(freq) >= 3
        patient-level accuracy = # of correctly predicted patient / 94

So the published 91.0 % is **not** the accuracy over every held-out spectrum: it is the accuracy
over 5 predictions for each of the 94 patients, 470 spectra per resampling. And the patient-level
denominator is 94, one decision per patient, not one per held-out (patient, fold) pair.

This script recomputes both from the saved out-of-fold predictions, so the expensive conditions
are not rerun. Each patient contributes the fold in which it was first held out, giving exactly
94 patients per repetition.

    PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0124/paper_metric.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import pipeline as P  # noqa: E402

PROC = Path("/data/rba4/processed/N0124")
N_PATIENTS = 94
BLOCK = 5


def pools(d, strain):
    """For each (condition, seed, patient) the predictions of the fold it was first held out in."""
    d = d.copy()
    d["strain"] = strain[d["index"].to_numpy()]
    first = (d.groupby(["condition", "seed", "strain"], sort=False)["fold"].transform("min"))
    return d[d["fold"] == first]


def one(group, rng_seed, cap):
    """Returns (n_correct_of_5, patient_call, patient_truth, n_used, unresolved) for one patient."""
    rng = np.random.default_rng(rng_seed)
    pred = group["pred"].to_numpy()
    truth = group["y"].to_numpy()
    order = rng.permutation(len(pred))
    five = pred[order[:BLOCK]]
    n_ok5 = int((five == truth[0]).sum())
    n, dec, un = 0, None, True
    while n < len(order):
        n = min(n + BLOCK, len(order))
        vals, cnt = np.unique(pred[order[:n]], return_counts=True)
        if cnt.max() >= 3:
            dec, un = vals[cnt.argmax()], False
            break
        if n >= cap:
            dec = vals[cnt.argmax()]
            break
    if dec is None:
        vals, cnt = np.unique(pred[order], return_counts=True)
        dec = vals[cnt.argmax()]
    return n_ok5, dec, truth[0], n, un


def table(pl, cap):
    import zlib
    rows = []
    for (cond, seed), g in pl.groupby(["condition", "seed"], sort=True):
        for strain, gg in g.groupby("strain", sort=True):
            rs = 7000 + zlib.crc32(f"{seed}|{strain}".encode()) % 1000000
            ok5, call, truth, used, un = one(gg, rs, cap)
            rows.append((cond, seed, strain, ok5, call, truth, used, un))
    return pd.DataFrame(rows, columns=["condition", "seed", "strain", "n_ok_of_5", "call", "y", "n_used", "unresolved"])


def boot(t, a, b, n=2000, seed=0):
    g = np.random.default_rng(seed)
    seeds = sorted(t.loc[t.condition == a, "seed"].unique())
    A = {s: t[(t.condition == a) & (t.seed == s)].sort_values("strain") for s in seeds}
    B = {s: t[(t.condition == b) & (t.seed == s)].sort_values("strain") for s in seeds}
    for s in seeds:
        assert list(A[s].strain) == list(B[s].strain), "A and B decide on different patients"
    out = {}
    for name, fn in [("patient_level", lambda d, i: float((d.call.values[i] == d.y.values[i]).mean())),
                     ("single_cell", lambda d, i: float(d.n_ok_of_5.values[i].sum() / (len(i) * BLOCK)))]:
        idx = lambda d: np.arange(len(d))
        point = float(np.mean([fn(A[s], idx(A[s])) - fn(B[s], idx(B[s])) for s in seeds]))
        bs = []
        for k in range(n):
            s = seeds[k % len(seeds)]
            m = len(A[s])
            i = g.integers(0, m, m)
            bs.append(fn(A[s], i) - fn(B[s], i))
        out[name] = [point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def arm_ci(t, cond, n=2000, seed=1):
    """Interval for one arm on its own, for the plan's Reversed test against chance."""
    g = np.random.default_rng(seed)
    seeds = sorted(t.loc[t.condition == cond, "seed"].unique())
    D = {s: t[(t.condition == cond) & (t.seed == s)] for s in seeds}
    out = {}
    for name, fn in [("patient_level", lambda d, i: float((d.call.values[i] == d.y.values[i]).mean())),
                     ("single_cell", lambda d, i: float(d.n_ok_of_5.values[i].sum() / (len(i) * BLOCK)))]:
        point = float(np.mean([fn(D[s], np.arange(len(D[s]))) for s in seeds]))
        bs = []
        for k in range(n):
            s = seeds[k % len(seeds)]
            m = len(D[s])
            bs.append(fn(D[s], g.integers(0, m, m)))
        out[name] = [point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def main():
    meta = pd.read_csv(PROC / "meta.tsv", sep="\t")
    strain = meta["Strain"].to_numpy()
    d = pd.read_csv(ROOT / "results/predictions/N0124.tsv.gz", sep="\t",
                    usecols=["index", "condition", "seed", "fold", "y", "pred"])
    pl = pools(d, strain)
    assert pl.groupby(["condition", "seed"])["strain"].nunique().eq(N_PATIENTS).all()

    res = {"definition": "Supplementary Note 1: 94 patients, 5 predictions each"}
    for cap, tag in [(15, "cap15"), (50, "cap50")]:
        t = table(pl, cap)
        t.to_csv(ROOT / "results/predictions" / f"N0124_paper_metric_{tag}.tsv.gz", sep="\t", index=False)
        per = {}
        for c in sorted(t.condition.unique()):
            dd = t[t.condition == c]
            per[c] = {
                "single_cell_accuracy_94x5": float(dd.n_ok_of_5.sum() / (len(dd) * BLOCK)),
                "patient_level_accuracy": float((dd.call == dd.y).mean()),
                "mean_spectra_used": float(dd.n_used.mean()),
                "frac_needing_more_than_5": float((dd.n_used > BLOCK).mean()),
                "frac_unresolved_at_cap": float(dd.unresolved.mean()),
                "n_decisions": int(len(dd)),
            }
        res[tag] = {
            "per_condition": per,
            "A_vs_B": boot(t, "A", "B"),
            "C_scale_vs_B": boot(t, "C_scale", "B"),
            "C_pca_vs_B": boot(t, "C_pca", "B"),
            "arm_A": arm_ci(t, "A"),
            "arm_B": arm_ci(t, "B"),
        }
    # chance levels for the plan's Reversed test (plan section 9)
    by_strain = meta.drop_duplicates("Strain")["Species"]
    res["chance"] = {
        "majority_class_patient_level": float(by_strain.value_counts(normalize=True).max()),
        "majority_class_single_cell": float(meta["Species"].value_counts(normalize=True).max()),
        "uniform_7_class": 1 / 7,
        "note": "94 isolates, largest species 14 of 94; 115,129 spectra, largest species 17,110",
    }
    (Path(__file__).parent / "paper_metric.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
