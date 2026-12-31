"""N0123 - per-condition bootstrap intervals against the chance level.

docs/analysis_plan.md section 9's "Reversed" test asks whether A's 95% lower bound is above chance while B's
interval contains chance.  That needs an interval for each condition ON ITS OWN, which is not what run.py's
paired A-minus-B intervals measure, so it is computed here from the saved out-of-fold predictions.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0123/chance.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from rba4.metrics import ROOT, evaluate  # noqa: E402

N_BOOT = 2000
OUT = Path(__file__).resolve().parent / "chance.json"


def interval(d: pd.DataFrame, metric: str, n_boot: int = N_BOOT, seed: int = 0):
    """Sample-level bootstrap of one condition, averaged over the repetitions."""
    g = np.random.default_rng(seed)
    seeds = sorted(d.seed.unique())
    per = []
    point = []
    for s in seeds:
        h = d[d.seed == s].sort_values("index")
        y, sc, pr = h.y.to_numpy(), h.score.to_numpy(), h.pred.to_numpy()
        point.append(evaluate(y, sc, pr)[metric])
        for _ in range(n_boot // len(seeds)):
            i = g.integers(0, len(y), len(y))
            try:
                per.append(evaluate(y[i], sc[i], pr[i])[metric])
            except (ValueError, IndexError):
                # a resample of 65 rows from a 13/52 split can contain no minority sample at all, and the
                # threshold metrics are then undefined; such a draw is dropped rather than scored as zero
                continue
    return [float(np.mean(point)), *[float(x) for x in np.nanpercentile(per, [2.5, 97.5])]]


def main() -> None:
    frames = []
    for suffix in ("", "_irecist"):
        f = ROOT / "results/predictions" / f"N0123{suffix}.tsv.gz"
        if f.exists():
            t = pd.read_csv(f, sep="\t")
            t["arm"] = "ICI_iRECIST_DCvsPD" if suffix else "ICI_LMC_cluster"
            frames.append(t)
    d = pd.concat(frames)

    out: dict = {"n_boot": N_BOOT, "note": OUT.name + " is written by studies/N0123/chance.py"}
    for arm, da in d.groupby("arm"):
        y0 = da[da.condition == "A"].drop_duplicates("sample").y.to_numpy()
        maj = float(max(np.mean(y0 == 0), np.mean(y0 == 1)))
        block: dict = {
            "majority_class_accuracy": maj,
            "balanced_accuracy_chance": 0.5,
            "n_samples": int(len(y0)),
        }
        for cond, dc in da.groupby("condition"):
            block[cond] = {
                m: interval(dc, m) for m in ("accuracy", "balanced_accuracy", "auroc")
            }
        out[arm] = block

    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    main()
