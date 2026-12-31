"""N0280 — per-condition bootstrap intervals against chance, for the plan's section 9 Reversed test.

run.py's intervals are *paired* A-minus-B differences, which is not what the Reversed test needs. That test
asks whether A's 95 per cent lower bound is above the chance level while B's interval contains it, so each
condition needs an interval of its own. Chance for a time-dependent AUC and for the C-index is 0.5.

Reads results/predictions/N0280.tsv.gz, so it does not refit anything.

    cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0280/chance.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import evaluate_surv  # noqa: E402
from rba4.metrics import ROOT  # noqa: E402

N_DRAWS = 2000
METRICS = ("auc_1y", "auc_3y", "cindex")

# The section 9 Reversed test is decided by whether A's lower bound clears chance while B's contains it, and
# on this study B's one-year lower bound sits less than a point above 0.5.  At 2000 draws the Monte-Carlo
# error on a 2.5th percentile is itself of that order, so these two arms are drawn far harder: a verdict must
# not turn on how many bootstrap samples happened to be taken.  Nothing else about the estimate changes.
PRECISE = ("A", "B")
N_DRAWS_PRECISE = 20000


def _arrays(h, seeds):
    """Per-seed (y, score) arrays, built once: the draw loop must not re-filter the frame every iteration."""
    out = []
    for s in seeds:
        k = h[h.seed == s].sort_values("index")
        yy = np.c_[[float(v.split("|")[0]) for v in k.y.astype(str)],
                   [float(v.split("|")[1]) for v in k.y.astype(str)]]
        out.append((yy, k.score.to_numpy(float)))
    return out


def main():
    d = pd.read_csv(ROOT / "results/predictions/N0280.tsv.gz", sep="\t")
    y_all = np.load("/data/rba4/processed/N0280/y.npy")
    out = {"n_draws": N_DRAWS, "n_draws_precise": N_DRAWS_PRECISE, "precise": list(PRECISE),
           "chance_level": 0.5,
           "note": "each condition on its own, sample-level draws per repetition, pooled over seeds. The "
                   "draws for each condition and metric come from their own seeded generator, so a value "
                   "does not depend on how many other conditions were scored before it."}
    for cond, h in d.groupby("condition"):
        res = {}
        seeds = sorted(h.seed.unique())
        arr = _arrays(h, seeds)
        n_draws = N_DRAWS_PRECISE if cond in PRECISE else N_DRAWS
        for metric in METRICS:
            only = "cindex" if metric == "cindex" else None
            # a stable digest, not hash(): Python salts string hashing per process
            g = np.random.default_rng(int(hashlib.sha1(f"{cond}|{metric}".encode()).hexdigest()[:8], 16))
            pts = [evaluate_surv(yy, sc, y_train=y_all, only=only)[metric] for yy, sc in arr]
            bs = []
            for t in range(n_draws):
                yy, sc = arr[t % len(arr)]
                i = g.integers(0, len(sc), len(sc))
                try:
                    v = evaluate_surv(yy[i], sc[i], y_train=y_all, only=only)[metric]
                except (ValueError, ZeroDivisionError):
                    continue
                if np.isfinite(v):
                    bs.append(v)
            res[metric] = [round(float(np.mean(pts)), 4),
                           round(float(np.nanpercentile(bs, 2.5)), 4),
                           round(float(np.nanpercentile(bs, 97.5)), 4)]
        res["n_draws"] = n_draws
        out[cond] = res
        print(cond, res, flush=True)
    p = Path(__file__).resolve().parent / "chance.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
