"""N0063: bootstrap intervals for A and B against the chance level, for the plan's Reversed clause.

The paper's claim is a discrimination claim -- "an area under the receiver operating characteristic curve of
0.69, indicating moderate diagnostic discrimination" -- so the clause that has to be checked is whether A's
95 % lower bound clears chance while B's interval reaches down to it. The interval is taken over samples, the
unit the claim is about: the 283 children are resampled with replacement, the pooled out-of-fold AUROC is
recomputed for each of the twenty seeds and averaged, and the 2.5th and 97.5th percentiles of 2,000 such
resamples are reported. Chance for a two-class AUROC is 0.5.

Run with
  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
  /data/conda/envs/rba4-py/bin/python studies/N0063/chance.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
N_BOOT = 2000
CHANCE = 0.5


def main():
    d = pd.read_csv(ROOT / "results/predictions/N0063.tsv.gz", sep="\t")
    out = {"chance_level": CHANCE, "n_boot": N_BOOT, "unit": "sample"}
    rng = np.random.default_rng(0)
    for cond in ("A", "B"):
        g = d[d.condition == cond]
        piv = g.pivot_table(index="sample", columns="seed", values="score", aggfunc="first")
        y = g.groupby("sample").y.first().reindex(piv.index).to_numpy()
        S = piv.to_numpy()
        point = float(np.mean([roc_auc_score(y, S[:, j]) for j in range(S.shape[1])]))
        bs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) < 2:
                continue
            bs.append(np.mean([roc_auc_score(y[i], S[i, j]) for j in range(S.shape[1])]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[cond] = {"auroc": point, "ci": [float(lo), float(hi)],
                     "lower_bound_above_chance": bool(lo > CHANCE)}
    out["reversed_clause_fires"] = bool(out["A"]["lower_bound_above_chance"]
                                       and not out["B"]["lower_bound_above_chance"])
    (Path(__file__).resolve().parent / "chance.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
