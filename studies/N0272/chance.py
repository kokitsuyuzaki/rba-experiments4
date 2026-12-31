"""Per-condition confidence intervals against chance, for the plan's section 9 Reversed test.

Section 9 asks, for a predictability claim, whether A's 95% lower bound is above chance while B's
interval contains chance.  run.py reports paired A-minus-B intervals, which answer a different
question, so this script bootstraps each condition on its own from the 51-sample validation
predictions run.py already wrote.  Chance is 0.5 for balanced accuracy and the majority-class rate,
213 of 255, for accuracy.

    PYTHONPATH=scripts python studies/N0272/chance.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = "N0272"
CONDS = ["A_pub", "B_pub", "A", "B", "C_qnorm", "C_sdfilter", "K_qnorm", "K_sdfilter", "D"]
NBOOT = 2000


def intervals(t, cond, metric):
    """Sample-level bootstrap within each repetition, pooled over repetitions."""
    g = np.random.default_rng(0)
    d = t[t.condition == cond]
    vals = []
    for _, ds in d.groupby("seed"):
        y, p = ds.y.to_numpy(), ds.pred.to_numpy()
        m = len(y)
        for _ in range(NBOOT // d.seed.nunique()):
            i = g.integers(0, m, m)
            if metric == "accuracy":
                vals.append(float((y[i] == p[i]).mean()))
            else:
                vals.append(float(np.nanmean([(p[i][y[i] == k] == k).mean() if (y[i] == k).any() else np.nan
                                              for k in np.unique(y)])))
    v = np.array(vals)
    return [float(np.nanmean(v)), *map(float, np.nanpercentile(v, [2.5, 97.5]))]


def main():
    t = pd.read_csv(ROOT / "results/predictions" / f"{STUDY}.tsv.gz", sep="\t")
    y = t[(t.condition == "A_pub") & (t.seed == t.seed.min())].y.to_numpy()
    n = pd.Series(y).value_counts()
    out = dict(
        n_boot=NBOOT,
        chance=dict(majority_class_accuracy=float(n.max() / len(y)),
                    stratified_random_accuracy=float(((n / len(y)) ** 2).sum()),
                    balanced_accuracy=0.5,
                    class_counts={str(k): int(v) for k, v in n.items()}),
        accuracy={c: intervals(t, c, "accuracy") for c in CONDS},
        balanced_accuracy={c: intervals(t, c, "balanced_accuracy") for c in CONDS},
        note="point estimate then the 2.5th and 97.5th percentiles",
    )
    (Path(__file__).parent / "chance.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
