"""Per-condition intervals and the chance level for N0070.

``run.py`` writes paired A-minus-other intervals, which are the right thing for the size of the change
but say nothing about whether either arm is above chance.  The plan's section 9 "Reversed" test needs
each arm's own interval against chance, so that is computed here: a sample-level bootstrap over the
out-of-fold predictions of one condition at a time, averaged over the 20 holdout repetitions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from rba4.metrics import evaluate                                    # noqa: E402

N_BOOT = 2000
MODEL_FILE = {"LASSO": "N0070.tsv.gz", "BLR": "N0070_BLR.tsv.gz",
              "SVM-RFE": "N0070_SVM-RFE.tsv.gz", "XGBoost": "N0070_XGBoost.tsv.gz"}


def boot(d, metric, rng):
    """point estimate and 2.5/97.5 percentiles, pooling draws across the repetitions."""
    vals, pts = [], []
    for seed, g in d.groupby("seed"):
        y = g.y.values; s = g.score.values; p = g.pred.values
        pts.append(evaluate(y, s, p)[metric])
        for _ in range(N_BOOT // d.seed.nunique()):
            i = rng.integers(0, len(y), len(y))
            try:
                vals.append(evaluate(y[i], s[i], p[i])[metric])
            except (ValueError, KeyError, IndexError):
                # a 25-sample resample can come out single-class; that draw simply carries no AUROC
                continue
    return float(np.mean(pts)), *(float(x) for x in np.nanpercentile(vals, [2.5, 97.5]))


def main():
    out = {}
    for model, fn in MODEL_FILE.items():
        f = ROOT / "results/predictions" / fn
        if not f.exists():
            continue
        d = pd.read_csv(f, sep="\t")
        rng = np.random.default_rng(0)
        out[model] = {}
        for cond, g in d.groupby("condition"):
            out[model][cond] = {m: boot(g, m, rng) for m in ("auroc", "accuracy")}
        # chance: the majority class rate and a stratified random classifier, on the same test sets
        maj, strat = [], []
        g0 = d[d.condition == "A"]
        for seed, g in g0.groupby("seed"):
            y = g.y.values
            maj.append(max((y == 0).mean(), (y == 1).mean()))
            pr = y.mean()
            strat.append(pr ** 2 + (1 - pr) ** 2)
        out[model]["_chance"] = {"majority_class_accuracy": float(np.mean(maj)),
                                 "stratified_random_accuracy": float(np.mean(strat)),
                                 "auroc_chance": 0.5}
        # how far a single 80/20 draw of this cohort can land from the next one: the paper reports one
        t = pd.read_csv(ROOT / "results/reproduction/N0070_metrics.tsv", sep="\t")
        t = t[(t.model == model) & (t.metric == "auroc")]
        out[model]["_across_seed_spread_auroc"] = {
            c: {"mean": float(g.value.mean()), "sd": float(g.value.std(ddof=1)),
                "min": float(g.value.min()), "max": float(g.value.max()),
                "pct2.5": float(np.percentile(g.value, 2.5)),
                "pct97.5": float(np.percentile(g.value, 97.5))}
            for c, g in t.groupby("condition")}
    (Path(__file__).resolve().parent / "chance.json").write_text(json.dumps(out, indent=1))
    for m, v in out.items():
        print(m, {c: [round(x, 4) for x in r["auroc"]] for c, r in v.items() if not c.startswith("_")})
        print("   chance", v["_chance"])


if __name__ == "__main__":
    main()
