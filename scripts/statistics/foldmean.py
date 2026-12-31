"""Add each paper's own fold-averaged metric where that, not the pooled value, is what it reported.

Pooling the held-out predictions of every fold before computing a metric is the default here, because it uses
each sample once and gives a sample-level interval. Some papers instead report the mean of the per-fold
values, and for a small fold that is a different quantity: the mean of per-fold areas under the ROC curve can
sit well above the pooled area, and a step that buys a within-fold advantage shows up in one and not the
other. Where a paper reports the fold mean, the comparison has to be made on the fold mean, or the table and
the paper are measuring different things.

This reads the saved per-sample predictions, recomputes the metric fold by fold, and appends the fold-averaged
rows to that study's metrics file under a '<metric>_foldmean' name. It changes no existing row.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts"))
from rba4.metrics import evaluate                                            # noqa: E402

#: study -> the metrics whose fold mean that paper reports
FOLD_MEAN = {"N0089": ("auroc",)}


def main() -> None:
    for sid, metrics in FOLD_MEAN.items():
        pred = R / f"results/predictions/{sid}.tsv.gz"
        mfile = R / f"results/reproduction/{sid}_metrics.tsv"
        if not pred.exists() or not mfile.exists():
            print(f"{sid}: nothing to do"); continue
        d = pd.read_csv(pred, sep="\t")
        tab = pd.read_csv(mfile, sep="\t")
        tab = tab[~tab.metric.astype(str).str.endswith("_foldmean")]
        rows = []
        for (cond, seed), g in d.groupby(["condition", "seed"]):
            per = {m: [] for m in metrics}
            for _, f in g.groupby("fold"):
                if f.y.nunique() < 2:
                    continue
                got = evaluate(f.y.values, f.score.values, f.pred.values, "binary")
                for m in metrics:
                    if m in got and np.isfinite(got[m]):
                        per[m].append(got[m])
            for m in metrics:
                if per[m]:
                    rows.append(dict(condition=cond, seed=seed, metric=f"{m}_foldmean",
                                     value=float(np.mean(per[m]))))
        if not rows:
            print(f"{sid}: no folds to average"); continue
        add = pd.DataFrame(rows)
        for col in ("study_id", "dataset", "model", "task"):
            add[col] = tab[col].iloc[0]
        out = pd.concat([tab, add[tab.columns]], ignore_index=True)
        out.to_csv(mfile, sep="\t", index=False, float_format="%.6g")
        shown = add.groupby(["condition", "metric"]).value.mean().round(4)
        print(f"{sid}: +{len(add)} rows\n{shown.to_string()}")


main()
