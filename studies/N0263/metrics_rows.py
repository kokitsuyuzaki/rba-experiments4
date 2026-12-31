"""N0263 - per-cohort and fold-mean rows for results/reproduction/N0263_metrics.tsv.

record() writes one pooled C-index per condition and seed over all 311 external samples.  The paper
does not report a pooled figure: it reports the C-index *in each cohort*, and its selection claim is
about that per-cohort value, so the per-cohort rows are what the claim is actually read against.
Plan section 6 also asks for the fold mean alongside the pooled value wherever the paper reports one;
here the outer split is the paper's own (fit on TCGA, report on the external cohorts) so there is a
single outer fold, and the mean *over cohorts* is the statistic the authors average, which is what
this records as `cindex_cohort_mean`.

Everything is recomputed from results/predictions/N0263.tsv.gz, so this is cheap and idempotent: it
drops any rows it previously wrote before appending, and can be rerun without redoing the grid.

Run: PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0263/metrics_rows.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from coxfast import cindex                      # noqa: E402
from rba4.metrics import ROOT                   # noqa: E402

PROC = Path("/data/rba4/processed/N0263")
TSV = ROOT / "results/reproduction/N0263_metrics.tsv"
POOLED = "TCGA_train_external_test"


def append_rows():
    pred = pd.read_csv(ROOT / "results/predictions/N0263.tsv.gz", sep="\t")
    s = pd.read_csv(PROC / "samples.tsv", sep="\t")
    cohort = dict(zip(s["sample"], s.cohort))
    pred["cohort"] = pred["sample"].map(cohort)
    assert pred.cohort.notna().all(), "a predicted sample is not in samples.tsv"

    t = pred.y.str.split("|", expand=True)
    pred["time"] = t[0].astype(float)
    pred["event"] = t[1].astype(int)

    tab = pd.read_csv(TSV, sep="\t")
    keep = tab[(tab.dataset == POOLED) & (tab.metric == "cindex")].copy()
    # record() appends, and this study's grid was run twice (the second time to repair an inverted
    # survival-SVM risk), so the file can hold two pooled rows per condition and seed.  The later row
    # is the live one; keeping the last is what makes this safe to rerun.
    keep = keep.drop_duplicates(subset=["condition", "seed", "dataset", "metric"], keep="last")

    rows = []
    for (cond, seed), g in pred.groupby(["condition", "seed"], sort=True):
        per = {}
        for coh, gg in g.groupby("cohort"):
            if gg.event.sum() < 2:
                continue
            v = float(cindex(gg.time.values, gg.event.values, gg.score.values))
            per[coh] = v
            rows.append({"study_id": "N0263", "dataset": coh,
                         "model": "IRS combination framework", "condition": cond,
                         "seed": int(seed), "metric": "cindex", "value": round(v, 6),
                         "task": "survival"})
        if per:
            rows.append({"study_id": "N0263", "dataset": "cohort_mean",
                         "model": "IRS combination framework", "condition": cond,
                         "seed": int(seed), "metric": "cindex_cohort_mean",
                         "value": round(float(np.mean(list(per.values()))), 6),
                         "task": "survival"})

    out = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True)
    out = out.sort_values(["condition", "dataset", "seed", "metric"]).reset_index(drop=True)
    out.to_csv(TSV, sep="\t", index=False)
    return out


def main():
    out = append_rows()
    print(out.groupby(["dataset", "metric", "condition"]).value.mean().round(4).to_string())
    print(f"\n{len(out)} rows -> {TSV}")


if __name__ == "__main__":
    main()
