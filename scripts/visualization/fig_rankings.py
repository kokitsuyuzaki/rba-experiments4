"""Figure 5: whether the comparison between methods survives the correction."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from scipy import stats
from style import setup, save, PALETTE
from common import performance, studies, FIG, annotate_n

VERDICT_ORDER = ["maintained", "attenuated", "reversed", "inconclusive", "not assessable"]
VERDICT_COLOUR = {"maintained": PALETTE["gain"], "attenuated": "#fdae61", "reversed": PALETTE["drop"],
                  "inconclusive": PALETTE["hold"], "not assessable": "#cccccc"}


def comparable(perf: pd.DataFrame) -> pd.DataFrame:
    """Papers that put several methods on one dataset and metric: only there can a ranking move."""
    key = ["study_id", "dataset", "metric"]
    counts = perf.groupby(key).model.nunique()
    keep = counts[counts >= 2].index
    return perf.set_index(key).loc[keep].reset_index() if len(keep) else perf.iloc[0:0]


def main():
    setup()
    perf = performance()
    if perf.empty:
        print("no comparisons yet"); return
    c = comparable(perf)
    fig, ax = plt.subplot_mosaic([["rank", "margin"], ["reversal", "verdict"]], figsize=(7.2, 6.0))

    # (a) rank under the leaky order against rank under the corrected one
    if len(c):
        c = c.assign(rank_A=c.groupby(["study_id", "dataset", "metric"]).A.rank(ascending=False),
                     rank_B=c.groupby(["study_id", "dataset", "metric"]).B.rank(ascending=False))
        jitter = np.random.default_rng(3).normal(0, 0.06, len(c))
        ax["rank"].scatter(c.rank_A + jitter, c.rank_B + jitter, s=16, alpha=0.8, color=PALETTE["corrected"])
        m = float(max(c.rank_A.max(), c.rank_B.max()))
        ax["rank"].plot([1, m], [1, m], ls="--", lw=0.8, color="#444444")
        ax["rank"].set(xlabel="rank with the leaky order", ylabel="rank when corrected",
                       title="a  Where each method lands")
        annotate_n(ax["rank"], c.study_id.nunique())

        # (b) the winner's margin over the runner-up, before and after
        rows = []
        for (sid, ds, metric), g in c.groupby(["study_id", "dataset", "metric"]):
            a = g.sort_values("A", ascending=False)
            b = g.sort_values("B", ascending=False)
            rows.append(dict(study_id=sid, metric=metric,
                             margin_A=float(a.A.iloc[0] - a.A.iloc[1]),
                             margin_B=float(b.B.iloc[0] - b.B.iloc[1]),
                             winner_changes=a.model.iloc[0] != b.model.iloc[0]))
        M = pd.DataFrame(rows)
        for _, r in M.iterrows():
            ax["margin"].plot([0, 1], [r.margin_A, r.margin_B],
                              color=PALETTE["drop"] if r.winner_changes else PALETTE["hold"], lw=1.0,
                              marker="o", ms=3)
        ax["margin"].set(xticks=[0, 1], xticklabels=["leaky", "corrected"],
                         ylabel="best minus second best", title="b  Margin at the top")
        annotate_n(ax["margin"], len(M), where=(0.98, 0.93))

        # (c) how often the ordering of a pair of methods swaps
        pairs = reversed_pairs = 0
        for _, g in c.groupby(["study_id", "dataset", "metric"]):
            v = g[["A", "B"]].to_numpy()
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    pairs += 1
                    if np.sign(v[i, 0] - v[j, 0]) != np.sign(v[i, 1] - v[j, 1]):
                        reversed_pairs += 1
        share = reversed_pairs / pairs if pairs else 0.0
        ax["reversal"].bar(["pairs of methods"], [share], color=PALETTE["drop"], width=0.45)
        ax["reversal"].bar(["papers whose\nwinner changes"], [M.winner_changes.mean() if len(M) else 0],
                           color=PALETTE["published"], width=0.45)
        ax["reversal"].set(ylim=(0, 1), ylabel="share", title="c  How often the order moves")
        ax["reversal"].text(0, share + 0.02, f"{reversed_pairs}/{pairs}", ha="center", fontsize=7)
    else:
        for k in ("rank", "margin", "reversal"):
            ax[k].set_title("no paper compares two methods yet")

    # (d) the verdict on each paper's own conclusion, by the criteria fixed before the results
    meta = studies()
    # the same papers the text counts: those whose two arms are scored on the same samples and are therefore
    # in the pooled summary. A paper held out of the summary has a verdict but no place in this denominator.
    if "in_summary" in meta:
        meta = meta[meta.in_summary.astype(str).str.lower() != "false"]
    if "has_results" in meta:      # a verdict recorded before the runs finish is not yet a counted paper
        meta = meta[meta.has_results.astype(str).str.lower() == "true"]
    col = "conclusion_verdict"
    if col in meta and meta[col].notna().any():
        counts = meta[col].str.lower().value_counts()
        order = [v for v in VERDICT_ORDER if v in counts.index]
        ax["verdict"].bar(order, [counts[v] for v in order], color=[VERDICT_COLOUR[v] for v in order], width=0.6)
        ax["verdict"].set(ylabel="papers", title="d  The original conclusion")
        ax["verdict"].tick_params(axis="x", rotation=30)
    else:
        ax["verdict"].set_title("d  The original conclusion (not yet adjudicated)")

    print(save(fig, FIG / "fig5"))


main()
