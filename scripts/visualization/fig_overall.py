"""Figure 2: what correcting the leakage does to the reported performance, paper by paper."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from style import setup, save, PALETTE
from common import primary, FIG, annotate_n

BAND = 0.02  # the plan's "practically unchanged" band, on the accuracy scale


def main():
    setup()
    d = primary()
    if d.empty:
        print("no primary comparisons yet"); return
    d = d.sort_values("delta")
    fig, ax = plt.subplot_mosaic([["scatter", "hist"], ["slope", "share"]], figsize=(7.2, 6.4))

    # (a) leaky against corrected, one point per paper, with the line of equality
    for fam, g in d.groupby("family"):
        ax["scatter"].scatter(g.A, g.B, s=18, label=fam, alpha=0.85)
    lo = float(min(d.A.min(), d.B.min())); hi = float(max(d.A.max(), d.B.max()))
    pad = 0.04 * (hi - lo or 1)
    ax["scatter"].plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#444444", lw=0.8, ls="--")
    ax["scatter"].set(xlabel="leaky order (A)", ylabel="leakage-free (B)", title="a  Paired performance")
    ax["scatter"].legend(frameon=False, loc="upper left")
    annotate_n(ax["scatter"], len(d))

    # (b) the distribution of the difference, in each metric family separately
    fams = list(d.family.unique())
    for i, fam in enumerate(fams):
        v = [100 * x for x in d.loc[d.family == fam, "delta"]]   # every family here is on a 0-1 scale
        ax["hist"].scatter(v, np.full(len(v), i) + np.random.default_rng(0).normal(0, 0.06, len(v)),
                           s=16, color=PALETTE["drop"], alpha=0.8)
        ax["hist"].plot([np.median(v)], [i], marker="|", ms=18, color="#111111")
    ax["hist"].axvline(0, color="#444444", lw=0.8)
    ax["hist"].set(yticks=range(len(fams)), yticklabels=fams, title="b  A − B by metric family",
                   xlabel="points of the metric (positive = correction lowers the estimate)")

    # (c) the same papers as paired segments, so the direction of each is visible
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows()):
        colour = PALETTE["drop"] if r.delta > BAND else PALETTE["gain"] if r.delta < -BAND else PALETTE["hold"]
        ax["slope"].plot([r.A, r.B], [yi, yi], color=colour, lw=1.1)
        ax["slope"].scatter([r.A], [yi], s=9, color=PALETTE["published"])
        ax["slope"].scatter([r.B], [yi], s=9, color=PALETTE["corrected"])
    ax["slope"].set(yticks=y, yticklabels=d.study_id, xlabel="value of the paper's own metric",
                    title="c  Each paper, leaky (purple) to corrected (blue)")
    ax["slope"].tick_params(axis="y", labelsize=6)

    # (d) how many papers fall, hold or rise, at the three bands of the sensitivity analysis
    bands = [0.01, 0.02, 0.05]
    bottom = np.zeros(len(bands))
    for label, key in (("dropped", "drop"), ("unchanged", "hold"), ("improved", "gain")):
        share = []
        for b in bands:
            if label == "dropped":
                share.append((d.delta > b).mean())
            elif label == "unchanged":
                share.append((d.delta.abs() <= b).mean())
            else:
                share.append((d.delta < -b).mean())
        ax["share"].bar([f"{b*100:.0f} pp" for b in bands], share, bottom=bottom,
                        color=PALETTE[key], label=label, width=0.6)
        bottom += np.array(share)
    ax["share"].set(ylabel="share of papers", xlabel="width of the unchanged band",
                    title="d  Direction of the change", ylim=(0, 1))
    ax["share"].legend(frameon=False, ncols=3, loc="upper center")
    annotate_n(ax["share"], len(d))

    print(save(fig, FIG / "fig2"))


main()
