"""Figure 1: how the papers were found, what the two pipelines are, and what the audited set contains."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyBboxPatch
from style import setup, save, PALETTE
from common import studies, FIG, ROOT

LIT = ROOT / "literature"


def flow(ax):
    """The selection cascade, with the count that survives each stage."""
    nums = json.loads((ROOT / "manuscript/numbers_all.json").read_text())
    stages = [("hits reported by the searches", nums["n_hits"]), ("unique, after type filter", nums["n_search"]),
              ("full text obtained", nums["n_fulltext"]), ("flagged by the screen", nums["n_screened_flagged"]),
              ("read in full", nums["n_triaged"]), ("eligible", nums["n_eligible"]),
              ("rebuilt and evaluated", nums["n_reanalysed"])]
    y = np.arange(len(stages))[::-1]
    width = [float(str(v).replace(",", "")) for _, v in stages]
    ax.barh(y, np.log10(width), color=PALETTE["corrected"], height=0.62)
    for yi, (label, v) in zip(y, stages):
        ax.text(np.log10(float(str(v).replace(",", ""))) + 0.12, yi, f"{label}: {v}",
                va="center", fontsize=6.5, color="#222222")
    ax.set(yticks=[], xlabel="papers (log scale)", title="b  From the search to the audit",
           xlim=(0, 8.2))
    ax.set_xticks([0, 2, 4]); ax.set_xticklabels(["1", "100", "10,000"])


def pipelines(ax):
    """The two orders of operations the audit compares."""
    ax.set_axis_off(); ax.set(xlim=(0, 10.4), ylim=(0, 6))
    ax.set_title("a  The comparison", loc="left", fontsize=9)
    rows = [(3.6, "A  as published", PALETTE["published"],
             ["all samples", "fit preprocessing", "split into folds", "fit model", "score"]),
            (0.9, "B  leakage-free", PALETTE["corrected"],
             ["all samples", "split into folds", "fit preprocessing\non training rows", "fit model", "score"])]
    for y, label, colour, steps in rows:
        ax.text(0, y + 1.25, label, fontsize=7.5, color=colour, weight="bold")
        x = 0.0
        for i, s in enumerate(steps):
            w = 1.85
            ax.add_patch(FancyBboxPatch((x, y), w, 0.95, boxstyle="round,pad=0.04",
                                        facecolor="#f2f2f2" if i else "#ffffff", edgecolor=colour, lw=0.8))
            ax.text(x + w / 2, y + 0.48, s, ha="center", va="center", fontsize=6)
            if i < len(steps) - 1:
                ax.add_patch(FancyArrow(x + w + 0.02, y + 0.48, 0.14, 0, width=0.02,
                                        head_width=0.12, head_length=0.08, color="#666666"))
            x += w + 0.18
    ax.text(0, 5.35, "A and B share samples, folds, seeds, algorithm, grid, budget and metric.",
            fontsize=6.3, color="#555555")


def taxonomy(ax):
    st = studies()
    if "leak_classes" not in st or st.leak_classes.isna().all():
        ax.set_title("c  Leakage paths (none recorded)"); return
    counts = (st.leak_classes.fillna("").str.split("+").explode().str.strip())
    counts = counts[counts != ""].value_counts().sort_index()
    labels = {"L1": "L1 supervised selection", "L2": "L2 unsupervised preprocessing",
              "L3": "L3 representation learning", "L4": "L4 component choice",
              "L5": "L5 resampling", "L6": "L6 selection on the reported folds", "L7": "L7 other"}
    ax.barh([labels.get(k, k) for k in counts.index], counts.values,
            color=[PALETTE.get(k, "#888888") for k in counts.index], height=0.6)
    ax.set(xlabel="papers in the ledger", title="c  Paths recorded")
    ax.set_xticks(range(0, int(counts.max()) + 6, 10)); ax.set_xlim(0, counts.max() * 1.12)
    ax.tick_params(axis="y", labelsize=6.5)


def coverage(ax):
    st = studies()
    done = st[st.has_results] if "has_results" in st else st
    if done.empty or "field" not in done:
        ax.set_title("d  Fields rebuilt (none yet)"); return
    counts = done.field.fillna("unstated").value_counts()
    ax.barh(counts.index[::-1], counts.values[::-1], color=PALETTE["hold"], height=0.6)
    ax.set(xlabel="papers rebuilt", title="d  Fields covered so far")
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_xticks(range(0, int(counts.max()) + 1))


def main():
    setup()
    fig, axs = plt.subplot_mosaic([["pipe", "pipe"], ["flow", "tax"], ["cov", "cov"]],
                                  figsize=(7.2, 7.4), height_ratios=[0.75, 1, 0.9])
    flow(axs["flow"]); pipelines(axs["pipe"]); taxonomy(axs["tax"]); coverage(axs["cov"])
    print(save(fig, FIG / "fig1"))


main()
