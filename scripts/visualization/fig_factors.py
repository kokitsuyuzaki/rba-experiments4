"""Figure 4: what the size of the inflation travels with."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from scipy import stats
from style import setup, save, PALETTE
from common import primary, FIG, annotate_n

MIN_PAPERS = 10  # below this the plan suppresses the correlation, and the panel says so


def panel(ax, x, y, xlabel, title, log=True):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[ok], np.asarray(y)[ok]
    if not len(x):
        ax.set_title(title + "  (no data)"); return
    ax.scatter(x, y, s=18, color=PALETTE["drop"], alpha=0.85)
    ax.axhline(0, color="#444444", lw=0.8)
    if log:
        ax.set_xscale("log")
    if len(x) >= MIN_PAPERS:
        r, p = stats.spearmanr(x, y)
        ax.text(0.03, 0.95, f"Spearman {r:.2f}, p = {p:.3g}", transform=ax.transAxes, va="top", fontsize=7)
    else:
        ax.text(0.03, 0.95, f"{len(x)} papers: too few to correlate", transform=ax.transAxes, va="top",
                fontsize=7, color="#777777")
    ax.set(xlabel=xlabel, ylabel="A − B", title=title)
    annotate_n(ax, len(x))


def main():
    setup()
    d = primary()
    if d.empty:
        print("no primary comparisons yet"); return
    d = d.copy()
    for col in ("n_samples", "n_features", "n_selected", "leak_count"):
        d[col] = pd.to_numeric(d.get(col), errors="coerce")
    d["p_over_n"] = d.n_features / d.n_samples
    d["selected_fraction"] = d.n_selected / d.n_features

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    panel(axs[0, 0], d.n_samples, d.delta, "samples (n)", "a  Sample size")
    panel(axs[0, 1], d.p_over_n, d.delta, "features per sample (p/n)", "b  Dimensionality")
    panel(axs[1, 0], d.selected_fraction, d.delta, "fraction of features kept", "c  Severity of the selection")
    # the number of leakage paths is a small count, so it is drawn as a count, not on a log axis
    panel(axs[1, 1], d.leak_count, d.delta, "leakage paths in the paper", "d  Coexisting paths", log=False)
    if d.leak_count.notna().any():
        axs[1, 1].set_xticks(sorted(int(v) for v in d.leak_count.dropna().unique()))

    print(save(fig, FIG / "fig4_factors"))


main()
