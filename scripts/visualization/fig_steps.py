"""Figure 3: which preprocessing step the inflation comes from, and how it varies with the model."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from style import setup, save, PALETTE
from common import ablation, performance, primary, studies, FIG, MULTI, pp, annotate_n, sees_labels


def main():
    setup()
    a = ablation()
    if a.empty:
        print("no ablation rows yet"); return
    perf = performance(); meta = studies().set_index("study_id")
    a = a.merge(perf[["study_id", "dataset", "model", "metric", "family"]].rename(columns={"family": "metric_family"}),
                on=["study_id", "dataset", "model", "metric"], how="left")
    # each C_<stage> isolates one leaking step against an otherwise corrected pipeline
    # a K_<stage> condition leaves one step leaking against an otherwise corrected pipeline, so its distance
    # to B is that step's own contribution; conditions that move several steps are left out here
    c = a[(a.kind == "one step leaking") & (~a.family.isin(MULTI))].dropna(subset=["delta_to_B"])
    c = c[c.metric_family.isin(["accuracy", "auroc", "cindex", "correlation"])]   # bounded, higher is better
    # The same population the per-step numbers in the text are taken from: one comparison per paper, at the
    # paper's own primary metric, with the "other" family excluded. Plotting every metric instead would show a
    # much wider spread than the maxima the text quotes, and the panel would appear to refute its own section.
    c = c[c.family != "other"]
    prim = primary()[["study_id", "dataset", "metric"]].drop_duplicates()
    c = c.merge(prim, on=["study_id", "dataset", "metric"], how="inner")
    c = c.assign(points=c.delta_to_B * 100,
                 step=c.condition.str.replace("^K_", "", regex=True))
    fig, ax = plt.subplot_mosaic([["step", "sup"], ["heat", "count"]], figsize=(7.2, 6.4))

    # (a) the effect of each leaking step on its own
    fams = sorted(f for f in c.family.unique() if f != "other")
    mfams = sorted(c.metric_family.unique())
    colours = dict(zip(mfams, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    rng = np.random.default_rng(1)
    for i, fam in enumerate(fams):
        for mf in mfams:                       # medians are taken within a metric family, never across them
            v = c.loc[(c.family == fam) & (c.metric_family == mf), "points"].to_numpy()
            if not len(v):
                continue
            ax["step"].scatter(v, np.full(len(v), i) + rng.normal(0, 0.06, len(v)), s=14, alpha=0.8,
                               color=colours[mf], label=mf if i == 0 else None)
            ax["step"].plot([np.median(v)], [i], marker="|", ms=16, color=colours[mf])
    ax["step"].axvline(0, color="#444444", lw=0.8)
    ax["step"].set(yticks=range(len(fams)), yticklabels=fams,
                   xlabel="points of the metric attributable to the step", title="a  One leaking step at a time")
    handles = [plt.Line2D([], [], marker="o", ls="", color=colours[m], label=m) for m in mfams]
    ax["step"].legend(handles=handles, frameon=False, fontsize=6, loc="upper right",
                      title="metric family", title_fontsize=6)
    annotate_n(ax["step"], c.study_id.nunique(), where=(0.02, 0.02))

    # (b) steps that see the labels against steps that see only the inputs
    # The split is by whether the fitted step was allowed to see the OUTCOME of the samples it was fitted on,
    # which is not the same as its step family: a batch correction given the labels in its design matrix sees
    # them, and the two largest effects in this audit are of exactly that kind. sees_labels() carries the
    # evidence for each such pair, and this panel must use it or it contradicts the section it illustrates.
    c = c.assign(uses_labels=["uses the labels" if sees_labels(r.study_id, r.step, r.family) else "inputs only"
                              for r in c.itertuples()])
    for i, (lab, g) in enumerate(c.groupby("uses_labels")):
        v = list(g.points)
        ax["sup"].scatter(v, np.full(len(v), i) + np.random.default_rng(2).normal(0, 0.06, len(v)), s=14, alpha=0.8)
        if len(v):
            ax["sup"].plot([np.median(v)], [i], marker="|", ms=16, color="#111111")
    ax["sup"].axvline(0, color="#444444", lw=0.8)
    ax["sup"].margins(x=0.08)
    ax["sup"].set(yticks=range(c.uses_labels.nunique()), yticklabels=sorted(c.uses_labels.unique()),
                  xlabel="points of the metric attributable to the step",
                  title="b  What the step is allowed to see")

    # (c) step against downstream model: median inflation, blank where no paper exists
    c = c.assign(model_short=c.model.astype(str).str.slice(0, 18))
    piv = c.pivot_table(index="family", columns="model_short", values="points", aggfunc="median")
    if piv.size:
        m = ax["heat"].imshow(np.ma.masked_invalid(piv.values), cmap="RdBu_r",
                              vmin=-np.nanmax(np.abs(piv.values)), vmax=np.nanmax(np.abs(piv.values)))
        ax["heat"].set(xticks=range(piv.shape[1]), yticks=range(piv.shape[0]),
                       yticklabels=piv.index, title="c  Step by downstream model")
        ax["heat"].set_xticklabels(piv.columns, rotation=40, ha="right", fontsize=6)
        ax["heat"].grid(False)
        fig.colorbar(m, ax=ax["heat"], shrink=0.8, label="median inflation")

    # (d) how many papers each combination rests on, so a sparse cell is visible as sparse
    cnt = c.pivot_table(index="family", columns="model_short", values="study_id", aggfunc="nunique")
    if cnt.size:
        ax["count"].imshow(np.ma.masked_invalid(cnt.values.astype(float)), cmap="Greys")
        for i in range(cnt.shape[0]):
            for j in range(cnt.shape[1]):
                v = cnt.values[i, j]
                if not np.isnan(v):
                    ax["count"].text(j, i, int(v), ha="center", va="center", fontsize=6, color="#b30000")
        ax["count"].set(xticks=range(cnt.shape[1]), yticks=range(cnt.shape[0]), yticklabels=cnt.index,
                        title="d  Papers behind each combination")
        ax["count"].set_xticklabels(cnt.columns, rotation=40, ha="right", fontsize=6)
        ax["count"].grid(False)

    print(save(fig, FIG / "fig3"))


main()
