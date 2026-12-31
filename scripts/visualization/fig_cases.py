"""Figure 6: six papers in detail, one per kind of leaking step, plus the two ends of the range.

The first four panels are chosen by the leaking step, not by how much the number moved; the last two
are the largest and the smallest change, which is what those panels are for. Every panel shows the
whole ladder of conditions, so a reader can see which step carried the difference.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from style import setup, save, PALETTE
from common import performance, ablation, studies, FIG, step_family, MULTI

ORDER = ["A", "C_", "K_", "B"]
WANT = ["supervised selection", "decomposition", "resampling", "batch correction"]


def ladder(sid: str, perf: pd.DataFrame, abl: pd.DataFrame) -> pd.DataFrame:
    """Every condition of one paper's primary comparison, in a fixed order."""
    row = perf[(perf.study_id == sid) & (perf.is_primary == 1)]
    if row.empty:
        row = perf[perf.study_id == sid].head(1)
    if row.empty:
        return pd.DataFrame()
    r = row.iloc[0]
    sel = abl[(abl.study_id == sid) & (abl.dataset == r.dataset) & (abl.model == r.model) & (abl.metric == r.metric)]
    rows = [dict(condition="A  leaky order", value=r.A, kind="A")]
    for _, s in sel.sort_values("condition").iterrows():
        kind = "C" if s.condition.startswith("C_") else "K"
        rows.append(dict(condition=s.condition, value=s.value, kind=kind))
    rows.append(dict(condition="B  leakage-free", value=r.B, kind="B"))
    out = pd.DataFrame(rows)
    out.attrs["metric"] = r.metric
    out.attrs["model"] = r.model
    return out


def pick(perf, abl, meta):
    """Which paper illustrates which step, decided from the data rather than by hand."""
    chosen, used = {}, set()
    fams = abl.assign(fam=abl.condition.map(step_family))
    for want in WANT:
        cand = fams[(fams.fam == want) & (~fams.study_id.isin(used))]
        if cand.empty:
            continue
        # the paper with the most conditions recorded for that step, so the panel is as complete as possible
        sid = cand.groupby("study_id").size().sort_values(ascending=False).index[0]
        chosen[want] = sid; used.add(sid)
    prim = perf[perf.is_primary == 1]
    if len(prim):
        rest = prim[~prim.study_id.isin(used)]
        if len(rest):
            chosen["largest change"] = rest.loc[rest.delta.abs().idxmax(), "study_id"]
            used.add(chosen["largest change"])
        rest = prim[~prim.study_id.isin(used)]
        if len(rest):
            chosen["smallest change"] = rest.loc[rest.delta.abs().idxmin(), "study_id"]
    return chosen


def main():
    setup()
    perf, abl, meta = performance(), ablation(), studies().set_index("study_id")
    if perf.empty or abl.empty:
        print("not enough conditions yet"); return
    abl = abl[~abl.family.isin(MULTI)]
    chosen = pick(perf, abl, meta)
    if not chosen:
        print("no case studies available yet"); return
    n = len(chosen)
    rows = (n + 1) // 2
    fig, axs = plt.subplots(rows, 2, figsize=(7.2, 1.8 * rows + 1.0), squeeze=False,
                            layout=None)   # the legend needs reserved space, which constrained layout will not give
    for ax, (label, sid) in zip(axs.ravel(), chosen.items()):
        L = ladder(sid, perf, abl)
        if L.empty:
            ax.set_visible(False); continue
        colour = {"A": PALETTE["published"], "B": PALETTE["corrected"], "C": PALETTE["drop"], "K": PALETTE["gain"]}
        y = np.arange(len(L))[::-1]
        ax.scatter(L.value, y, s=22, color=[colour[k] for k in L.kind])
        ax.axvline(L.value.iloc[0], color=PALETTE["published"], lw=0.6, ls=":")
        ax.axvline(L.value.iloc[-1], color=PALETTE["corrected"], lw=0.6, ls=":")
        ax.set_yticks(y); ax.set_yticklabels(L.condition, fontsize=6)
        field = meta.field.get(sid, "")
        ax.set_title(f"{label}: {sid} — {L.attrs['metric']}\n{field}", fontsize=7, loc="left")
        ax.tick_params(axis="x", labelsize=6.5)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=PALETTE["published"], label="leaky order"),
                        plt.Line2D([], [], marker="o", ls="", color=PALETTE["drop"], label="only this step corrected"),
                        plt.Line2D([], [], marker="o", ls="", color=PALETTE["gain"], label="only this step leaks"),
                        plt.Line2D([], [], marker="o", ls="", color=PALETTE["corrected"], label="leakage-free")],
               loc="lower center", ncols=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    print(save(fig, FIG / "fig6"))


main()
