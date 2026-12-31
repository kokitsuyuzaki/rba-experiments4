"""Supplementary figure: what the simulations show about when the gap is large."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import setup, save, PALETTE
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
def main():
    S = pd.read_csv(ROOT / "results/tables/simulation_summary.tsv", sep="\t")
    setup(); fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
    base = dict(n=100, p=1000, balance=0.5, rho=0.0, k_select=10)
    null = S[(S.signal == "null") & (S.n_informative == 0)]
    # (a) the positive control: no signal at all, selection on all samples against sample size and dimension
    a = ax[0, 0]
    for p, g in null[null.kind == "selection_ttest"].groupby("p"):
        g = g.sort_values("n"); a.plot(g.n, g.A, marker="o", label=f"p = {p:,}")
    a.axhline(0.5, color="k", lw=0.8, ls=":")
    a.set(xscale="log", xlabel="samples", ylabel="area under ROC curve", title="(a) No signal, selection on all samples")
    a.legend(title="features", frameon=False)
    # (b) the same settings with the selection inside the folds
    b = ax[0, 1]
    for p, g in null[null.kind == "selection_ttest"].groupby("p"):
        g = g.sort_values("n"); b.plot(g.n, g.B, marker="o", label=f"p = {p:,}")
    b.axhline(0.5, color="k", lw=0.8, ls=":")
    b.set(xscale="log", xlabel="samples", ylabel="area under ROC curve", title="(b) Same data, selection inside the folds")
    # (c) the gap by step, in the central setting
    c = ax[1, 0]
    cen = S.copy()
    for k, v in base.items(): cen = cen[cen[k] == v]
    cen = cen[(cen.signal == "medium") & (cen.n_informative == 20)].sort_values("delta")
    c.barh(cen.kind, cen.delta, xerr=[cen.delta - cen.delta_lo, cen.delta_hi - cen.delta], color=[PALETTE.get(l, "#737373") for l in cen.leak])
    c.axvline(0, color="k", lw=0.8); c.set(xlabel="difference in area under ROC curve (all samples - inside folds)",
                                           title="(c) 100 samples, 1,000 features, moderate signal")
    # (d) how the gap shrinks as real signal appears
    d = ax[1, 1]
    for kind in ("selection_ttest", "pca", "standardise", "smote"):
        g = S[(S.kind == kind) & (S.n == 100) & (S.p == 1000) & (S.balance == 0.5) & (S.rho == 0) & (S.k_select == 10)]
        g = g[g.signal.isin(["null", "weak", "medium", "strong"])]
        o = {"null": 0, "weak": 1, "medium": 2, "strong": 3}
        g = g.assign(x=g.signal.map(o)).sort_values("x")
        if len(g): d.plot(g.x, g.delta, marker="o", label=kind.replace("_", " "))
    d.set_xticks(range(4)); d.set_xticklabels(["none", "weak", "moderate", "strong"])
    d.axhline(0, color="k", lw=0.8); d.set(xlabel="signal in the data", ylabel="difference in area under ROC curve",
                                           title="(d) The gap against the strength of the real signal")
    d.legend(frameon=False)
    print(save(fig, ROOT / "results/figures/supp_simulation"))
main()
