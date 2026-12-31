"""Aggregate the audited papers: one value per paper, by metric family, with paper-level bootstrap intervals."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rba4.metrics import HIGHER, ROOT

THRESH = (0.01, 0.02, 0.05)          # "no real change" bands; 0.02 is the primary one
REL = {"error"}                      # families compared on a relative scale

def load():
    P = pd.read_csv(ROOT / "results/tables/performance.tsv", sep="\t")
    S = pd.read_csv(ROOT / "results/tables/studies.tsv", sep="\t")
    return P, S

def per_paper(P, S):
    """The representative comparison of each paper: the primary metric where it is marked, else the first row."""
    rows = []
    for sid, g in P.groupby("study_id"):
        h = g[g.is_primary == 1]
        r = (h if len(h) else g).iloc[0].to_dict()
        if len(h) > 1:                                  # several datasets or models share the primary metric
            r["A"], r["B"] = h.A.mean(), h.B.mean(); r["delta"] = h.delta.mean(); r["n_rows"] = len(h)
        rows.append(r)
    out = pd.DataFrame(rows).merge(S, on="study_id", how="left", suffixes=("", "_meta"))
    out["rel_delta"] = out.delta / out.A.abs().replace(0, np.nan)
    out["scale"] = np.where(out.family.isin(REL), out.rel_delta, out.delta)
    return out

def boot(v, n=10000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2: return (np.nan, np.nan)
    g = np.random.default_rng(seed); m = [np.median(g.choice(v, len(v))) for _ in range(n)]
    return tuple(np.percentile(m, [2.5, 97.5]))

def cluster_boot(df, key, n=10000, seed=0):
    """Resample clusters of papers that share a dataset, so a reused public dataset is not counted as independent."""
    g = np.random.default_rng(seed); cl = df[key].fillna("none").astype(str).values; u = np.unique(cl); m = []
    for _ in range(n):
        pick = g.choice(u, len(u)); v = np.concatenate([df.scale.values[cl == c] for c in pick])
        v = v[np.isfinite(v)]
        if len(v): m.append(np.median(v))
    return tuple(np.percentile(m, [2.5, 97.5])) if m else (np.nan, np.nan)

def main():
    P, S = load()
    D = per_paper(P, S)
    D.to_csv(ROOT / "results/tables/primary.tsv", sep="\t", index=False, float_format="%.6g")
    out = {"n_papers_with_results": int(len(D)), "n_papers_in_ledger": int(len(S))}
    fam = []
    for f, g in D.groupby("family"):
        lo, hi = boot(g.scale)
        fam.append(dict(family=f, n=len(g), median=float(np.median(g.scale)), q1=float(np.quantile(g.scale, .25)),
                        q3=float(np.quantile(g.scale, .75)), ci_lo=lo, ci_hi=hi,
                        max_drop=float(g.scale.max()), max_gain=float(g.scale.min())))
    pd.DataFrame(fam).to_csv(ROOT / "results/tables/by_metric_family.tsv", sep="\t", index=False, float_format="%.5g")
    out["by_family"] = fam
    for t in THRESH:
        out[f"share_at_{t}"] = dict(dropped=float((D.scale > t).mean()), unchanged=float((D.scale.abs() <= t).mean()),
                                    improved=float((D.scale < -t).mean()))
    out["cluster_bootstrap_median_all"] = cluster_boot(D, "dataset")
    # by leakage class, counting a paper once per class it carries
    cls = []
    for c in sorted({c for s in D.leak_classes.fillna("") for c in s.split("+") if c}):
        g = D[D.leak_classes.fillna("").str.contains(c)]
        if len(g): cls.append(dict(leak_class=c, n=len(g), median=float(np.median(g.scale)), ci=boot(g.scale)))
    out["by_leak_class"] = cls
    # associations, reported as estimates with intervals rather than tests
    A = []
    for v, lab in ((np.log10(pd.to_numeric(D.n_samples, errors="coerce")), "log10_n"),
                   (np.log10(pd.to_numeric(D.n_features, errors="coerce")), "log10_p"),
                   (np.log10(pd.to_numeric(D.n_features, errors="coerce") / pd.to_numeric(D.n_samples, errors="coerce")), "log10_p_over_n")):
        m = np.isfinite(v) & np.isfinite(D.scale)
        if m.sum() >= 10:
            from scipy.stats import spearmanr
            r = spearmanr(v[m], D.scale[m]); A.append(dict(variable=lab, n=int(m.sum()), spearman=float(r.statistic), p=float(r.pvalue)))
        else: A.append(dict(variable=lab, n=int(m.sum()), spearman=None, p=None, note="fewer than 10 papers"))
    out["associations"] = A

    # how often the ordering of methods moves, over the papers that compare two or more on one dataset and metric
    pairs = reversed_pairs = 0; winners = []
    for (sid, ds, metric), g in P.groupby(["study_id", "dataset", "metric"]):
        if g.model.nunique() < 2:
            continue
        v = g[["A", "B"]].to_numpy()
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                pairs += 1
                if np.sign(v[i, 0] - v[j, 0]) != np.sign(v[i, 1] - v[j, 1]):
                    reversed_pairs += 1
        winners.append(g.sort_values("A", ascending=False).model.iloc[0]
                       != g.sort_values("B", ascending=False).model.iloc[0])
    out["rankings"] = dict(n_comparisons=len(winners), n_papers=int(P[P.groupby(["study_id", "dataset", "metric"])
                           .model.transform("nunique") >= 2].study_id.nunique()),
                           n_pairs=pairs, n_pairs_reversed=reversed_pairs,
                           share_pairs_reversed=(reversed_pairs / pairs if pairs else None),
                           n_winner_changes=int(sum(winners)),
                           share_winner_changes=(float(np.mean(winners)) if winners else None))

    # how closely the reproduction of the published analysis came to the printed value
    rep = S[S.has_results] if "has_results" in S else S
    out["reproduction"] = dict(n_with_results=int(len(rep)),
                               by_fidelity={str(k): int(v) for k, v in rep.fidelity.fillna("unrecorded")
                                            .value_counts().items()})

    out["fields_rebuilt"] = int(rep.field.nunique()) if "field" in rep else None
    (ROOT / "results/tables/summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:2000])
main()
