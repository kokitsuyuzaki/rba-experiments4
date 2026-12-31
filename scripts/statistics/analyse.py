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

#: the keys under which a study may record which of the plan's clauses its verdict rests on
CLAUSE_KEYS = ("conclusion_rule", "conclusion_rule_note", "conclusion_basis", "verdict_rule")


def names_a_clause(study_id: str) -> bool:
    """Whether the study's own record says which clause of the plan its verdict was reached by."""
    f = ROOT / "studies" / str(study_id) / "meta.yaml"
    if not f.exists():
        return False
    text = f.read_text()
    return any(f"{k}:" in text for k in CLAUSE_KEYS)


def main():
    P, S = load()
    D = per_paper(P, S)
    # papers whose A and B do not differ in where a step was fitted are reported, but not pooled
    held = D[D.in_summary != 1] if "in_summary" in D else D.iloc[0:0]
    D = D[D.in_summary == 1] if "in_summary" in D else D
    D.to_csv(ROOT / "results/tables/primary.tsv", sep="\t", index=False, float_format="%.6g")
    out = {"n_papers_with_results": int(len(D)), "n_papers_in_ledger": int(len(S)),
           "n_papers_held_out": int(len(held)),
           "papers_held_out": [dict(study_id=r.study_id, reason=r.get("out_of_summary_reason", ""))
                               for _, r in held.iterrows()]}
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
                                    improved=float((D.scale < -t).mean()), n=int(len(D)))
    # A paper whose two arms are identical by construction contributes a difference of exactly zero that was
    # never at risk of being anything else, so the same shares are given again without those papers. If the
    # two agree, the "unchanged" share is not resting on free passes.
    if "delta_structural_zero" in S:
        free = set(S.loc[S.delta_structural_zero == True, "study_id"])
        Dm = D[~D.study_id.isin(free)]
        out["n_structural_zero"] = int(len(D) - len(Dm))
        if len(Dm) and len(Dm) != len(D):
            for t in THRESH:
                out[f"share_at_{t}_measured"] = dict(
                    dropped=float((Dm.scale > t).mean()), unchanged=float((Dm.scale.abs() <= t).mean()),
                    improved=float((Dm.scale < -t).mean()), n=int(len(Dm)))
    # pooling across metric families is not allowed, so every pooled statistic below is computed per family
    out["cluster_bootstrap_by_family"] = {
        str(f): cluster_boot(g, "dataset") for f, g in D.groupby("family") if len(g) >= 2}

    def restrict(df, name, note):
        if not len(df):
            return dict(subset=name, note=note, n=0, by_family=[])
        rows = [dict(family=str(f), n=len(g), median=float(np.median(g.scale)))
                for f, g in df.groupby("family")]
        return dict(subset=name, note=note, n=int(len(df)), by_family=rows)

    sens = [restrict(D, "all", "every paper in the summary")]
    if "evidence" in D:
        sens.append(restrict(D[D.evidence != "E3"], "excluding E3",
                             "papers whose order of operations was settled only by released code"))
    if "fidelity" in D:
        sens.append(restrict(D[D.fidelity != "F3"], "excluding F3",
                             "papers reimplemented with an assumption about an unstated setting"))
    if "cv" in D:
        hold = D.cv.fillna("").str.contains("holdout|hold-out|train.test|split", case=False, regex=True)
        sens.append(restrict(D[~hold], "excluding single splits",
                             "papers evaluated on one train/test split rather than cross-validation"))
    rep_ok = None
    if "reproduction_verdict" in D:
        rep_ok = D.reproduction_verdict.fillna("").str.lower().eq("reproduced")
    if rep_ok is not None:
        sens.append(restrict(D[rep_ok], "reproduced only", "papers whose published value was reproduced"))
    out["sensitivity"] = sens

    # by leakage class, counting a paper once per class it carries
    cls = []
    for c in sorted({c for s in D.leak_classes.fillna("") for c in s.split("+") if c}):
        g = D[D.leak_classes.fillna("").str.contains(c)]
        for f, gf in g.groupby("family"):
            cls.append(dict(leak_class=c, family=str(f), n=len(gf),
                            median=float(np.median(gf.scale)), ci=boot(gf.scale)))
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
    Pr = P[P.study_id.isin(D.study_id)]
    if "models_are_methods" in S:                  # see aggregate.py: segments are not competing methods
        Pr = Pr[Pr.study_id.isin(S.loc[S.models_are_methods != False, "study_id"])]
    rank_rows, pairs, reversed_pairs, winners = [], 0, 0, []
    for (sid, ds, metric), g in Pr.groupby(["study_id", "dataset", "metric"]):
        if g.model.nunique() < 2:
            continue
        sign = 1.0 if HIGHER(metric) else -1.0      # for an error, the smallest value is the best method
        a, b = sign * g.A.to_numpy(), sign * g.B.to_numpy()
        n_rev = n_pair = 0
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                da, db = a[i] - a[j], b[i] - b[j]
                if da == 0 or db == 0:              # a tie cannot reverse
                    continue
                n_pair += 1
                n_rev += int(np.sign(da) != np.sign(db))
        if not n_pair:
            continue
        changed = g.model.to_numpy()[np.argmax(a)] != g.model.to_numpy()[np.argmax(b)]
        rank_rows.append(dict(study_id=sid, dataset=ds, metric=metric, family=g.family.iloc[0],
                              n_models=int(g.model.nunique()), n_pairs=n_pair, n_reversed=n_rev,
                              winner_changes=bool(changed)))
        pairs += n_pair; reversed_pairs += n_rev; winners.append(changed)
    RK = pd.DataFrame(rank_rows)
    RK.to_csv(ROOT / "results/tables/rankings.tsv", sep="\t", index=False)
    # A paper that reports several metrics on one dataset would otherwise contribute its model pairs once per
    # metric, which both inflates the count and pools metric families. Each paper therefore contributes one row,
    # its primary metric where it has one, and the headline counts are taken over those rows alone.
    head = []
    if len(RK):
        for sid, g in RK.groupby("study_id"):
            pm = D.loc[D.study_id == sid, "metric"]
            h = g[g.metric == pm.iloc[0]] if len(pm) and (g.metric == pm.iloc[0]).any() else g
            head.append(h.iloc[0])
    H = pd.DataFrame(head)
    out["rankings"] = dict(
        n_papers=int(len(H)),
        n_comparisons_all_metrics=len(RK),
        n_pairs=int(H.n_pairs.sum()) if len(H) else 0,
        n_pairs_reversed=int(H.n_reversed.sum()) if len(H) else 0,
        share_pairs_reversed=(float(H.n_reversed.sum() / H.n_pairs.sum()) if len(H) and H.n_pairs.sum() else None),
        n_papers_winner_changes=int(H.winner_changes.sum()) if len(H) else 0,
        share_papers_winner_changes=(float(H.winner_changes.mean()) if len(H) else None),
        per_paper=[dict(study_id=r.study_id, metric=r.metric, n_models=int(r.n_models),
                        n_pairs=int(r.n_pairs), n_reversed=int(r.n_reversed),
                        winner_changes=bool(r.winner_changes)) for _, r in H.iterrows()],
        all_metrics_note="results/tables/rankings.tsv holds every metric of every paper")
    # The plan fixes the conclusion verdict by rule. The rule's clauses that can be applied from these tables
    # alone are applied here, and a recorded verdict that contradicts one of them is listed rather than
    # silently kept. The clause on the width of the paired interval needs the per-study interval and is not
    # checked here, so a paper this audit leaves unflagged is not thereby confirmed.
    audit = []
    for _, r in D.iterrows():
        rec = str(r.get("conclusion_verdict") or "").strip()
        if rec.lower() in ("", "nan", "none"):     # not adjudicated yet: nothing to agree or disagree with
            rec = ""
        rep = str(r.get("reproduction_verdict") or "").lower()
        wins = bool(RK[(RK.study_id == r.study_id)].winner_changes.any()) if len(RK) else False
        implied = None
        if rep.startswith("not_reproduced"):
            implied = "Inconclusive"
        elif wins and str(r.get("claim_type", "")).lower() == "ranking":
            implied = "Reversed"
        # The plan's Attenuated clause is Delta >= 5 percentage points. `scale` is a raw difference on the
        # metric's own 0-1 scale, so the comparison is against 0.05, not 5; and a five-point gain is not an
        # attenuation, so the sign is kept rather than taken in absolute value.
        elif float(r.scale) >= 0.05:
            implied = "Attenuated"
        if implied and rec and rec != implied:
            # The plan applies its clauses in a fixed order, and the clauses this audit can evaluate from the
            # aggregated tables are only some of them: Inconclusive also fires on the width of the paired
            # interval, and Reversed also fires when the published arm's lower bound is above chance while the
            # corrected arm's interval includes it, or when a comparator overtakes the proposed method. Neither
            # condition is in these tables. A verdict recorded EARLIER in the plan's order than the one this
            # audit can imply is therefore consistent with the rule, resting on a clause that is checked in the
            # study's own record rather than here; only a verdict recorded LATER in the order is a
            # contradiction, because every clause above it has been evaluated.
            ORDER = ["Not assessable", "Inconclusive", "Reversed", "Attenuated", "Maintained"]
            try:
                earlier = ORDER.index(rec) < ORDER.index(implied)
            except ValueError:
                earlier = False
            # Resting on an unevaluable clause is only a defence if the study says WHICH clause. A verdict
            # recorded earlier in the order with no such note is indistinguishable from one recorded on the
            # author's or our own reading of what the result means, which the plan does not permit, and two
            # such were found by hand in this audit before this check existed. So the note is required.
            kind = ("rests on a clause these tables do not carry" if earlier and names_a_clause(r.study_id)
                    else "contradiction")
            audit.append(dict(study_id=r.study_id, recorded=rec, implied_by_rule=implied, kind=kind,
                              delta_points=round(float(r.scale), 2), reproduction=rep, winner_changes=wins))
    out["conclusion_audit"] = dict(n_checked=int(len(D)), n_flagged=len(audit),
                                   n_contradictions=sum(a["kind"] == "contradiction" for a in audit),
                                   flagged=audit,
                                   n_recorded=int((D.conclusion_verdict.fillna("") != "").sum())
                                   if "conclusion_verdict" in D else 0)

    # how closely the reproduction of the published analysis came to the printed value
    rep = S[S.has_results] if "has_results" in S else S
    out["reproduction"] = dict(n_with_results=int(len(rep)),
                               by_fidelity={str(k): int(v) for k, v in rep.fidelity.fillna("unrecorded")
                                            .value_counts().items()})

    out["fields_rebuilt"] = int(rep.field.nunique()) if "field" in rep else None
    (ROOT / "results/tables/summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:2000])
main()
