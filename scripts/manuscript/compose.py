#!/usr/bin/env python3
"""Assemble the manuscript from the drafted prose and the aggregated tables.

Every number in the text comes from this script, never from a figure read by eye or a value typed by hand.
The values are also written to manuscript/numbers.json so that check_numbers.py can confirm the English
manuscript, the Japanese manuscript and the built documents all carry the same ones.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]
T = R / "results/tables"
M = R / "manuscript"


def tsv(name, **kw):
    f = T / name
    return pd.read_csv(f, sep="\t", **kw) if f.exists() else pd.DataFrame()


def ints(x):
    return f"{int(x):,}"


def pp(x, d=1):
    """A difference on a 0-1 metric, written in points."""
    return f"{100 * float(x):.{d}f}"


def collect() -> dict:
    s = json.loads((T / "summary.json").read_text()) if (T / "summary.json").exists() else {}
    search = tsv("../../literature/search_results.tsv".replace("../../", "")) if False else None
    lit = R / "literature"
    n_search = sum(1 for _ in open(lit / "search_results.tsv")) - 1
    log = pd.read_csv(lit / "search_log.tsv", sep="\t")
    n_fulltext = len(list((Path("/data/rba4/raw/fulltext")).glob("*.xml.gz")))
    cand = pd.read_csv(lit / "candidates_priority.tsv", sep="\t", engine="python", on_bad_lines="skip")
    triage = pd.concat([pd.read_csv(f, sep="\t", engine="python", on_bad_lines="skip")
                        for f in sorted(lit.glob("triage_*.tsv"))], ignore_index=True)
    st = tsv("studies.tsv")
    prim = tsv("primary.tsv")
    prim = prim[prim.is_primary == 1] if "is_primary" in prim else prim
    fam = tsv("by_metric_family.tsv")
    abl = tsv("ablation.tsv")

    d = dict(
        n_search=ints(n_search),
        n_queries=ints(log.query_id.nunique()) if "query_id" in log else "",
        n_hits=ints(log.hits.sum()) if "hits" in log else "",
        n_fetched=ints(log.fetched.sum()) if "fetched" in log else "",
        n_not_fetched=ints(log.not_fetched.sum()) if "not_fetched" in log else "",
        n_fulltext=ints(n_fulltext),
        n_screened_flagged=ints(len(cand)),
        n_triaged=ints(len(triage)),
        n_eligible=ints((triage.decision == "eligible").sum()) if "decision" in triage else "",
        n_excluded=ints((triage.decision == "excluded").sum()) if "decision" in triage else "",
        n_uncertain=ints((triage.decision == "uncertain").sum()) if "decision" in triage else "",
        n_ledger=ints(len(st)),
        n_reanalysed=ints(int(st.has_results.sum())) if "has_results" in st else "0",
        n_fields=ints(st.field.nunique()) if "field" in st else "",
        n_ablation_rows=ints(len(abl)),
    )
    if len(prim):
        d["n_primary"] = ints(len(prim))
        for _, r in fam.iterrows():
            k = r.family
            d[f"{k}_n"] = ints(r.n)
            d[f"{k}_median"] = pp(r["median"])
            d[f"{k}_q1"] = pp(r.q1)
            d[f"{k}_q3"] = pp(r.q3)
            d[f"{k}_max_drop"] = pp(r.max_drop)
        for b in ("0.01", "0.02", "0.05"):
            sh = s.get(f"share_at_{b}", {})
            for key in ("dropped", "unchanged", "improved"):
                d[f"share_{key}_{b.replace('.', '')}"] = f"{100 * sh.get(key, 0):.0f}"
            # the same shares over the papers whose two arms could have differed, for the sentence that says so
            shm = s.get(f"share_at_{b}_measured", {})
            for key in ("dropped", "unchanged", "improved"):
                if key in shm:
                    d[f"sharem_{key}_{b.replace('.', '')}"] = f"{100 * shm[key]:.0f}"
            if shm.get("n"):
                d[f"sharem_n_{b.replace('.', '')}"] = ints(shm["n"])
        if s.get("n_structural_zero"):
            d["n_structural_zero"] = ints(s["n_structural_zero"])
    if len(abl):
        a = abl[abl.condition.str.startswith(("C_", "K_"))]
        if len(a):
            # the condition names carry a C_ or K_ prefix; the step is what follows it
            d["ablation_steps"] = ints(a.condition.str.replace(r"^[CK]_", "", regex=True).nunique())
            d["ablation_instances"] = ints(a.groupby(["study_id", "condition"]).ngroups)
    # The largest difference outside the two families the abstract already quotes, so that a paper whose
    # metric has its own scale is not left out of the summary by the choice of which families to quote.
    WORDS = {"mcc": "Matthews correlation", "cindex": "concordance index", "kappa": "Cohen kappa"}
    other = prim[~prim.family.isin(["accuracy", "auroc"])] if len(prim) else prim
    if len(other):
        big = other.loc[other.delta.abs().idxmax()]
        d.update(big_study=str(big.study_id), big_field=str(big.field),
                 big_metric=WORDS.get(str(big.family), str(big.metric).replace("_", " ")),
                 big_a=f"{big.A:.2f}", big_b=f"{big.B:.2f}")
    # One per-paper fact the text names: a reporting choice that moves the headline further than either leak.
    # Read from that study's own results file so it cannot drift from what was computed.
    n208 = R / "studies/N0208/results.json"
    if n208.exists():
        try:
            a0 = json.loads(n208.read_text())["A0"]
            best = max(a0, key=lambda k: a0[k]["mean_auc"])
            d["agg_mean"] = f"{a0[best]['mean_auc']:.3f}"
            d["agg_pooled"] = f"{a0[best]['pooled_validation_auc']:.3f}"
            d["agg_gap"] = f"{100 * (a0[best]['mean_auc'] - a0[best]['pooled_validation_auc']):.1f}"
        except Exception as e:
            print(f"N0208 aggregation fact not read: {type(e).__name__}")
    # One paper was also evaluated with spatially honest folds. Its two intervals are the clearest evidence
    # we have that the size of a preprocessing leak depends on whether the split itself is honest, so both are
    # read from that study's own result files rather than written out by hand.
    try:
        rnd = json.loads((R / "studies/P0503/results_main.json").read_text())["ci"]["rmse"]
        spt = json.loads((R / "studies/P0503/results_spatial.json").read_text())["ci"]["rmse"]
        d.update(split_random_delta=f"{rnd[0]:.3f}", split_random_lo=f"{rnd[1]:.3f}", split_random_hi=f"{rnd[2]:.3f}",
                 split_spatial_delta=f"{spt[0]:.3f}", split_spatial_lo=f"{spt[1]:.3f}", split_spatial_hi=f"{spt[2]:.3f}",
                 split_ratio=f"{spt[0] / rnd[0]:.0f}")
    except Exception as e:
        print(f"P0503 split facts not read: {type(e).__name__}")
    # selection stability, collected with the sentence each value came from
    stab = R / "results/tables/selection_stability.tsv"
    if stab.exists():
        sb = pd.read_csv(stab, sep="\t")
        if len(sb):
            v = sb.jaccard_A_vs_B.sort_values()
            # a study id may carry a suffix naming which of its measurements a row is (_state, _cox, _de);
            # the paper count must not double-count a paper that contributed two
            papers = sb.study_id.str.replace(r"_[a-z]+$", "", regex=True).nunique()
            d.update(stab_n=ints(papers), stab_rows=ints(len(sb)),
                     stab_lo=f"{v.iloc[0]:.2f}", stab_hi=f"{v.iloc[-1]:.2f}",
                     stab_median=f"{v.median():.2f}")
    # The clearest conclusion reversal: a survival signature's advantage over the clinical baseline, with and
    # without the leak. Read from that study's own result file so the text cannot drift from what was computed.
    try:
        g = json.loads((R / "studies/P0040/results.json").read_text())["canonical_noamp"]
        ad, bd = g["ci_A_vs_D_cindex"], g["ci_B_vs_D_cindex"]
        d.update(rev_a=f"{g['cindex']['A']:.3f}", rev_b=f"{g['cindex']['B']:.3f}",
                 rev_d=f"{g['cindex']['D']:.3f}",
                 rev_ad=f"{ad[0]:+.3f}", rev_ad_lo=f"{ad[1]:+.3f}", rev_ad_hi=f"{ad[2]:+.3f}",
                 rev_bd=f"{bd[0]:+.3f}", rev_bd_lo=f"{bd[1]:+.3f}", rev_bd_hi=f"{bd[2]:+.3f}")
    except Exception as e:
        print(f"P0040 reversal facts not read: {type(e).__name__}")
    # the paper that bounded its own leakage on one fold, so the sentence comparing the two cites its own number
    b = prim[(prim.study_id == "P0085") & (prim.is_primary == 1)]
    if len(b):
        d["selfbound_measured"] = pp(b.iloc[0].delta)
        d["selfbound_metric"] = b.iloc[0].metric

    # papers that name a leak of their own: what the named step was worth, and what the unnamed step was worth
    named = {"N0097": ("quantile", "pcut"), "P0783": ("relief", "tuning"), "N0203": ("minmax", "sva")}
    nm = []
    for sid, (said, other) in named.items():
        r = prim[prim.study_id == sid]
        if r.empty:
            continue
        r = r.iloc[0]
        g = abl[(abl.study_id == sid) & (abl.metric == r.metric) & (abl.dataset == r.dataset)]
        a_said = g[g.condition == f"C_{said}"], g[g.condition == f"C_{other}"]
        if len(a_said[0]) and len(a_said[1]):
            nm.append((sid, a_said[0].iloc[0].delta_from_A, a_said[1].iloc[0].delta_from_A))
    if nm:
        d["named_papers"] = ints(len(nm))
        d["named_said_max"] = pp(max(abs(x[1]) for x in nm))
        d["named_other_max"] = pp(max(x[2] for x in nm))
        for sid, said, other in nm:                 # each paper's own pair, so no sentence borrows another's
            d[f"named_{sid}_said"] = pp(abs(said))
            d[f"named_{sid}_other"] = pp(other)

    # the two papers where an all-sample correction was given the outcome as a covariate of its own design
    lab = {"N0203": "sva", "N0061": "combat"}
    got = {}
    for sid, step in lab.items():
        r = prim[(prim.study_id == sid) & (prim.is_primary == 1)]
        k = abl[(abl.study_id == sid) & (abl.condition == f"K_{step}")]
        c = abl[(abl.study_id == sid) & (abl.condition == f"C_{step}")]
        if len(r) and len(k) and len(c):
            r = r.iloc[0]
            got[sid] = dict(a=r.A, b=r.B, delta=r.delta, metric=r.metric,
                            k=k.iloc[0].value, c_from_a=c.iloc[0].delta_from_A)
    if len(got) == 2:
        for sid, tag in (("N0203", "design_big"), ("N0061", "design_small")):
            g = got[sid]
            d.update({f"{tag}_a": f"{g['a']:.3f}", f"{tag}_b": f"{g['b']:.3f}",
                      f"{tag}_delta": pp(g["delta"]), f"{tag}_k": f"{g['k']:.3f}",
                      f"{tag}_step": pp(g["c_from_a"]),
                      f"{tag}_bound": pp(g["delta"])})

    # the simulation's controls, read from its own summary so the text cannot drift from the grid that ran
    sim = R / "results/tables/simulation_summary.tsv"
    if sim.exists():
        sm = pd.read_csv(sim, sep="\t")
        null = sm[sm.n_informative == 0]
        if len(null):
            d["sim_reps"] = ints(sm.reps.max())
            d["sim_cells"] = ints(len(sm))
            top = null.nlargest(1, "delta").iloc[0]
            d.update(sim_null_a=f"{top.A:.3f}", sim_null_b=f"{top.B:.3f}",
                     sim_null_n=ints(top.n), sim_null_p=f"{int(top.p):,}",
                     sim_null_lo=f"{null.B.min():.3f}", sim_null_hi=f"{null.B.max():.3f}")
            byk = null.groupby("kind").delta.median()
            if "pca" in byk.index:
                d["sim_null_pca"] = f"{byk['pca']:+.3f}"
                d["sim_null_pca_max"] = f"{null[null.kind == 'pca'].delta.max():+.3f}"
                d["sim_null_pca_cells"] = ints(int((null.kind == "pca").sum()))
        real = sm[sm.n_informative > 0]
        if len(real):
            r = real.groupby("kind").delta.median()
            for key, name in (("sel", "selection_ttest"), ("smote", "smote"), ("pca", "pca"),
                              ("scale", "standardise")):
                if name in r.index:
                    d[f"sim_real_{key}"] = f"{r[name]:+.3f}"
    # the largest change in any bounded family, so the abstract does not name the smaller of two maxima
    fams = {f["family"]: f for f in (s.get("by_family") or [])}
    bounded = {"accuracy", "auroc", "cindex", "mcc", "correlation"}   # see visualization/common.py
    bd = [f for n, f in fams.items() if n in bounded and f.get("max_drop") is not None]
    if bd:
        big = max(bd, key=lambda f: f["max_drop"])
        d["both_max_drop"] = pp(big["max_drop"])
        d["both_max_family"] = big["family"]

    # How many repetitions each paper actually ran, against the plan's floor. A deterministic scheme -- leave
    # one out, or a fixed published split -- has nothing to repeat and is counted separately from a randomised
    # scheme run below the floor, which is a deviation and is reported as one.
    if "n_seeds" in prim:
        det = prim[prim.n_seeds <= 1]
        rnd = prim[prim.n_seeds > 1]
        d["reps_deterministic"] = ints(len(det))
        d["reps_below_floor"] = ints(int((rnd.n_seeds < 20).sum()))
        d["reps_below_reduced"] = ints(int((rnd.n_seeds < 5).sum()))
        d["reps_at_floor"] = ints(int((rnd.n_seeds >= 20).sum()))
        d["reps_min"] = ints(int(rnd.n_seeds.min())) if len(rnd) else ""

    # The sensitivity analyses the plan requires, so the text can state what each subset does to the result
    for row in (s.get("sensitivity") or []):
        tag = {"all": "all", "excluding E3": "noe3", "excluding F3": "nof3",
               "excluding single splits": "nosplit", "reproduced only": "repro"}.get(row.get("subset"))
        if not tag:
            continue
        d[f"sens_{tag}_n"] = ints(row.get("n", 0))
        for f in row.get("by_family", []):
            if f["family"] in ("accuracy", "auroc"):
                d[f"sens_{tag}_{f['family']}"] = pp(f["median"])

    ca = s.get("conclusion_audit") or {}
    if ca:
        d["verdict_pending_clause"] = ints(int(ca.get("n_flagged", 0)) - int(ca.get("n_contradictions", 0)))
    if ca.get("n_recorded"):
        d.update(verdict_recorded=ints(ca["n_recorded"]), verdict_checked=ints(ca["n_checked"]),
                 verdict_contradictions=ints(ca["n_contradictions"]))
        # The sentence that carries this breakdown gives the number of papers with a representative pooled
        # comparison, so a paper held out of the pooled statistics must not appear in the counts: its verdict
        # is stated on its own, where the reason it is held out is stated with it.
        adj = st[(st.has_results == True) & (st.in_summary != False)]
        vc = adj.conclusion_verdict.fillna("") if "conclusion_verdict" in st else None
        if vc is not None:
            counts = vc[vc != ""].value_counts()
            for k, v in counts.items():
                d[f"verdict_{str(k).lower().replace(' ', '_')}"] = ints(v)
            # one phrase listing every category that actually occurs, so none is silently dropped
            d["verdict_breakdown"] = ", ".join(f"{v} {k}" for k, v in counts.items())
    # Whether a paper keeps its headline number and whether it keeps its stated conclusion are two questions,
    # and the audit can say how often they disagree. Counted here rather than asserted in the prose, because
    # an earlier draft claimed conclusions move further than numbers, which these counts do not support.
    try:
        pr = pd.read_csv(R / "results/tables/primary.tsv", sep="\t")
        pr = pr[(pr.in_summary.astype(str).str.lower() != "false") & pr.conclusion_verdict.notna()]
        moved = pr.scale.abs() >= 0.02
        kept = pr.conclusion_verdict.str.lower() == "maintained"
        d["cross_n"] = ints(len(pr))
        d["cross_steady_lost"] = ints(int(((~moved) & (~kept)).sum()))
        d["cross_moved_kept"] = ints(int((moved & kept).sum()))
        # "keeps one and loses the other" is the agreement of the two flags, not their disagreement: a paper
        # whose number holds and whose conclusion holds has moved==False and kept==True, which is the two
        # answers agreeing that the paper survives.
        d["cross_disagree"] = ints(int((moved == kept).sum()))
    except Exception as e:
        print('cross-tab skipped:', e)
    # How many papers each panel of the factor figure can use. The selected-fraction panel is the sparse one,
    # because only a paper whose own results record the count unambiguously contributes to it, and whether it
    # clears the plan's ten-paper floor has changed as papers were added; the text reads the count from here.
    try:
        fa = pd.read_csv(R / "results/tables/primary.tsv", sep="\t").copy()
        for col in ("n_samples", "n_features", "n_selected"):
            fa[col] = pd.to_numeric(fa.get(col), errors="coerce")
        frac = (fa.n_selected / fa.n_features)
        d["factor_frac_n"] = ints(int((np.isfinite(frac) & np.isfinite(fa.delta)).sum()))
        clears = int((np.isfinite(frac) & np.isfinite(fa.delta)).sum()) >= 10
        d["factor_frac_clears"] = "clears" if clears else "does not clear"
    except Exception as e:
        print("factor counts skipped:", e)
    # The plan asks whether the gap to a simple baseline survives the correction. A study carries condition D
    # only where its claim rests on a comparison, so this is a subset and is reported as one.
    try:
        pf = pd.read_csv(R / "results/tables/performance.tsv", sep="\t")
        if "D" in pf.columns:
            bd = pf[(pf.is_primary == 1) & pf.D.notna()]
            d["base_n"] = ints(len(bd))
            d["base_b_below"] = ints(int((bd.delta_B_minus_D < 0).sum()))
            d["base_a_below"] = ints(int((bd.delta_A_minus_D < 0).sum()))
            d["base_b_above"] = ints(int((bd.delta_B_minus_D >= 0).sum()))
    except Exception as e:
        print("baseline counts skipped:", e)
    rk = s.get("rankings", {}) or {}
    if rk.get("n_pairs"):
        d.update(rank_papers=ints(rk["n_papers"]),
                 rank_dominant=max(rk["per_paper"], key=lambda r: r["n_pairs"])["study_id"],
                 rank_dominant_pairs=ints(max(rk["per_paper"], key=lambda r: r["n_pairs"])["n_pairs"]),
                 rank_pairs=ints(rk["n_pairs"]), rank_pairs_reversed=ints(rk["n_pairs_reversed"]),
                 rank_share_reversed=f"{100 * rk['share_pairs_reversed']:.0f}",
                 rank_winner_changes=ints(rk["n_papers_winner_changes"]),
                 rank_share_winner=f"{100 * rk['share_papers_winner_changes']:.0f}")
        # Whether the reversals are spread across the rebuilt papers or concentrated in a few of them is the
        # part of this result that bears interpretation, and it changes as papers are added, so it is counted
        # here rather than written into the prose.
        movers = [r for r in rk["per_paper"] if r["n_reversed"]]
        still = [r for r in rk["per_paper"] if not r["n_reversed"]]
        d.update(rank_movers=ints(len(movers)),
                 rank_movers_named=", ".join(r["study_id"] for r in movers),
                 rank_still_papers=ints(len(still)),
                 rank_still_pairs=ints(sum(r["n_pairs"] for r in still)))
    rp = s.get("reproduction", {}) or {}
    for k, v in (rp.get("by_fidelity") or {}).items():
        d[f"fidelity_{k.lower()}"] = ints(v)
    # A paper rebuilt one way for the reproduction and another way for the comparison carries a compound
    # fidelity code, and the three plain codes then do not sum to the rebuilt count. Counting the remainder
    # lets the text say so instead of leaving a reader to find the gap.
    byf = rp.get("by_fidelity") or {}
    d["fidelity_mixed"] = ints(sum(v for k, v in byf.items() if k not in ("F1", "F2", "F3")))
    if s.get("n_papers_held_out") is not None:
        d["n_held_out"] = ints(s["n_papers_held_out"])
    if s.get("n_papers_with_results") is not None:
        d["n_in_summary"] = ints(s["n_papers_with_results"])
    if s.get("fields_rebuilt"):
        d["n_fields_rebuilt"] = ints(s["fields_rebuilt"])
    if len(abl):
        sys.path.insert(0, str(R / "scripts/visualization"))
        from common import step_family, sees_labels, MULTI, BOUNDED
        fams = abl.condition.map(step_family)
        d["ablation_families"] = ints(fams[~fams.isin(MULTI | {"other"})].nunique())

        # Which step family carries the largest single-step effect, read off the data rather than asserted.
        # Only the K conditions of each paper's own primary dataset and metric are used, so families are not
        # compared across metrics and a paper does not count once per metric.
        k = abl[abl.condition.str.startswith("K_")].copy()
        k["step"] = k.condition.str.replace("^K_", "", regex=True)
        k["fam"] = k.condition.map(step_family)
        k = k.merge(prim[["study_id", "dataset", "metric", "family"]], on=["study_id", "dataset", "metric"])
        k = k[~k.fam.isin(MULTI | {"other"}) & k.family.isin(BOUNDED)]
        if len(k):
            k["pts"] = k.delta_to_B * 100
            by = k.groupby("fam").pts.agg(["median", "max"]).join(
                k.groupby("fam").study_id.nunique().rename("papers"))
            top = by.sort_values("max", ascending=False)
            d["step_top_family"] = top.index[0]
            d["step_top_max"] = f"{top['max'].iloc[0]:.1f}"
            d["step_top_papers"] = ints(top["papers"].iloc[0])
            d["step_second_family"] = top.index[1]
            d["step_second_max"] = f"{top['max'].iloc[1]:.1f}"
            if "scaling" in by.index:
                d["step_scaling_median"] = f"{by.loc['scaling', 'median']:.1f}"
                d["step_scaling_papers"] = ints(by.loc["scaling", "papers"])

            # The split that holds across the most papers: whether the step is allowed to see the labels.
            # A batch correction whose design matrix was given the outcome belongs on the labels side however
            # the step is named, so sees_labels() is consulted rather than the step family alone; see
            # visualization/common.py for the two such steps and the record each is read from.
            k["sees"] = ["labels" if sees_labels(r.study_id, r.step, r.fam)
                         else ("resampling" if r.fam == "resampling" else "inputs")
                         for r in k.itertuples()]
            g = k.groupby("sees").pts.agg(["median", "max"]).join(
                k.groupby("sees").study_id.nunique().rename("papers"))
            for key, row in (("inputs", "inputs"), ("labels", "labels"), ("resampling", "resampling")):
                if row in g.index:
                    d[f"sees_{key}_median"] = f"{g.loc[row, 'median']:.2f}"
                    d[f"sees_{key}_max"] = f"{g.loc[row, 'max']:.1f}"
                    d[f"sees_{key}_papers"] = ints(g.loc[row, "papers"])
                    d[f"sees_{key}_conditions"] = ints(int((k.sees == row).sum()))
            # Points of one metric are not points of another, so the same split is also reported inside each
            # metric family that carries enough papers to have a median at all. The pooled figures above are
            # kept for the text that compares the three groups with each other, where every group is pooled
            # the same way; a family figure is what a sentence about a size in points should cite.
            for fam_name, tag in (("accuracy", "acc"), ("auroc", "auc")):
                kf = k[k.family == fam_name]
                if kf.study_id.nunique() < 3:
                    continue
                gf = kf.groupby("sees").pts.agg(["median", "max"]).join(
                    kf.groupby("sees").study_id.nunique().rename("papers"))
                for key in ("inputs", "labels", "resampling"):
                    if key in gf.index:
                        d[f"sees_{key}_{tag}_median"] = f"{gf.loc[key, 'median']:.2f}"
                        d[f"sees_{key}_{tag}_max"] = f"{gf.loc[key, 'max']:.1f}"
                        d[f"sees_{key}_{tag}_papers"] = ints(gf.loc[key, "papers"])

    # the reason codes behind the papers that were read and excluded
    if "reason_code" in triage:
        rc = triage.loc[triage.decision == "excluded", "reason_code"].fillna("").str.strip()
        rc = rc[rc != ""].value_counts()
        d["reasons"] = "; ".join(f"{k} {v}" for k, v in rc.head(8).items())
        # The codes answer different questions, so the prose compares groups of them rather than setting one
        # code against another: a paper excluded for access is excluded for access whichever access code it
        # carries, and OTHER is a residual that holds several unrelated reasons at once.
        groups = {"access": ("DATA_REQUEST", "DATA_NONPUBLIC", "DATA_LINK_DEAD", "RAW_MISSING",
                             "LABEL_MISSING"),
                  "design": ("NO_CV_METRIC", "LEAK_ABSENT", "METHOD_UNDERSPECIFIED", "NO_OOS_EXTENSION"),
                  "scope": ("OTHER",),
                  "compute": ("COMPUTE",)}
        for name, codes in groups.items():
            d[f"reasons_{name}"] = ints(int(sum(rc.get(c, 0) for c in codes)))
        d["reasons_total"] = ints(int(rc.sum()))
        for k, v in rc.items():
            d[f"reason_{k.lower()}"] = ints(v)
    return d


def render(template: Path, ctx: dict) -> str:
    text = template.read_text()
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(ctx))
    if missing:
        raise SystemExit(f"{template.name}: no value for {missing}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(ctx[m.group(1)]), text)


def main():
    ctx = collect()
    # only values the manuscripts actually cite are recorded, so the consistency check has nothing spurious to find
    used = set()
    for t in sorted((M / "templates").glob("body_*.md")):
        used |= set(re.findall(r"\{\{(\w+)\}\}", t.read_text()))
    missing = sorted(used - set(ctx))
    if missing:
        raise SystemExit(f"no value for {missing}")
    ctx_all, ctx = ctx, {k: v for k, v in ctx.items() if k in used}
    (M / "numbers.json").write_text(json.dumps(ctx, indent=1, ensure_ascii=False) + "\n")
    (M / "numbers_all.json").write_text(json.dumps(ctx_all, indent=1, ensure_ascii=False) + "\n")
    def body_of(name):
        t = (M / name).read_text()
        return t.split("\n", 1)[1].strip() if t.lstrip().startswith("## ") else t

    methods = {"body_en.md": body_of("methods_draft.md"), "body_ja.md": body_of("methods_draft_jp.md")}
    # values the Japanese edition writes in Japanese, so the consistency check looks for the right form
    localised: dict[str, str] = {}
    for src, out in (("body_en.md", "manuscript.md"), ("body_ja.md", "manuscript_jp.md")):
        t = M / "templates" / src
        if not t.exists():
            continue
        # the two words the Japanese edition takes from the data rather than from its own prose
        local = dict(ctx)
        if src == "body_ja.md":
            JA = {"Matthews correlation": "Matthews 相関係数", "concordance index": "一致指数",
                  "Cohen kappa": "Cohen のカッパ係数", "cheminformatics / QSAR": "ケモインフォマティクス・QSAR",
                  "transcriptomics": "トランスクリプトーム", "metabolomics": "メタボローム",
                  "radiomics": "ラジオミクス", "clinical": "臨床", "epidemiology": "疫学",
                  "neuroimaging": "脳画像", "proteomics": "プロテオーム"}
            for k in ("big_metric", "big_field"):
                if k in local:
                    local[k] = JA.get(local[k], local[k])
            # A value that is a word rather than a number has to be written in each language. The key stays
            # the same in both templates, and numbers_ja.json records the Japanese spelling so that the
            # consistency check looks for the right one in the right document.
            WORDS = {"clears": "満たしている", "does not clear": "下回っている"}
            for k in ("factor_frac_clears",):
                if k in local:
                    local[k] = WORDS.get(local[k], local[k])
        if src == "body_ja.md":
            localised.update({k: local[k] for k in ("big_metric", "big_field", "factor_frac_clears")
                              if k in local})
        text = render(t, local)
        marker = "<!-- methods_draft.md is inserted here by the build -->"
        if marker in text:
            text = text.replace(marker, methods[src])
        (M / out).write_text(text)
        print(f"wrote {M / out}")
    if localised:
        (M / "numbers_ja.json").write_text(json.dumps(localised, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(ctx)} values in {M / 'numbers.json'}")


main()
