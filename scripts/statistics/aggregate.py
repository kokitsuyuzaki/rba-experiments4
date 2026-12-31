"""Collect the per-study results into the tables the manuscript draws from."""
import csv, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rba4.metrics import HIGHER, delta, ROOT
FAMILY = {"auroc": "auroc", "auprc": "auroc", "accuracy": "accuracy", "balanced_accuracy": "accuracy", "f1": "accuracy",
          "f1_macro": "accuracy", "sensitivity": "accuracy", "specificity": "accuracy",
          "mcc": "mcc",
          "precision": "accuracy", "recall": "accuracy", "ppv": "accuracy", "npv": "accuracy",
          "kappa": "accuracy", "youden": "accuracy", "dice": "accuracy", "iou": "accuracy",
          "cindex": "cindex", "mean_cindex": "cindex", "concordance": "cindex", "c_index": "cindex", "r2": "correlation", "pearson": "correlation", "spearman": "correlation",
          "rmse": "error", "mae": "error", "brier": "error", "logloss": "error", "ibs": "error",
          "medae": "error", "mse": "error", "mape": "error", "smape": "error",
          "auroc_foldmean": "auroc", "auprc_foldmean": "auroc", "accuracy_foldmean": "accuracy"}

def flat(v):
    """TSV cells hold no newlines or tabs: a quoted block in a study file would otherwise break the table."""
    if not isinstance(v, str): return v
    return " ".join(v.split())


#: values a study may record that are statistics about a comparison rather than a performance metric;
#: they are kept in the per-study file but never enter the performance tables or the primary choice
NOT_PERFORMANCE = ("holm_p", "p_value", "pval", "_p_vs_", "nominal_p", "q_value", "mean_rank")


def is_performance(metric: str) -> bool:
    m = str(metric).lower()
    return not any(k in m for k in NOT_PERFORMANCE)


def family_of(metric: str) -> str:
    m = str(metric).lower()
    if m in FAMILY: return FAMILY[m]
    for key, fam in FAMILY.items():          # auroc_1y, accuracy_fold3 and the like
        if m.startswith(key): return fam
    return "other"


VERDICTS = {"maintained": "Maintained", "attenuated": "Attenuated", "reversed": "Reversed",
            "inconclusive": "Inconclusive", "not_assessable": "Not assessable",
            "not assessable": "Not assessable", "notassessable": "Not assessable"}


def verdict_of(m: dict) -> str:
    """The conclusion verdict as the study file records it, spelled one way.

    Agents have written these in several casings and with either a space or an underscore; the figures group
    on the string, so they are normalised here rather than by editing fifteen study files.
    """
    # a study that reports several settings records a verdict under each; the plan names one representative
    # comparison per paper, so the setting whose name the primary block gives is the one read here
    # the verdict sits under whichever block the study used for its results; "result" is the common one
    cj = m.get("conclusion")
    if not isinstance(cj, (str, dict)) or (isinstance(cj, dict) and not cj):
        for alt in ("result", "results"):      # studies have used both spellings for the same block
            if isinstance(m.get(alt), dict):
                cj = m[alt]; break
    named = None
    if isinstance(cj, dict):
        task = str((m.get("primary") or {}).get("task", "")).lower()
        for k, v in cj.items():
            if isinstance(v, dict) and v.get("conclusion") and (
                    k.lower() in task or k.lower().replace("_", "-") in task
                    or k.lower().replace("_", " ") in task or k.lower().replace("_", "") in task.replace("-", "")):
                named = v
                break
    for block in (m, named, cj if isinstance(cj, dict) else None, m.get("result") or {},
                  m.get("reproduction") or {}, m.get("primary") or {}):
        if not isinstance(block, dict):
            continue
        for key in ("conclusion", "conclusion_verdict"):   # both names are in use across the study files
            v = block.get(key) if not isinstance(block.get(key), dict) else None
            if isinstance(v, str) and v.strip():
                return VERDICTS.get(v.strip().lower().replace("-", "_"), v.strip())
    return ""


def delta_is_structural(m: dict) -> bool:
    """Whether this paper's two arms are identical by construction rather than by measurement.

    A paper can have a leaking step that does not touch the comparison its own primary target is scored on --
    an over-sampler applied only to a variant the paper does not headline, for instance -- in which case A and
    B are the same run and the difference is exactly zero before anything is computed. Such a paper belongs in
    the ledger and in the per-step analysis, but counting it among the papers whose result "stayed within two
    points" would be counting a free pass, so it is marked and reported separately.
    """
    for block in (m, m.get("primary") or {}, m.get("results") or {}, m.get("result") or {}):
        if isinstance(block, dict) and block.get("delta_structural_zero") is True:
            return True
    note = str(((m.get("primary") or {}).get("note") or "")).lower()
    return "condition a equals condition b exactly" in note


def selected_count(study_dir: Path) -> str:
    """How many features the selection step kept under the authors' order, from the study's own results file.

    Only keys that say so unambiguously are read: a study that records the size of its input matrix under a
    name like n_genes is not reporting a selection count, and guessing from such a name would put a wrong
    number on a figure. Studies that record nothing are left blank and the figure says so.
    """
    f = study_dir / "results.json"
    if not f.exists():
        return ""
    try:
        d = json.loads(f.read_text())
    except Exception:
        return ""
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and (
                k.startswith("n_selected_all") or k == "n_selected_A"):
            return str(int(v))
    return ""


def summary_gate(sid: str, classes, has_results: bool) -> dict:
    """Whether a paper may enter the pooled summary, and why not when it may not.

    The plan requires A and B to be scored on the same evaluation targets, so the condition is checked
    against the saved predictions rather than assumed: a paper whose two arms do not cover the same
    samples is reported on its own and kept out of every pooled statistic.
    """
    if not has_results:
        return dict(in_summary=0, out_of_summary_reason="no results yet")
    if not classes:
        return dict(in_summary=0, out_of_summary_reason="no leakage path recorded")
    import glob
    files = sorted(glob.glob(str(ROOT / f"results/predictions/{sid}.tsv.gz"))) or \
            sorted(glob.glob(str(ROOT / f"results/predictions/{sid}_*.tsv.gz")))
    if not files:
        return dict(in_summary=0, out_of_summary_reason="no per-sample predictions saved")
    for f in files:
        try:
            d = pd.read_csv(f, sep="\t", usecols=["sample", "condition"])
        except Exception as e:
            return dict(in_summary=0, out_of_summary_reason=f"predictions unreadable ({type(e).__name__})")
        a = set(d.loc[d.condition == "A", "sample"]); b = set(d.loc[d.condition == "B", "sample"])
        if not a or not b:
            continue
        if a != b:
            return dict(in_summary=0,
                        out_of_summary_reason="A and B do not evaluate the same samples")
        return dict(in_summary=1, out_of_summary_reason="")
    return dict(in_summary=0, out_of_summary_reason="no A and B predictions to compare")


def gate_note(m: dict) -> str:
    """A study's own statement of why its two conditions cannot be pooled with the rest, if it makes one.

    A paper whose leaking step is the exclusion of a whole cohort after its results were seen has A and B on
    different patients by construction. That is not a defect in the comparison, and the generic message the
    gate produces would read as though it were, so the study may state the reason itself under
    `result.not_pooled`.
    """
    for block in (m.get("result") or {}, m.get("reproduction") or {}, m):
        if isinstance(block, dict) and isinstance(block.get("not_pooled"), str):
            return " ".join(block["not_pooled"].split())
    return ""


def studies():
    for f in sorted(ROOT.glob("studies/*/meta.yaml")):
        try: m = yaml.safe_load(open(f))
        except yaml.YAMLError as e:
            print(f"skipped {f}: {type(e).__name__}"); continue
        if not isinstance(m, dict): print(f"skipped {f}: not a mapping"); continue
        m["dir"] = f.parent; yield m

def main():
    meta_rows, prim, abl = [], [], []
    metric_of, model_of, dataset_of = {}, {}, {}
    for m in studies():
        sid = m["study_id"]; p = ROOT / f"results/reproduction/{sid}_metrics.tsv"
        lk = m.get("leakage", {}) or {}; pr = m.get("primary", {}) or {}; rp = m.get("reproduction", {}) or {}
        pl = m.get("pipeline", {}) or {}; dt = m.get("data", {}) or {}
        classes = lk.get("classes", []) or []
        meta_rows.append(dict(study_id=sid, doi=m.get("doi", ""), title=m.get("title", ""),
                              year=m.get("year", ""), field=m.get("field", ""),
                              journal=m.get("journal", ""), leak_classes="+".join(lk.get("classes", []) or []),
                              evidence=lk.get("evidence_level", ""), n_samples=(m.get("data") or {}).get("n_samples", ""),
                              n_features=(m.get("data") or {}).get("n_features", ""), cv=(m.get("pipeline") or {}).get("cv", ""),
                              model=pr.get("model", ""), metric=pr.get("metric", ""), published=pr.get("published_value", ""),
                              claim_type=pr.get("claim_type", ""), fidelity=rp.get("fidelity", ""),
                              conclusion_verdict=verdict_of(m), reproduction_verdict=str(rp.get("verdict", "")),
                              leak_count=len(classes),
                              **{**summary_gate(sid, classes, p.exists()),
                                 **({"out_of_summary_reason": gate_note(m)}
                                    if gate_note(m) and not summary_gate(sid, classes, p.exists())["in_summary"]
                                    else {})},
                              preprocessing=pl.get("preprocessing", ""),
                              feature_selection=pl.get("feature_selection", ""),
                              dimension_reduction=pl.get("dimension_reduction", ""),
                              n_selected=pl.get("n_selected", "") or selected_count(m["dir"]),
                              # a study whose several "models" are one method applied to different slices of
                              # the same data (per-segment, per-window, per-region) has no ranking of methods
                              # to reverse; it says so here and the ranking analysis leaves it out
                              models_are_methods=bool((m.get("results") or m.get("result") or {})
                                                      .get("ranking_comparable", True)),
                              delta_structural_zero=delta_is_structural(m),
                              target=dt.get("target", ""), has_results=p.exists()))
        metric_of[sid] = pr.get("metric", ""); model_of[sid] = pr.get("model", "")
        dataset_of[sid] = pr.get("dataset", "")
        if not p.exists(): continue
        t = pd.read_csv(p, sep="\t")
        for (ds, mod, metric), g in t.groupby(["dataset", "model", "metric"], dropna=False):
            v = g.groupby("condition")["value"].mean()
            if not {"A", "B"} <= set(v.index): continue
            if not is_performance(metric): continue
            row = dict(study_id=sid, dataset=ds, model=mod, metric=metric, family=family_of(metric),
                       A=v["A"], B=v["B"], delta=delta(metric, v["A"], v["B"]), n_seeds=g.seed.nunique(),
                       is_primary=0)
            # The plan asks whether the gap to a simple baseline survives the correction, which needs D beside
            # A and B. A study only has D where its claim rests on a comparison, so the columns are empty for
            # the rest, and that is the honest state rather than a zero.
            if "D" in v.index:
                row["D"] = v["D"]
                row["delta_B_minus_D"] = delta(metric, v["B"], v["D"])
                row["delta_A_minus_D"] = delta(metric, v["A"], v["D"])
            prim.append(row)
            for c in v.index:
                if c.startswith(("C_", "K_")):
                    abl.append(dict(study_id=sid, dataset=ds, model=mod, metric=metric, condition=c, value=v[c],
                                    delta_from_A=delta(metric, v["A"], v[c]), delta_to_B=delta(metric, v[c], v["B"])))
    P0 = pd.DataFrame(prim)
    if len(P0):
        P0["is_primary"] = 0
        want = {r["study_id"]: r for r in meta_rows}
        for sid, g in P0.groupby("study_id"):
            pm = str(metric_of.get(sid, "")).strip(); pmod = str(model_of.get(sid, "")).strip()
            pds = str(dataset_of.get(sid, "")).strip()
            if pds:                              # a study that names its primary dataset is not left to sort order
                named = g[g.dataset.astype(str) == pds]
                if not named.empty: g = named
            cand = g[g.metric.astype(str) == pm] if pm else g.iloc[0:0]
            if cand.empty:                       # the declared metric is absent: fall back to the family
                cand = g[g.family == family_of(pm)] if pm else g
            if cand.empty:
                cand = g
            if pmod:
                exact = cand[cand.model.astype(str) == pmod]
                if not exact.empty: cand = exact
            pick = cand.sort_values(["dataset", "model"]).index[0]
            P0.loc[pick, "is_primary"] = 1
        prim = P0.to_dict("records")

    T = ROOT / "results/tables"; T.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_rows).map(flat).to_csv(T / "studies.tsv", sep="\t", index=False)
    P = pd.DataFrame(prim).map(flat); P.to_csv(T / "performance.tsv", sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(abl).map(flat).to_csv(T / "ablation.tsv", sep="\t", index=False, float_format="%.6g")
    print(f"studies: {len(meta_rows)}, with results: {sum(r['has_results'] for r in meta_rows)}, "
          f"comparisons: {len(P)}, ablation rows: {len(abl)}")
main()
