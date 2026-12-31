"""N0073: conditions A, B, C_<step>, K_<step> for the oocyte selected-eigengene target,
plus the three feature spaces under both arms and the granulosa compartment.

Run with
  cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts \
  /data/conda/envs/rba4-py/bin/python studies/N0073/run.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rba4.core import Pipe, Stage, oof, run_conditions, splits   # noqa: E402
from rba4.metrics import ROOT, evaluate, paired_ci, record       # noqa: E402
from pipeline import DePanel, ModuleSelect, VarGenes, Wgcna      # noqa: E402

PROC = Path("/data/rba4/processed/N0073")
SID = "N0073"
SEEDS = range(20)
KGENES = 4000
NJOBS = 8
PUBLISHED = {
    "oocyte": {"selected_eigengenes": [0.914, 0.921, 0.921], "integrated_panel": [0.892, 0.901, 0.906],
               "all_eigengenes": [0.808, 0.817, 0.838], "selected_hubs": [0.795, 0.806, 0.815],
               "de_panel": [0.775, 0.770, 0.792]},
    "granulosa": {"de_panel": [0.839, 0.858, 0.911], "selected_eigengenes": [0.695, 0.774, 0.837],
                  "integrated_panel": [0.661, 0.776, 0.820], "selected_hubs": [0.659, 0.730, 0.813],
                  "all_eigengenes": [0.581, 0.660, 0.753]},
}


def est():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                                            C=1.0, max_iter=20000))


def stages_for(space):
    s = [Stage("vargenes", VarGenes(KGENES), leak="L2")]
    if space == "selected_eigengenes":
        s += [Stage("wgcna", Wgcna(k_genes=KGENES), leak="L3"),
              Stage("modsel", ModuleSelect(3), leak="L4")]
    elif space == "all_eigengenes":
        s += [Stage("wgcna", Wgcna(k_genes=KGENES), leak="L3")]
    elif space == "de_panel":
        s += [Stage("depanel", DePanel(100), leak="L1")]
    else:
        raise ValueError(space)
    return s


def foldmean(runs, metric, task="multiclass"):
    out = {}
    for r in runs:
        vals = []
        for f in np.unique(r["fold"]):
            m = r["fold"] == f
            if len(np.unique(r["y"][m])) < 2:
                continue
            s = np.asarray(r["score"])[m]
            try:
                vals.append(evaluate(r["y"][m], s, r["pred"][m])[metric])
            except (ValueError, KeyError):
                continue
        if vals:
            out.setdefault(r["condition"], []).append(float(np.mean(vals)))
    return {c: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for c, v in out.items()}


def main():
    out = {"published": PUBLISHED, "k_genes_after_variance_filter": KGENES}
    for track in ("oocyte", "granulosa"):
        X = np.load(PROC / f"{track}_X.npy")
        meta = pd.read_csv(PROC / f"{track}_meta.tsv", sep="\t")
        y = meta["order"].to_numpy()
        ids = meta["sample"].to_numpy()
        out[track] = {"n": int(len(y)), "n_genes": int(X.shape[1]),
                      "stage_counts": meta.stage.value_counts().to_dict()}

        # ---- the module structure under the authors' order of operations ----
        V = VarGenes(KGENES).fit(X).transform(X)
        w = Wgcna(k_genes=KGENES).fit(V)
        E = w.transform(V)
        ms = ModuleSelect(3).fit(E, y)
        out[track]["modules_all_samples"] = {
            "n_modules": len(w.sizes_), "sizes": sorted(w.sizes_, reverse=True),
            "eigengene_stage_abs_r": np.round(np.sort(ms.r_)[::-1], 4).tolist(),
            "selected": np.flatnonzero(ms.get_support()).tolist()}
        out[track]["n_selected_all_samples"] = int(ms.get_support().sum())
        out[track]["n_genes_in_selected_modules_all_samples"] = int(sum(
            len(w.modules_[j][0]) for j in np.flatnonzero(ms.get_support())))

        # ---- per-fold stability of the module choice, with no test set involved ----
        jac, same = [], []
        for s in SEEDS:
            for tr, _ in splits(y, "stratified", 5, s):
                vv = VarGenes(KGENES).fit(X[tr])
                Vt = vv.transform(X)
                ww = Wgcna(k_genes=KGENES).fit(Vt[tr])
                Et = ww.transform(Vt)
                mm = ModuleSelect(3).fit(Et[tr], y[tr])
                a = {frozenset(ww.modules_[j][0].tolist())
                     for j in np.flatnonzero(mm.get_support())}
                b = {frozenset(w.modules_[j][0].tolist())
                     for j in np.flatnonzero(ms.get_support())}
                # gene-level overlap of the union of the chosen modules
                ga = set().union(*a) if a else set()
                gb = set().union(*b) if b else set()
                jac.append(len(ga & gb) / max(1, len(ga | gb)))
                same.append(float(np.mean(np.sort(mm.r_)[::-1][:3])))
        out[track]["per_fold_module_choice"] = {
            "gene_jaccard_mean": float(np.mean(jac)), "gene_jaccard_min": float(np.min(jac)),
            "mean_top3_abs_r_in_fold": float(np.mean(same))}

        # ---- the three feature spaces, paper's order (A) and fully corrected (B) ----
        space_runs = {}
        for space in ("selected_eigengenes", "all_eigengenes", "de_panel"):
            st = stages_for(space)
            pipe = Pipe(st, est())
            names = {s.name for s in st if s.leak}

            def one(cond, seed, pipe=pipe, names=names):
                leaky = names if cond == "A" else set()
                r = oof(pipe, X, y, splits(y, "stratified", 5, seed), leaky, seed)
                return {**r, "condition": cond, "seed": seed}

            rs = Parallel(NJOBS)(delayed(one)(c, s) for s in SEEDS for c in ("A", "B"))
            space_runs[space] = rs
            t = record(SID, rs, task="multiclass", dataset=f"{track}_{space}",
                       model="elastic_net_multinomial", ids=ids,
                       suffix=f"_{track}_{space}", append=True)
            p = t.groupby(["condition", "metric"]).value.mean().unstack()
            out[track].setdefault("spaces", {})[space] = {
                "pooled": {c: {m: float(v) for m, v in r.items()} for c, r in p.iterrows()},
                "foldmean_balanced_accuracy": foldmean(rs, "balanced_accuracy")}
            print(track, space, out[track]["spaces"][space]["foldmean_balanced_accuracy"],
                  flush=True)

        # ---- the full decomposition for this track's primary space ----
        primary = "selected_eigengenes" if track == "oocyte" else "de_panel"
        st = stages_for(primary)
        pipe = Pipe(st, est())
        runs = run_conditions(pipe, X, y, "stratified", k=5, seeds=SEEDS, n_jobs=NJOBS)
        tbl = record(SID, runs, task="multiclass", dataset=f"{track}_primary_{primary}",
                     model="elastic_net_multinomial", ids=ids,
                     suffix="" if track == "oocyte" else f"_{track}", append=True)
        piv = tbl.groupby(["condition", "metric"]).value.agg(["mean", "std"])
        out[track]["conditions"] = {
            m: {c: float(piv.loc[(c, m), "mean"])
                for c in tbl.condition.unique() if (c, m) in piv.index}
            for m in tbl.metric.unique()}
        out[track]["conditions_foldmean_balanced_accuracy"] = foldmean(
            runs, "balanced_accuracy")
        print(track, "primary", json.dumps(out[track]["conditions"].get("balanced_accuracy", {})),
              flush=True)

        conds = sorted({r["condition"] for r in runs})
        d = {}
        for c in conds:
            if c != "A":
                pt, lo, hi = paired_ci(runs, "balanced_accuracy", task="multiclass",
                                       a="A", b=c, n=1000, seed=0)
                d[f"A_minus_{c}"] = [float(pt), float(lo), float(hi)]
            if c.startswith("K_"):
                pt, lo, hi = paired_ci(runs, "balanced_accuracy", task="multiclass",
                                       a=c, b="B", n=1000, seed=0)
                d[f"{c}_minus_B"] = [float(pt), float(lo), float(hi)]
        singles = [d[f"A_minus_C_{s.name}"][0] for s in st if s.leak]
        d["interaction"] = float(d["A_minus_B"][0] - sum(singles))
        out[track]["delta"] = d

        # ---- the ranking claim: which space wins under each arm ----
        rank = {}
        for arm in ("A", "B"):
            vals = {sp: out[track]["spaces"][sp]["foldmean_balanced_accuracy"][arm]["mean"]
                    for sp in out[track]["spaces"]}
            rank[arm] = {"values": vals, "best": max(vals, key=vals.get)}
        out[track]["space_ranking"] = rank

    # fold-mean rows appended to the metrics file, because the paper reports the fold mean
    f = ROOT / "results/reproduction" / f"{SID}_metrics.tsv"
    tab = pd.read_csv(f, sep="\t")
    tab = tab[~tab.metric.astype(str).str.endswith("_foldmean")]
    rows = []
    pred = pd.read_csv(ROOT / "results/predictions" / f"{SID}.tsv.gz", sep="\t")
    for (c, s), g in pred.groupby(["condition", "seed"]):
        per = []
        for _, fd in g.groupby("fold"):
            if fd.y.nunique() < 2:
                continue
            sc = np.array([json.loads(v) for v in fd.score])
            per.append(evaluate(fd.y.values, sc, fd.pred.values)["balanced_accuracy"])
        if per:
            rows.append(dict(condition=c, seed=s, metric="balanced_accuracy_foldmean",
                             value=float(np.mean(per))))
    if rows:
        add = pd.DataFrame(rows)
        base = tab[tab.dataset.astype(str).str.startswith("oocyte_primary")].iloc[0]
        for col in ("study_id", "dataset", "model", "task"):
            add[col] = base[col]
        pd.concat([tab, add[tab.columns]], ignore_index=True).to_csv(
            f, sep="\t", index=False, float_format="%.6g")

    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("oocyte",)}, indent=2)[:4000])


if __name__ == "__main__":
    main()
