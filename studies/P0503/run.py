"""P0503: reproduce the paper's cross-validated RMSE/R2 and move its fitted steps inside the folds.

usage: PYTHONPATH=scripts python studies/P0503/run.py {a0|main|tuning|spatial|report}

Conditions (docs/analysis_plan.md section 2)
  A0        the released notebook exactly: RandomizedSearchCV(n_iter=40) on all 3141 counties, then RFE to 15
            features on all counties, then cross_val_score with the same KFold(5, shuffle, random_state=42).
  A         the paper's order of operations, with the published hyperparameters fixed: median imputation and
            RFE fitted on all rows, cross-validated on the folds shared with B.
  B         imputation and RFE refitted on the outer training rows of every fold.
  D         no feature selection at all (all 138 candidate predictors), same model and folds.
  A_tune    A plus hyperparameter selection by the reporting cross-validation (the notebook's `search.fit(X, y)`
            uses the same KFold object that is later used to report performance).
  C_tuning  A_tune with only the hyperparameter selection moved into an inner cross-validation of each outer
            training set; isolates the hyperparameter-selection path (L6) from the selection path (L1).
  A_state / B_state  A and B with folds that keep every county of a state together; recorded separately from the
            preprocessing leak, as the plan requires for spatial dependence.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, splits, oof, run_conditions, evaluate, record, paired_ci, save_predictions
from pipeline import BEST, Median, RFEXGB, XGBCfg, xgb, sample_space

D = Path("/data/rba4/processed/P0503")
OUT = Path(__file__).parent
SEEDS_MAIN = range(20)
SEEDS_TUNE = range(5)
SEEDS_SPATIAL = range(5)
N_CAND = 12          # reduced search budget, identical in A_tune and C_tuning (see notes.md)
INNER_K = 3
NJOBS = 8            # the workstation is shared; each XGBoost fit uses one thread
CKPT = D / "runs"    # one pickle per (condition, seed), so an interrupted run resumes instead of restarting


def load():
    d = pd.read_pickle(D / "county.pkl")
    y = d["AD_PREV_MEAN"].to_numpy(float)
    feats = [c for c in d.columns if c not in ("AD_PREV_MEAN", "Counties", "stfips", "State")]
    X = d[feats].to_numpy(float)
    return d, X, y, np.array(feats)


def fold_mean(r, feats=None):
    """RMSE and R2 averaged over folds, the way the paper reports them (mean +/- sd across the 5 folds)."""
    rm, r2 = [], []
    for f in np.unique(r["fold"]):
        m = r["fold"] == f
        e = r["pred"][m] - r["y"][m]
        rm.append(float(np.sqrt(np.mean(e ** 2))))
        r2.append(float(1 - np.sum(e ** 2) / np.sum((r["y"][m] - r["y"][m].mean()) ** 2)))
    return dict(rmse_fold_mean=float(np.mean(rm)), rmse_fold_sd=float(np.std(rm)),
                r2_fold_mean=float(np.mean(r2)), r2_fold_sd=float(np.std(r2)))


def run_jobs(jobs, fn):
    """Run (condition, seed) jobs in parallel, caching each result so a killed worker costs one job, not all."""
    from joblib import Parallel, delayed
    CKPT.mkdir(parents=True, exist_ok=True)
    def one(key, *a):
        f = CKPT / (key + ".pkl")
        if f.exists():
            return pd.read_pickle(f)
        r = fn(*a)
        pd.to_pickle(r, f)
        return r
    return list(Parallel(NJOBS)(delayed(one)(*j) for j in jobs))


# ----------------------------------------------------------------------------------------------- A0
def step_a0():
    from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
    d, X, y, feats = load()
    Xdf = pd.DataFrame(X, columns=feats)
    cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
    from pipeline import SPACE
    t0 = time.time()
    search = RandomizedSearchCV(estimator=xgb(random_state=42, n_jobs=1).set_params(**{}),
                                param_distributions=SPACE, n_iter=40,
                                scoring="neg_root_mean_squared_error", cv=cv5, random_state=42,
                                n_jobs=NJOBS, verbose=0)
    search.fit(Xdf, y)
    best = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
            for k, v in search.best_params_.items()}
    sel = RFEXGB(params=best, random_state=42).fit(X, y)
    chosen = feats[sel.get_support()].tolist()
    rmse = -cross_val_score(xgb(best, 42, 1), Xdf[chosen], y, scoring="neg_root_mean_squared_error",
                            cv=cv5, n_jobs=NJOBS)
    r2 = cross_val_score(xgb(best, 42, 1), Xdf[chosen], y, scoring="r2", cv=cv5, n_jobs=NJOBS)
    # the same evaluation with the hyperparameters the paper prints, rather than the ones the search returns
    sel_p = RFEXGB(params=BEST, random_state=42).fit(X, y)
    chosen_p = feats[sel_p.get_support()].tolist()
    rmse_p = -cross_val_score(xgb(BEST, 42, 1), Xdf[chosen_p], y, scoring="neg_root_mean_squared_error",
                              cv=cv5, n_jobs=NJOBS)
    r2_p = cross_val_score(xgb(BEST, 42, 1), Xdf[chosen_p], y, scoring="r2", cv=cv5, n_jobs=NJOBS)
    rmse_all = -cross_val_score(xgb(best, 42, 1), Xdf, y, scoring="neg_root_mean_squared_error",
                                cv=cv5, n_jobs=NJOBS)
    r2_all = cross_val_score(xgb(best, 42, 1), Xdf, y, scoring="r2", cv=cv5, n_jobs=NJOBS)
    out = dict(seconds=round(time.time() - t0, 1), n=len(y), p=X.shape[1],
               search_best_score_rmse=float(-search.best_score_),
               rmse_mean_all_138_features=float(rmse_all.mean()), rmse_sd_all_138_features=float(rmse_all.std()),
               r2_mean_all_138_features=float(r2_all.mean()), r2_sd_all_138_features=float(r2_all.std()),
               search_best_params=best, published_params=BEST,
               selected_15_search=chosen, selected_15_published_params=chosen_p,
               rmse_mean=float(rmse.mean()), rmse_sd=float(rmse.std()),
               r2_mean=float(r2.mean()), r2_sd=float(r2.std()),
               rmse_mean_published_params=float(rmse_p.mean()), rmse_sd_published_params=float(rmse_p.std()),
               r2_mean_published_params=float(r2_p.mean()), r2_sd_published_params=float(r2_p.std()),
               published=dict(rmse="0.89 +/- 0.04", r2="0.62 +/- 0.03", n_counties=3142))
    (OUT / "results_a0.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------- A / B / D
def main_pipe(leak_impute=""):
    # The imputation stage is kept in the pipeline but is not a leakage *path* here: the EPA file this analysis
    # starts from contains no missing and no infinite cell (asserted in check_impute), so `Median` is the
    # identity map whatever rows it is fitted on, and condition C_impute would equal A exactly.
    return Pipe([Stage("impute", Median(), leak=leak_impute),
                 Stage("rfe", RFEXGB(params=BEST), leak="L1")], xgb())


def check_impute(X):
    bad = int((~np.isfinite(np.asarray(X, float))).sum())
    assert bad == 0, f"{bad} non-finite cells: the imputation stage is no longer a no-op"
    return bad


def step_main():
    d, X, y, feats = load()
    check_impute(X)
    t0 = time.time()
    flat = Pipe([Stage("impute", Median(), leak="")], xgb())            # D: no feature selection
    PIPES = {"A": (main_pipe(), {"rfe"}), "B": (main_pipe(), set()), "D": (flat, set())}
    def one(name, s):
        p, leaky = PIPES[name]
        r = oof(p, X, y, splits(y, "kfold", 5, s), leaky, s, nested=False, n_jobs=1)
        r.update(condition=name, seed=s); return r
    jobs = [(f"main_{name}_{s}", name, s) for s in SEEDS_MAIN for name in PIPES]
    runs = run_jobs(jobs, one)
    save(runs, "main", "XGBoost (published hyperparameters)", d, t0, feats, X, y)


# --------------------------------------------------------------------------------------- tuning (L6)
def step_tuning():
    d, X, y, feats = load()
    cands = sample_space(N_CAND, seed=42)
    t0 = time.time()
    p = Pipe([Stage("impute", Median(), leak=""), Stage("rfe", RFEXGB(params=BEST), leak="L1")],
             XGBCfg(), grid={"est__cfg": cands},
             scorer=lambda yt, s: -float(np.sqrt(np.mean((np.asarray(s) - yt) ** 2))), inner=INNER_K)
    jobs = [(f"tune_{name}_{s}", name, leaky, nested, s) for s in SEEDS_TUNE
            for name, leaky, nested in (("A_tune", {"rfe", "tuning"}, False),
                                        ("C_tuning", {"rfe"}, True))]
    def one(name, leaky, nested, s):
        r = oof(p, X, y, splits(y, "kfold", 5, s), leaky, s, nested=nested, n_jobs=1)
        r.update(condition=name, seed=s); return r
    runs = run_jobs(jobs, one)
    save(runs, "tuning", f"XGBoost ({N_CAND}-candidate search)", d, t0, feats, X, y, a="A_tune", b="C_tuning")


# -------------------------------------------------------------------------------- spatial dependence
def step_spatial():
    d, X, y, feats = load()
    g = d.State.to_numpy()
    t0 = time.time()
    jobs = [(f"spatial_{name}_{s}", name, leaky, s) for s in SEEDS_SPATIAL
            for name, leaky in (("A_state", {"rfe"}), ("B_state", set()))]
    def one(name, leaky, s):
        r = oof(main_pipe(), X, y, splits(y, "group", 5, s, groups=g), leaky, s, nested=False, n_jobs=1)
        r.update(condition=name, seed=s); return r
    runs = run_jobs(jobs, one)
    save(runs, "spatial", "XGBoost, folds grouped by state", d, t0, feats, X, y, a="A_state", b="B_state")


# ------------------------------------------------------------------------------------------- common
def save(runs, tag, model, d, t0, feats, X, y, a="A", b="B"):
    record("P0503", runs, task="regression", dataset="EQI 2006-2010 + Dhana 2023 county AD prevalence",
           model=model, ids=d.Counties.to_numpy(), suffix="" if tag == "main" else "_" + tag, append=True)
    conds = sorted({r["condition"] for r in runs})
    out = {"seconds": round(time.time() - t0, 1), "n": len(y), "p": X.shape[1], "conditions": conds,
           "seeds": sorted({int(r["seed"]) for r in runs}),
           "pooled": {c: {k: float(v) for k, v in
                          evaluate(np.concatenate([r["y"] for r in runs if r["condition"] == c]),
                                   None,
                                   np.concatenate([r["pred"] for r in runs if r["condition"] == c]),
                                   "regression").items()} for c in conds},
           "per_condition_mean": {c: {m: float(np.mean([evaluate(r["y"], None, r["pred"], "regression")[m]
                                                        for r in runs if r["condition"] == c]))
                                      for m in ("rmse", "r2", "mae", "pearson")} for c in conds},
           "fold_mean": {c: {k: float(np.mean([fold_mean(r)[k] for r in runs if r["condition"] == c]))
                             for k in ("rmse_fold_mean", "rmse_fold_sd", "r2_fold_mean", "r2_fold_sd")}
                         for c in conds},
           "ci": {m: list(map(float, paired_ci(runs, m, task="regression", a=a, b=b)))
                  for m in ("rmse", "r2")}}
    for c in conds:
        if c in ("A", "B", "C_rfe", "K_rfe", "A_state", "B_state", "A_tune", "C_tuning") and c != a:
            try:
                out["ci_vs_" + a + "__" + c] = {m: list(map(float, paired_ci(runs, m, task="regression",
                                                                            a=a, b=c)))
                                                for m in ("rmse", "r2")}
            except Exception as e:
                out["ci_vs_" + a + "__" + c] = str(e)
    sel = {c: [feats[s].tolist() for r in runs if r["condition"] == c for s in r["selected"] if s is not None]
           for c in conds}
    out["selection"] = {c: selection_summary(v) for c, v in sel.items() if v}
    if any(r["params"] and r["params"][0] for r in runs):
        out["params"] = {c: [r["params"][0] for r in runs if r["condition"] == c][:3] for c in conds}
    (OUT / f"results_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "selection"}, indent=1))
    print("selection:", json.dumps(out["selection"], indent=1)[:2000])


def selection_summary(sets):
    from collections import Counter
    c = Counter(f for s in sets for f in s)
    jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for i, a in enumerate(sets) for b in sets[i + 1:]]
    return dict(n_sets=len(sets), n_per_set=int(np.median([len(s) for s in sets])),
                mean_jaccard=float(np.mean(jac)) if jac else 1.0,
                most_common=[[f, n] for f, n in c.most_common(20)])


GROUPS = {"main": ("XGBoost (published hyperparameters)", "A", "B"),
          "tuning": (f"XGBoost ({N_CAND}-candidate search)", "A_tune", "C_tuning"),
          "spatial": ("XGBoost, folds grouped by state", "A_state", "B_state")}


def step_resave():
    """Rebuild every group's rows from the cached per-job results, so that the three groups cannot clobber
    each other's rows in the shared metrics file when they finish at the same time."""
    d, X, y, feats = load()
    for tag, (model, a, b) in GROUPS.items():
        runs = [pd.read_pickle(f) for f in sorted(CKPT.glob(f"{tag}_*.pkl"))]
        if not runs:
            print("no cached runs for", tag); continue
        # keep only the repetitions that every condition of the group finished, so that A and B are paired
        by_cond = {}
        for r in runs: by_cond.setdefault(r["condition"], set()).add(int(r["seed"]))
        keep = set.intersection(*by_cond.values())
        runs = [r for r in runs if int(r["seed"]) in keep]
        print(tag, "conditions", {c: len(s) for c, s in by_cond.items()}, "-> paired seeds", sorted(keep))
        if not runs or not {a, b} <= set(by_cond):
            print("  not enough cached runs for", tag); continue
        save(runs, tag, model, d, time.time(), feats, X, y, a=a, b=b)


def step_report():
    parts = {t: json.loads((OUT / f"results_{t}.json").read_text())
             for t in ("a0", "main", "tuning", "spatial") if (OUT / f"results_{t}.json").exists()}
    (OUT / "results.json").write_text(json.dumps(parts, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("selection", "params")}
                      for k, v in parts.items()}, indent=1))


if __name__ == "__main__":
    {"a0": step_a0, "main": step_main, "tuning": step_tuning, "spatial": step_spatial,
     "resave": step_resave, "report": step_report}[sys.argv[1]]()
