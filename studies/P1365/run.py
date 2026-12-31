"""P1365: reproduce the PKSmart human-VDss nested cross-validation and move the feature selection and the
standardisation inside the folds.

Conditions (direct `rba4.oof` calls, as in studies/P1291/run.py):
  A0  the authors' own selected-feature list (features_mfp_mordred_columns_human.txt from Zenodo) with the
      standardisation fitted on all rows, i.e. nothing is re-derived here -- the closest run to the published
      pipeline.
  A   the same order of operations with the selection reproduced from the full Mordred/Morgan matrix and
      fitted on all rows; same outer folds, seeds, grid and model as B.
  B   both steps fitted inside each outer training set.
  C_select   only the selection moved into the fold (identical to K_scale: with two leaking stages the C of
             one is the K of the other).
  C_scale    only the standardisation moved into the fold (identical to K_select).

  B_noanimal the leak-free pipeline without the nine predicted-animal-PK columns at all.

The nine predicted-animal-PK columns are the authors' released predictions and are identical in conditions
A0..B; the animal models behind them were fitted on all 371 animal compounds, 300 of which are also in the
human dataset (L3). Refitting those nine models inside every human fold is out of budget, so that path is
bracketed rather than corrected: B keeps the columns as the authors produced them, B_noanimal drops them, and
an honest animal step must lie between the two. results.json also splits every condition by whether the
compound is one of the 299 that the animal models were trained on.

Outer CV: KFold(5, shuffle=True, random_state=i) for i in 42..46, which is the paper's own scheme
(5-times-repeated fivefold, 25 test folds). Inner CV: KFold(4, shuffle=True, random_state=i) with the
paper's RandomForestRegressor grid.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci, summarise
from pipeline import Select, Scale

D = Path("/data/rba4/processed/P1365")
ZEN = Path("/data/rba4/raw/P1365/zenodo/PKSmart_local_implementation/data")
ENDPOINT = "human_VDss_L_kg"          # analysis_plan.md section 5: the first task with a value in the abstract
# The paper repeats its fivefold cross-validation 5 times with random_state 42..46. Three of those repeats
# are used here (15 of the 25 test folds): one condition at one seed is 2165 Random Forest fits of the
# paper's 108-configuration grid, and five conditions at five seeds does not fit the runtime budget on this
# shared machine. Recorded as a deviation from analysis_plan.md section 6.
SEEDS = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["42", "43", "44"])]
K = 5
N_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 15

GRID = {"est__n_estimators": [100, 200, 300], "est__max_features": ["sqrt", "log2"],
        "est__min_samples_split": [2, 4, 8], "est__max_depth": [5, 10, 15], "est__bootstrap": [True, False]}

raw = pd.read_pickle(D / "human_raw_features.pkl")        # Mordred (after dropna of all-NaN columns) | Mfp0..2047
anm = pd.read_pickle(D / "human_animal_pred.pkl")         # 9 predicted animal PK columns
Y = pd.read_pickle(D / "human_y.pkl")

n_mordred = int(sum(not c.startswith("Mfp") for c in raw.columns))
keep = Y[ENDPOINT].notna().values
X = np.hstack([raw.values[keep], anm.values[keep]]).astype(float)
y = Y[ENDPOINT].values[keep]
ids = np.asarray(Y.index)[keep]
cols = np.concatenate([raw.columns.to_numpy(), anm.columns.to_numpy()])
print(f"{ENDPOINT}: {X.shape[0]} compounds, {X.shape[1]} raw columns ({n_mordred} Mordred, "
      f"{X.shape[1] - n_mordred - 9} Morgan, 9 animal)")


def pipe(sel=None, n_pass=9):
    """sel: a fixed boolean mask to use instead of re-deriving the selection (condition A0)."""
    s = Select(n_mordred, n_pass) if sel is None else Fixed(sel)
    return Pipe([Stage("select", s, leak="L2"), Stage("scale", Scale(), leak="L2")],
                RandomForestRegressor(n_jobs=1), grid=GRID,
                scorer=lambda t, s_: r2_score(t, s_),
                inner=lambda yy, sd: splits(yy, "kfold", 4, sd))


from sklearn.base import BaseEstimator, TransformerMixin


class Fixed(BaseEstimator, TransformerMixin):
    """The authors' released column list, taken as given (condition A0)."""
    def __init__(self, mask): self.mask = mask
    def fit(self, X, y=None): self.mask_ = np.asarray(self.mask, bool); return self
    def get_support(self): return self.mask_
    def transform(self, X): return np.asarray(X, float)[:, self.mask_]


released = (ZEN / "features_mfp_mordred_columns_human.txt").read_text().split("\n")[:-1]
rel_mask = np.isin(cols, released + list(anm.columns))
assert rel_mask.sum() == len(released) + 9, (rel_mask.sum(), len(released))

# The nine animal columns cannot be refitted inside a human fold within the budget (nine Random Forests and
# their own grids per fold), so the L3 path is bracketed instead: B keeps the authors' animal predictions as
# they are, B_noanimal drops the nine columns altogether. An honest animal step must lie between the two.
X_noanimal = X[:, :-9]

CONDS = {
    "A0":         (pipe(rel_mask), ("select", "scale"), X),
    "A":          (pipe(),         ("select", "scale"), X),
    "C_select":   (pipe(),         ("scale",),          X),   # == K_scale
    "C_scale":    (pipe(),         ("select",),         X),   # == K_select
    "B":          (pipe(),         (),                  X),
    "B_noanimal": (pipe(n_pass=0), (),                  X_noanimal),
}

from joblib import Parallel, delayed
import pickle

CKPT = Path("/data/rba4/tmp/P1365_runs"); CKPT.mkdir(parents=True, exist_ok=True)


def job(name, seed):
    """One condition at one outer seed. Checkpointed, so a run can be extended with more seeds."""
    f = CKPT / f"{ENDPOINT}_{name}_{seed}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    p, leaky, Xc = CONDS[name]
    t0 = time.time()
    r = oof(p, Xc, y, splits(y, "kfold", K, seed), leaky, seed=seed, nested=True, n_jobs=1)
    r.update(condition=name, seed=seed, seconds=round(time.time() - t0, 1))
    f.write_bytes(pickle.dumps(r))
    return r


t_all = time.time()
runs = Parallel(N_JOBS, verbose=10)(delayed(job)(c, s) for c in CONDS for s in SEEDS)
timing = {c: round(sum(r["seconds"] for r in runs if r["condition"] == c), 1) for c in CONDS}
timing["_wall_total"] = round(time.time() - t_all, 1)
for name in CONDS:
    sub = [r for r in runs if r["condition"] == name]
    print(name, "pooled R2", round(float(np.mean([evaluate(r["y"], r["score"], r["pred"], "regression")["r2"]
                                                  for r in sub])), 4), f"({timing[name]}s cpu)")

record("P1365", runs, "regression", dataset=f"PKSmart human PK ({ENDPOINT})",
       model="RandomForestRegressor, nested 5x5 CV, paper's grid", ids=ids)

# ---------------------------------------------------------------- per-fold statistics, the paper's own view
def fold_stats(r):
    out = []
    for f in np.unique(r["fold"]):
        m = r["fold"] == f
        t, p_ = r["y"][m], r["pred"][m]
        fe = np.abs(np.log10(10 ** p_ / 10 ** t))
        out.append(dict(r2=r2_score(t, p_), rmse=float(np.sqrt(mean_squared_error(t, p_))),
                        gmfe=float(10 ** fe.mean()),
                        twofold=float(100 * np.mean((10 ** np.abs(p_ - t)) <= 2)),
                        threefold=float(100 * np.mean((10 ** np.abs(p_ - t)) <= 3)),
                        fivefold=float(100 * np.mean((10 ** np.abs(p_ - t)) <= 5)),
                        bias=float(np.median(10 ** p_ - 10 ** t))))
    return out


per_fold = {}
for c in CONDS:
    rows = [d for r in runs if r["condition"] == c for d in fold_stats(r)]
    t = pd.DataFrame(rows)
    per_fold[c] = {"n_test_folds": len(t), **{f"median_{k}": float(t[k].median()) for k in t.columns},
                   **{f"mean_{k}": float(t[k].mean()) for k in t.columns}}

# ------------------------------------------------- does the gain sit on the compounds the animal models saw?
# 300 of the 1283 human compounds (299 of the 1249 with a VDss value) are also in the 371-compound animal
# dataset, matched on the released standardised SMILES, so their "predicted" animal PK is a near-memorised
# measurement. If the animal features work by that route, the advantage should sit on those compounds.
in_animal = np.isin(ids, pd.read_csv("/data/rba4/raw/P1365/Animal_PK_data.csv").smiles_r.astype(str)
                    .str.strip().unique())
print(f"{int(in_animal.sum())} of {len(ids)} compounds are also in the animal training set")
by_overlap = {}
for c in CONDS:
    sub = [r for r in runs if r["condition"] == c]
    for label, m in (("in_animal_set", in_animal), ("not_in_animal_set", ~in_animal)):
        # r["y"] and r["pred"] come back in out-of-fold order, so the mask has to be read through r["index"]
        t = np.concatenate([r["y"][m[r["index"]]] for r in sub])
        p_ = np.concatenate([r["pred"][m[r["index"]]] for r in sub])
        by_overlap.setdefault(c, {})[label] = dict(
            n=int(m.sum()), r2=float(r2_score(t, p_)),
            rmse=float(np.sqrt(mean_squared_error(t, p_))))

pooled = summarise(runs, "regression").groupby(["condition", "metric"]).value.mean().unstack()
sel_n = {}
for r in runs:
    s = [x for x in r["selected"] if x is not None]
    if s: sel_n.setdefault(r["condition"], []).extend(len(x) for x in s)

res = dict(
    endpoint=ENDPOINT, n_compounds=int(len(y)), n_raw_columns=int(X.shape[1]), n_mordred_raw=n_mordred,
    seeds=SEEDS, k=K, grid_size=int(np.prod([len(v) for v in GRID.values()])), runtime_seconds=timing,
    published=dict(
        median_R2_nested_cv=0.53, median_RMSE_nested_cv=0.43, median_GMFE_nested_cv=2.13,
        median_twofold_pct=58.0, external_R2=0.39,
        source="Table 2, 'Volume of distribution (VDss) / Median from Repeated Nested-Cross-validation'",
        abstract="human VDss and CL predictions achieved external R2 values of 0.39 and 0.46"),
    per_fold_median=per_fold,
    pooled_oof={c: {m: float(pooled.loc[c, m]) for m in pooled.columns} for c in pooled.index},
    n_features_kept={c: [int(np.min(v)), int(np.median(v)), int(np.max(v))] for c, v in sel_n.items()},
    hyperparameters={c: pd.Series([json.dumps(p) for r in runs if r["condition"] == c for p in r["params"]])
                        .value_counts().head(5).to_dict() for c in CONDS},
    by_animal_overlap=by_overlap,
    ci_A_vs_B={m: list(map(float, paired_ci(runs, m, "regression"))) for m in ("r2", "rmse", "pearson")},
    ci_vs_B={f"{c}_vs_B_r2": list(map(float, paired_ci(runs, "r2", "regression", a=c, b="B")))
             for c in CONDS if c != "B"},
    note="C_select is the same leaky set as K_scale and C_scale the same as K_select, because exactly two "
         "stages leak; the K conditions are therefore not run separately.",
)
(Path(__file__).parent / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "hyperparameters"}, indent=1))
