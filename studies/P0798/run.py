"""P0798: reproduce the PARP1pred cross-validation MCC and move the variance filter and the over-sampler
inside the folds.

Conditions (scripts/rba4/core.run_conditions):
  A0  the released code exactly: variance filter on all 2018 compounds, random 80/20 split (random_state=42),
      RandomOverSampler on the internal set, then 5-fold cross_validate on the *oversampled* rows -- so the
      duplicated inactive compounds are themselves scored. Reported separately (synthetic rows evaluated).
  A   the same order of operations, but only the 1614 real internal compounds are scored, with the outer folds
      that condition B also uses.
  B   both steps fitted inside each outer training set.
  C_* / K_*  one step moved at a time.

Two feature matrices:
  deposited  the authors' own post-variance-filter matrix (2018 x 409 PubChem bits); the variance stage is
             re-fitted within those 409 columns, so its C/K conditions see only part of the step.
  recomputed the 881-bit PaDEL PubChem fingerprint recomputed here, which *is* the input to the variance
             filter but does not reproduce the deposited values cell for cell (see prepare_check.json).
"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef, accuracy_score, recall_score
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.metrics import make_scorer
from imblearn.over_sampling import RandomOverSampler
from joblib import Parallel, delayed
from rba4 import Pipe, Stage, Oversample, run_conditions, splits, evaluate, record, paired_ci, summarise
from pipeline import VarThresh

D = Path("/data/rba4/processed/P0798")
SEEDS = range(20)
K = 5

y_all = pd.read_pickle(D / "labels.pkl")
internal = np.load(D / "internal.npy")
FP_raw = pd.read_pickle(D / "pubchem_fp.pkl")                      # 2018 x 881, recomputed
FP_dep = pd.read_pickle(D / "pubchem_fp_deposited_filtered.pkl")   # 2018 x 409, authors' own

y = y_all.values[internal]
ids = np.asarray(y_all.index)[internal]


def pipe():
    return Pipe([Stage("var", VarThresh(0.01), leak="L2"),
                 Stage("over", Oversample(RandomOverSampler(sampling_strategy="not majority")),
                       kind="resample", leak="L5")],
                RandomForestClassifier(random_state=42))


# --------------------------------------------------------------- A0: the released code, verbatim
def a0(Xfull, reps=10):
    """VarianceThreshold on all 2018 rows -> random 80/20 -> oversample -> 5-fold cross_validate (shuffle=False).

    The released RandomOverSampler is left unseeded, so this is repeated with random_state 0..reps-1."""
    X2 = VarThresh(0.01).fit(Xfull.values).transform(Xfull.values)
    Xtr, Xte, ytr, yte = train_test_split(X2, y_all.values, test_size=0.2, random_state=42)
    sc = {"Ac": "accuracy", "Sn": make_scorer(recall_score),
          "Sp": make_scorer(recall_score, pos_label=0), "MCC": make_scorer(matthews_corrcoef)}
    rows = []
    for s in range(reps):
        Xr, yr = RandomOverSampler(sampling_strategy="not majority", random_state=s).fit_resample(Xtr, ytr)
        cv = cross_validate(RandomForestClassifier(random_state=42), Xr, yr, cv=5, scoring=sc)
        m = RandomForestClassifier(random_state=42).fit(Xr, yr)
        rows.append(dict(MCC_cv=float(cv["test_MCC"].mean()), Ac_cv=float(cv["test_Ac"].mean()),
                         Sn_cv=float(cv["test_Sn"].mean()), Sp_cv=float(cv["test_Sp"].mean()),
                         MCC_train=float(matthews_corrcoef(yr, m.predict(Xr))),
                         MCC_test=float(matthews_corrcoef(yte, m.predict(Xte))),
                         Ac_test=float(accuracy_score(yte, m.predict(Xte))), n_oversampled_rows=int(len(yr))))
    t = pd.DataFrame(rows)
    return dict(n_features_after_variance_filter=int(X2.shape[1]), reps=reps,
                mean={c: float(t[c].mean()) for c in t}, min={c: float(t[c].min()) for c in t},
                max={c: float(t[c].max()) for c in t})


out = {"A0_deposited_features": a0(FP_dep), "A0_recomputed_features": a0(FP_raw)}
print("A0:", json.dumps(out, indent=1))

# --------------------------------------------------------------- A / B / C / K on the real internal compounds
MATS = {"deposited_409bit": FP_dep.values[internal].astype(float),
        "recomputed_881bit": FP_raw.values[internal].astype(float)}
MODEL = {"deposited_409bit": "RandomForestClassifier(random_state=42) on the deposited PubChem matrix",
         "recomputed_881bit": "RandomForestClassifier(random_state=42) on recomputed PubChem fingerprints"}
CKPT = Path("/data/rba4/tmp/P0798_runs"); CKPT.mkdir(parents=True, exist_ok=True)
all_runs = {}
for tag, X in MATS.items():
    f = CKPT / f"{tag}_{len(SEEDS)}seeds.pkl"
    if f.exists():
        runs = pickle.loads(f.read_bytes())
    else:
        runs = run_conditions(pipe(), X, y, "stratified", k=K, seeds=SEEDS, n_jobs=16)
        f.write_bytes(pickle.dumps(runs))
    all_runs[tag] = runs
    record("P0798", runs, "binary", dataset=tag, model=MODEL[tag],
           ids=ids, suffix="" if tag.startswith("deposited") else "_recomputed", append=True)
    print(tag, "done")

# --------------------------------------------------------------- summaries
res = {"published": {
           "MCC_cv": 0.963413, "MCC_train": 0.999271, "MCC_test": 0.744226,
           "source": "Model_evaluation.zip results/oversampling_results.csv, PubChem x RandomForestClassifier",
           "abstract_claim": "Matthews correlation coefficient > 0.7",
           "text_values": "MCC values for PubChem in the training, cross-validation, and test sets of 1, 0.96, and 0.74"},
       "A0": out, "n_internal": int(len(y)), "n_active": int(y.sum()), "k": K, "n_seeds": len(SEEDS)}

for tag, runs in all_runs.items():
    t = summarise(runs, "binary")
    piv = t[t.metric.isin(["mcc", "accuracy", "auroc", "sensitivity", "specificity", "balanced_accuracy"])] \
            .groupby(["condition", "metric"]).value.mean().unstack()
    # fold-mean MCC as well, because the paper averages the five folds
    fm = {}
    for r in runs:
        v = [matthews_corrcoef(r["y"][r["fold"] == f], r["pred"][r["fold"] == f]) for f in np.unique(r["fold"])]
        fm.setdefault(r["condition"], []).append(float(np.mean(v)))
    conds = sorted(piv.index)
    # paired bootstrap (analysis_plan.md section 6: sample-level, 1000 resamples); the calls are independent
    jobs = [("ci", f"{m}_A_vs_B", "A", m) for m in ("mcc", "accuracy", "auroc")] + \
           [("ci_vs_B", f"{c}_vs_B_mcc", c, "mcc") for c in conds if c != "B"]
    vals = Parallel(8)(delayed(paired_ci)(runs, m, "binary", a, "B") for _, _, a, m in jobs)
    res[tag] = dict(
        pooled={c: {m: float(piv.loc[c, m]) for m in piv.columns} for c in conds},
        fold_mean_mcc={c: float(np.mean(v)) for c, v in fm.items()},
        n_features_kept_per_fold={c: None for c in []},
        ci={k: list(map(float, v)) for (g, k, _, _), v in zip(jobs, vals) if g == "ci"},
        ci_vs_B={k: list(map(float, v)) for (g, k, _, _), v in zip(jobs, vals) if g == "ci_vs_B"},
    )
    # how many features each condition keeps, and how unstable the kept set is between folds
    sel = {}
    for r in runs:
        s = [x for x in r["selected"] if x is not None]
        if s: sel.setdefault(r["condition"], []).extend(len(x) for x in s)
    res[tag]["n_features_kept_per_fold"] = {c: [int(np.min(v)), int(np.median(v)), int(np.max(v))] for c, v in sel.items()}

(Path(__file__).parent / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items()}, indent=1))
