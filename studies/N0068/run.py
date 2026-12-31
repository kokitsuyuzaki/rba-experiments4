"""N0068 — SMOTE on the whole 918-row table before the 80/20 split, and the causal feature selection with it.

Conditions
  A0      the authors' own evaluation, rerun from their released table and their own split: the six
          published features, train_test_split(test_size=0.2, stratify=y, random_state=123) on the
          1542-row SMOTE+CTGAN table, soft voting ensemble. Synthetic rows are in the test set here.
  A0_s    the same on the released 1016-row SMOTE table (no CTGAN rows)
  A       the paper's order on repeated stratified 80/20 splits of the 918 real patients: SMOTE and the
          causal feature selection both run on all 918 rows before the split. Only real patients are
          scored; synthetic rows that fall in the test part are discarded.
  B       both steps inside the training part
  C_/K_   one step moved at a time (with two steps, C_smote == K_ate and C_ate == K_smote)
  D       a plain logistic regression on all eleven features, fitted inside the training part
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci, run_conditions
from pipeline import CausalATE, IntSmote, cgevc, CGEVC_FEATURES, AUTHOR_ATE, ATE_THRESHOLD

D = Path("/data/rba4/processed/N0068")
SEEDS = list(range(20))
N_JOBS = 3        # other studies are holding workers while this runs
CONTINUOUS_NAMES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

real = pd.read_pickle(D / "real.pkl")
feats = [c for c in real.columns if c != "target"]
X = real[feats].values.astype(float)
y = real["target"].values.astype(int)
ids = np.array([f"r{i:03d}" for i in range(len(y))])
cont = tuple(feats.index(c) for c in CONTINUOUS_NAMES)
assert X.shape == (918, 11) and list(np.bincount(y)) == [410, 508]


def pipe():
    int_cols = tuple(j for j, c in enumerate(feats) if c != "oldpeak")
    return Pipe([Stage("smote", IntSmote(int_cols=int_cols, random_state=42), kind="resample", leak="L5"),
                 Stage("ate", CausalATE(continuous=cont, n_keep=len(CGEVC_FEATURES)), leak="L1")],
                cgevc())


def a0(df, tag):
    """The authors' own split and feature set, on one of their released tables."""
    Xa = df[CGEVC_FEATURES].values; ya = df["target"].values
    Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=123)
    m = cgevc().fit(Xtr, ytr)
    pr = m.predict(Xte); sc = m.predict_proba(Xte)[:, 1]
    print(f"{tag}: n={len(df)} test={len(yte)} accuracy={accuracy_score(yte, pr):.4f} "
          f"precision={precision_score(yte, pr):.4f}", flush=True)
    return dict(index=np.arange(len(yte)), y=yte, score=sc, pred=pr, fold=np.zeros(len(yte), int),
                params=[{}], selected=[None], condition=tag, seed=0,
                accuracy=float(accuracy_score(yte, pr)), precision=float(precision_score(yte, pr)),
                n_test=int(len(yte)))


def baseline(seed):
    tr, te = splits(y, "holdout", 1, seed, test_size=0.2)[0]
    m = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    return dict(index=te, y=y[te], score=m.predict_proba(X[te])[:, 1], pred=m.predict(X[te]),
                fold=np.zeros(len(te), int), params=[{}], selected=[None], condition="D", seed=seed)


if __name__ == "__main__":
    # ---------------- the causal step on the whole real cohort, against the authors' printed values ----
    ca = CausalATE(continuous=cont, n_keep=len(CGEVC_FEATURES)).fit(X, y)
    ate_real = {f: float(v) for f, v in zip(feats, ca.ate_)}
    selected_real = [feats[i] for i in np.argsort(-np.abs(ca.ate_), kind="stable")[: len(CGEVC_FEATURES)]]
    print("ATE on the 918 real rows:", {k: round(v, 4) for k, v in ate_real.items()}, flush=True)
    print("selected on the 918 real rows:", selected_real, flush=True)

    # ---------------- A0 ----------------
    t0 = time.time()
    runs = [a0(pd.read_pickle(D / "ctgan.pkl"), "A0"), a0(pd.read_pickle(D / "smote.pkl"), "A0_s")]
    pub_ate_match = max(abs(AUTHOR_ATE[f] - v) for f, v in
                        zip(feats, CausalATE(continuous=cont).fit(
                            pd.read_pickle(D / "ctgan.pkl")[feats].values.astype(float),
                            pd.read_pickle(D / "ctgan.pkl")["target"].values.astype(float)).ate_))
    print(f"max |ATE - authors' printed ATE| on their own table: {pub_ate_match:.2e}", flush=True)

    # ---------------- A, B and the per-step conditions ----------------
    rc = run_conditions(pipe(), X, y, "holdout", seeds=SEEDS, test_size=0.2, n_jobs=N_JOBS)
    runs += list(rc) + [baseline(s) for s in SEEDS]
    print(f"conditions done in {time.time() - t0:.0f}s", flush=True)

    record("N0068", runs, "binary", dataset="UCI Heart Disease Multi-Region (918 real patients)",
           model="causal-guided ensemble voting classifier", ids=ids)

    conds = sorted({r["condition"] for r in rc}) + ["D"]
    per = {}
    for c in conds + ["A0", "A0_s"]:
        rs = [r for r in runs if r["condition"] == c]
        ev = [evaluate(r["y"], r["score"], r["pred"]) for r in rs]
        per[c] = {m: float(np.mean([e[m] for e in ev])) for m in ("accuracy", "auroc", "f1", "precision",
                                                                  "balanced_accuracy", "mcc")}
        per[c]["n_evaluated"] = int(np.mean([len(r["y"]) for r in rs]))
        sel = [s for r in rs for s in r["selected"] if s is not None]
        if sel:
            per[c]["features_selected_median"] = float(np.median([len(s) for s in sel]))
            per[c]["feature_frequency"] = {feats[j]: float(np.mean([j in set(s) for s in sel]))
                                           for j in range(len(feats))}
    out = dict(
        n_real=int(len(y)), n_positive=int(y.sum()), n_features=int(X.shape[1]),
        published=dict(cgevc_accuracy=0.89, exang_ate=0.36, st_slope_ate=0.33),
        authors_notebook_output=dict(accuracy=0.8867, precision=0.886, n_test=309,
                                     source="08_causal_voting_cgevc.ipynb cell 23 stored output"),
        A0_table="combined_statslogExcluded_SMOTE_GenderBalancedWithCTGAN.csv (1542 rows, 624 synthetic)",
        ate_authors_table_max_abs_diff=float(pub_ate_match),
        ate_on_918_real_rows=ate_real, selected_on_918_real_rows=selected_real,
        ate_threshold_note=("the paper states |ATE| >= 0.1 but the authors kept oldpeak at 0.0926; the "
                            "rule used here is the six largest |ATE|, which reproduces their feature set"),
        per_condition=per, seeds=SEEDS,
        delta_A_minus_B=dict(
            accuracy=per["A"]["accuracy"] - per["B"]["accuracy"],
            auroc=per["A"]["auroc"] - per["B"]["auroc"]),
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc", "f1")},
        interaction_accuracy=float((per["A"]["accuracy"] - per["B"]["accuracy"])
                                   - sum(per["A"]["accuracy"] - per[f"C_{s}"]["accuracy"]
                                         for s in ("smote", "ate"))))
    (ROOT / "studies/N0068/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
