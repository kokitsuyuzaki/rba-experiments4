"""N0006: reproduce the GSE156063 diagnostic classifier (Table 3, AUC 0.984) and move SMOTE and the binning
inside the folds.

Conditions: A = the paper's order (SMOTE and the equal-width binning on all 234 samples, then 5-fold CV);
B = both inside the outer training part; C_smote / C_bin and K_smote / K_bin per step. No A0: no code was
released and the Weka runs cannot be rerun, but the matrix is the authors' own processed file.

Sensitivity run: the same conditions with the 33 descriptors that no GSE156063 experiment contributed, which
bounds any contribution of the L1 path that the triage record suspected (prepare.py shows that the union of the
six other fingerprint sets is already all 52 genes, so the suspected path is empty).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, run_conditions, record, paired_ci, summarise
from rba4.steps import Oversample
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from pipeline import EqualWidthBin

D = Path("/data/rba4/processed/N0006")
X_all = pd.read_pickle(D / "descriptors.pkl")                 # 234 samples x 52 descriptor genes (VST)
lab = pd.read_csv(D / "labels.tsv", sep="\t"); y = lab.y.values; ids = lab["sample"].values
desc = pd.read_csv(D / "descriptors.tsv", sep="\t")
fsets = json.load(open(D / "fingerprint_sets.json"))
TASK, DATASET, METRIC = "binary", "GSE156063", "auroc"

# Weka's RandomForest: 100 trees, unlimited depth, numFeatures = int(log2(#attributes)) + 1
MTRY = int(np.log2(X_all.shape[1] + 1)) + 1


def pipe():
    return Pipe([Stage("smote", Oversample(SMOTE(k_neighbors=5)), kind="resample", leak="L5"),
                 Stage("bin", EqualWidthBin(3), leak="L2")],
                RandomForestClassifier(n_estimators=100, max_features=MTRY, random_state=0))


def run_set(cols, model, suffix, append):
    X = X_all[cols].values.astype(float)
    r = run_conditions(pipe(), X, y, "stratified", k=5, seeds=range(20), n_jobs=8)
    record("N0006", r, TASK, dataset=DATASET, model=model, ids=ids, suffix=suffix, append=append)
    return r


ALL = list(X_all.columns)
runs = run_set(ALL, "RandomForest on the 52 fingerprint genes", "", False)


def a0():
    """The published protocol itself: SMOTE and binning on the whole dataset, then 5-fold CV over *all* rows,
    so the synthetic minority samples are also scored when they fall in a test fold (analysis_plan section 2)."""
    from sklearn.model_selection import StratifiedKFold
    rs, X = [], X_all.values.astype(float)
    for s in range(20):
        Xr, yr = SMOTE(k_neighbors=5, random_state=s).fit_resample(X, y)
        Zr = EqualWidthBin(3).fit(Xr).transform(Xr)
        idx, sc, pr, fo = [], [], [], []
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(Zr, yr)):
            e = RandomForestClassifier(n_estimators=100, max_features=MTRY, random_state=s).fit(Zr[tr], yr[tr])
            p = e.predict_proba(Zr[te])[:, 1]
            idx += list(te); sc += list(p); pr += list(e.predict(Zr[te])); fo += [k] * len(te)
        idx = np.array(idx)
        rs.append(dict(index=idx, y=yr[idx], score=np.array(sc), pred=np.array(pr), fold=np.array(fo),
                       params=[{}] * 5, selected=[None] * 5, condition="A0", seed=s, n_rows=len(yr)))
    return rs


runs_a0 = a0()
ids_a0 = np.array(list(ids) + [f"SYN{i:03d}" for i in range(max(r["n_rows"] for r in runs_a0) - len(ids))])
record("N0006", runs_a0, TASK, dataset=DATASET, ids=ids_a0, suffix="_a0", append=True,
       model="RandomForest, published protocol (synthetic samples also scored)")

# descriptors that no GSE156063-derived set contributed at all
ext_only = [g for g in ALL if g not in set(fsets["GSE156063"])]
runs_ext = run_set(ext_only, f"RandomForest on the {len(ext_only)} non-GSE156063 descriptors", "_external", True)


def table(rs):
    S = summarise(rs, TASK)
    return {m: {c: float(v) for c, v in S[S.metric == m].groupby("condition").value.mean().items()}
            for m in ("auroc", "accuracy", "sensitivity", "specificity", "precision", "f1")}


out = dict(
    n_samples=int(len(y)), n_descriptors=int(X_all.shape[1]), mtry=MTRY,
    class_counts=dict(POS=int(y.sum()), NEG=int((y == 0).sum())),
    published_table3_GSE156063=dict(proposed=dict(auc=0.984, acc=0.941, se=0.936, sp=0.945, ppv=0.945, npv=0.937),
                                    source_study=dict(n_genes=27, model="RF", auc=0.981, acc=0.923)),
    fingerprint_set_sizes={k: len(v) for k, v in fsets.items()},
    descriptors_only_from_GSE156063=sorted(set(fsets["GSE156063"]) - set().union(
        *[set(v) for k, v in fsets.items() if k != "GSE156063"])),
    n_non_GSE156063_descriptors=len(ext_only),
    all52=table(runs), non_GSE156063=table(runs_ext), published_protocol_A0=table(runs_a0),
    a0_rows_scored=int(np.mean([r["n_rows"] for r in runs_a0])),
    ci_A_vs_B={m: list(map(float, paired_ci(runs, m, TASK))) for m in ("auroc", "accuracy", "auprc")},
    ci_A_vs_C={c: list(map(float, paired_ci(runs, METRIC, TASK, a="A", b=c))) for c in ("C_smote", "C_bin")},
    ci_B_vs_K={c: list(map(float, paired_ci(runs, METRIC, TASK, a=c, b="B"))) for c in ("K_smote", "K_bin")},
    ci_A_vs_B_non_GSE156063=list(map(float, paired_ci(runs_ext, METRIC, TASK))),
)
(ROOT / "studies/N0006/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
