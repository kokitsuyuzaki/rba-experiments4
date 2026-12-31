"""Reproduce P1291 and move its fitting steps inside the cross-validation."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci
from pipeline import SelectProbes, PCLoading, LDA
D = Path("/data/rba4/processed/P1291")

Z = pd.read_pickle(D / "expr.pkl")                       # samples x probes, each sample standardised over probes
y = np.array([0] * 10 + [1] * 9)                         # 01a-10a control, 11a-19a ALS, from the E-MEXP-3260 sample table
X = Z.values; probes = np.array(Z.columns); ids = np.array(Z.index)
folds = splits(y, "loo")
prior_all = np.array([(y == 0).mean(), (y == 1).mean()])

def pipe(sel_choose=False, feat_choose=False, prior=None):
    return Pipe([Stage("select", SelectProbes(1, 0.01, sel_choose), leak="L1" if sel_choose else "L3"),
                 Stage("feat", PCLoading(1, feat_choose), leak="L3")], LDA(prior))

# condition: (pipeline, stages fitted on all 19 samples). The component that carries the selection and the
# component used as the feature were chosen from all 19 labels in the paper; a condition that recomputes that
# choice inside the fold is marked accordingly.
CONDS = {
    "A0":        (pipe(prior=prior_all), ("select", "feat")),   # the published analysis: class priors also from all 19
    "A":         (pipe(),                ("select", "feat")),   # same order, priors from the training samples
    "K_select":  (pipe(),                ("select",)),          # only the probe selection still uses all samples
    "K_feat":    (pipe(),                ("feat",)),            # only the feature-building PCA still uses all samples
    "C_choice":  (pipe(),                ()),                   # fitted in the fold, but both components kept at PC2
    "C_select2": (pipe(sel_choose=True),  ()),                   # selection component rechosen in the fold
    "B":         (pipe(True, True),      ()),                   # everything, including both choices, inside the fold
}
LABELS = {"A0": "published", "A": "global", "K_select": "global_select", "C_choice": "train_fixed",
          "C_select2": "train_select", "B": "train_both", "K_feat": "feature PCA on all samples"}
runs = []
for name, (p, leaky) in CONDS.items():
    r = oof(p, X, y, folds, leaky, seed=0, nested=False)
    r.update(condition=name, seed=0); runs.append(r)

# the published analysis itself, recomputed on all 19 samples without any cross-validation
s = SelectProbes(1, 0.01).fit(X); S = s.transform(X)
f = PCLoading(1).fit(S); F = f.transform(S)
lda = LDA(prior_all).fit(F, y); resub = (lda.predict(F) == y).mean()
from scipy import stats as st
pc_load = (np.linalg.svd(X - X.mean(1, keepdims=True), full_matrices=False)[2]); dd = np.linalg.svd(X - X.mean(1, keepdims=True), full_matrices=False)[1]
L = (X - X.mean(1, keepdims=True)) @ pc_load.T / dd
pc_t = {f"PC{k+1}": st.ttest_ind(L[y == 0, k], L[y == 1, k], equal_var=False).pvalue for k in range(5)}

record("P1291", runs, "binary", dataset="E-MEXP-3260", model="LDA on PC2 loading", ids=ids)

def jac(a, b): return len(set(a) & set(b)) / len(set(a) | set(b))
sel = {r["condition"]: [x for x in r["selected"] if x is not None] for r in runs}
full = set(np.flatnonzero(s.mask_))
rows = []
for c, v in sel.items():
    if not v: continue
    rows.append(dict(condition=c, n_median=float(np.median([len(x) for x in v])), n_min=min(len(x) for x in v), n_max=max(len(x) for x in v),
                     jaccard_to_full=float(np.mean([jac(x, full) for x in v])),
                     jaccard_between_folds=float(np.mean([jac(a, b) for i, a in enumerate(v) for b in v[i + 1:]])) if len(v) > 1 else 1.0))
pd.DataFrame(rows).to_csv(ROOT / "results/reproduction/P1291_selection.tsv", sep="\t", index=False, float_format="%.4g")

acc = {r["condition"]: int((r["pred"] == r["y"]).sum()) for r in runs}
cm = {r["condition"]: [[int(((r["y"] == a) & (r["pred"] == b)).sum()) for a in (0, 1)] for b in (0, 1)] for r in runs}
out = dict(n_samples=len(y), n_probes=X.shape[1], n_selected_all_samples=int(s.mask_.sum()),
           selection_component=int(s.component_ + 1), pc_loading_t_pvalues=pc_t,
           resubstitution_accuracy=float(resub), correct_of_19=acc, confusion_pred_by_true=cm,
           auroc={r["condition"]: float(evaluate(r["y"], r["score"], r["pred"])["auroc"]) for r in runs},
           selected_probes_all_samples=sorted(probes[s.mask_].tolist()),
           delta_A0_minus_B_pp=100 * float((acc["A0"] - acc["B"]) / len(y)),
           condition_labels=LABELS,
           ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc")})
(ROOT / "studies/P1291/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "selected_probes_all_samples"}, indent=1))
