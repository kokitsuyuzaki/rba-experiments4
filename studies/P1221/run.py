"""P1221: Tucker decomposition of per-segment GC-MS tensors, fitted on all samples or inside each fold.

The released notebook (wine_dataset.ipynb, cell 38) decomposes the tensor of all 39 samples for a segment and then
runs leave-one-out cross-validation of XGBoost on the sample-mode factor. Condition B refits the decomposition on
the 38 training samples of each fold and places the held-out sample in that space by least squares on the sample-mode
unfolding of the core, so its own matrix never contributes to the basis.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier
from rba4 import Pipe, Stage, Tucker, oof, splits, record
D = Path("/data/rba4/processed/P1221")
RANKS = (11, 11, 11)          # the released configuration: 11 components in every mode
SEGMENTS = int(os.environ.get("P1221_SEGMENTS", "0"))

def model():
    return XGBClassifier(objective="multi:softprob", learning_rate=0.1, max_depth=3, min_child_weight=1,
                         n_estimators=100, reg_alpha=0, reg_lambda=1, scale_pos_weight=1,
                         eval_metric="mlogloss", tree_method="hist", n_jobs=1, random_state=0)

def sscp(ar3d, a, b):
    """Per sample, the sum-of-squares-and-cross-products matrix of its own segment; nothing is shared."""
    seg = np.asarray(ar3d[:, a:b, :], dtype=np.float64)
    return np.einsum("mts,nts->smn", seg, seg)

def metrics(y, S, classes):
    Y = label_binarize(y, classes=classes)
    P = np.asarray(S, float); P = P / P.sum(1, keepdims=True)
    return dict(auroc_micro=roc_auc_score(Y.ravel(), P.ravel()),
                pr_max_class=max(average_precision_score(Y[:, k], P[:, k]) for k in range(len(classes))),
                accuracy=float((np.asarray(classes)[P.argmax(1)] == y).mean()))

RUNS = Path("/data/rba4/runs/P1221"); RUNS.mkdir(parents=True, exist_ok=True)

def one_segment(k, a, b):
    """One segment, cached, so an interrupted run resumes instead of starting again."""
    import pickle
    f = RUNS / f"seg{k:03d}.pkl"
    if f.exists():
        try: return pickle.loads(f.read_bytes())
        except Exception: f.unlink()
    out = _one_segment(k, a, b)
    f.write_bytes(pickle.dumps(out)); return out

def _one_segment(k, a, b):
    ar3d = np.load(D / "ar3d.npy", mmap_mode="r")
    T = sscp(ar3d, a, b)
    cls = np.load(D / "wine.npz", allow_pickle=True)["classes"]
    names = sorted(set(cls)); y = np.searchsorted(names, cls)   # XGBoost needs integer classes
    folds = splits(y, "loo")
    p = Pipe([Stage("tucker", Tucker(RANKS, n_iter=30), leak="L3")], model())
    out = []
    for cond, leaky in (("A", ("tucker",)), ("B", ())):
        r = oof(p, T, y, folds, leaky, seed=0, nested=False)
        r.update(condition=cond, seed=0, segment=k)
        out.append(r)
    ev = Tucker(RANKS, n_iter=30).fit(T)
    var = float(np.sum(ev.G_ ** 2) / np.sum(T ** 2))
    return out, dict(segment=k, start=int(a), end=int(b), explained=var,
                     **{f"{c}_{m}": v for r, c in zip(out, "AB") for m, v in metrics(r["y"], r["score"], sorted(set(y))).items()})

def main():
    z = np.load(D / "wine.npz", allow_pickle=True); cuts = z["cuts"]
    segs = [(k, cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]
    if SEGMENTS: segs = segs[:SEGMENTS]
    res = Parallel(int(os.environ.get("P1221_JOBS", "8")), verbose=5)(delayed(one_segment)(*s) for s in segs)
    runs = [r for o, _ in res for r in o]
    tab = pd.DataFrame([d for _, d in res]).sort_values("A_auroc_micro", ascending=False)
    tab.to_csv(ROOT / "results/reproduction/P1221_segments.tsv", sep="\t", index=False, float_format="%.5g")
    rows = []
    for r in runs:
        for m, v in metrics(r["y"], r["score"], sorted(set(r["y"]))).items():
            rows.append(dict(study_id="P1221", dataset="wine", model=f"XGBoost on Tucker loadings (segment {r['segment']})",
                             condition=r["condition"], seed=0, metric=m, value=v, task="multiclass"))
    sel = lambda c: set(tab.loc[(tab[f"{c}_auroc_micro"] > 0.9) & (tab[f"{c}_pr_max_class"] > 0.9), "segment"])
    SA, SB = sel("A"), sel("B")
    best = tab.iloc[0]
    # the row the audit summarises: the segment the published order ranks first
    for c in ("A", "B"):
        for m in ("auroc_micro", "pr_max_class", "accuracy"):
            rows.append(dict(study_id="P1221", dataset="wine", model="XGBoost on Tucker loadings (top segment)",
                             condition=c, seed=0, metric=m, value=float(best[f"{c}_{m}"]), task="multiclass"))
    pd.DataFrame(rows).to_csv(ROOT / "results/reproduction/P1221_metrics.tsv", sep="\t", index=False, float_format="%.6g")
    out = dict(n_segments=len(tab), ranks=list(RANKS), explained_variance_median=float(tab.explained.median()),
               selected_A=sorted(map(int, SA)), selected_B=sorted(map(int, SB)),
               n_selected_A=len(SA), n_selected_B=len(SB), jaccard_selected=len(SA & SB) / max(1, len(SA | SB)),
               best_segment_A=int(best.segment), best_auroc_micro_A=float(best.A_auroc_micro), best_auroc_micro_B=float(best.B_auroc_micro),
               delta_best_segment_pp=100 * float(best.A_auroc_micro - best.B_auroc_micro),
               median_delta_over_selected_A_pp=100 * float((tab.set_index("segment").loc[sorted(SA), "A_auroc_micro"]
                                                           - tab.set_index("segment").loc[sorted(SA), "B_auroc_micro"]).median()) if SA else None)
    (ROOT / "studies/P1221/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
main()
