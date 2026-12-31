"""Metrics on pooled out-of-fold predictions, paired bootstrap and result files."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import stats
from sklearn import metrics as M

__all__ = ["evaluate", "HIGHER", "delta", "paired_ci", "save_predictions", "summarise", "record", "ROOT"]
ROOT = Path(__file__).resolve().parents[2]
LOWER = {"rmse", "mae", "medae", "logloss", "brier", "ibs"}
def HIGHER(m): return m not in LOWER
def delta(m, a, b): return a - b if HIGHER(m) else b - a

def cindex(time, event, risk):
    from lifelines.utils import concordance_index
    return concordance_index(time, -np.asarray(risk), event)

def evaluate(y, score, pred, task="binary"):
    """y for survival: structured (time, event). score: P(class 1), class matrix, regression value or risk."""
    if task == "survival": return {"cindex": cindex(y[:, 0], y[:, 1], score)}
    if task == "regression":
        e = pred - y
        return dict(rmse=np.sqrt(np.mean(e**2)), mae=np.abs(e).mean(), medae=float(np.median(np.abs(e))), r2=M.r2_score(y, pred), pearson=stats.pearsonr(y, pred)[0], spearman=stats.spearmanr(y, pred)[0])
    multi = len(np.unique(y)) > 2
    r = dict(accuracy=M.accuracy_score(y, pred), balanced_accuracy=M.balanced_accuracy_score(y, pred), mcc=M.matthews_corrcoef(y, pred), f1_macro=M.f1_score(y, pred, average="macro", zero_division=0))
    s = np.asarray(score, float)
    if multi:
        if s.ndim == 2 and s.shape[1] == len(np.unique(y)):
            t = s / np.where(s.sum(1, keepdims=True) > 0, s.sum(1, keepdims=True), 1) if s.min() >= 0 else np.exp(s - s.max(1, keepdims=True)) / np.exp(s - s.max(1, keepdims=True)).sum(1, keepdims=True)
            r["auroc"] = M.roc_auc_score(y, t, multi_class="ovr", average="macro")
        return r
    pos = np.unique(y)[1]; b = (y == pos).astype(int); h = (pred == pos).astype(int)
    r.update(auroc=M.roc_auc_score(b, s), auprc=M.average_precision_score(b, s), f1=M.f1_score(b, h, zero_division=0), sensitivity=M.recall_score(b, h), specificity=M.recall_score(1 - b, 1 - h), precision=M.precision_score(b, h, zero_division=0))
    if s.min() >= 0 and s.max() <= 1: r.update(brier=M.brier_score_loss(b, s), logloss=M.log_loss(b, np.clip(s, 1e-6, 1 - 1e-6)))
    return r

def summarise(runs, task="binary"):
    """Long table: one row per condition x seed x metric."""
    out = []
    for r in runs:
        for k, v in evaluate(r["y"], r["score"], r["pred"], task).items(): out.append((r["condition"], r["seed"], k, v))
    return pd.DataFrame(out, columns=["condition", "seed", "metric", "value"])

def paired_ci(runs, metric, task="binary", a="A", b="B", n=1000, seed=0):
    """Sample-level paired bootstrap: the same resampled samples score both conditions; averaged over seeds."""
    d = {(r["condition"], r["seed"]): r for r in runs}; seeds = sorted({s for c, s in d if c == a}); g = np.random.default_rng(seed)
    def aligned(r): o = np.argsort(r["index"], kind="stable"); return r["index"][o], r["y"][o], np.asarray(r["score"])[o], r["pred"][o]
    A, B = [aligned(d[a, s]) for s in seeds], [aligned(d[b, s]) for s in seeds]
    for x, z in zip(A, B): assert np.array_equal(x[0], z[0]), "A and B evaluate different samples"
    val = lambda R, i: evaluate(R[1][i], R[2][i], R[3][i], task)[metric]
    point = np.mean([delta(metric, val(x, slice(None)), val(z, slice(None))) for x, z in zip(A, B)])
    bs, dropped = [], 0
    for t in range(n):
        j = t % len(seeds); m = len(A[j][0]); i = g.integers(0, m, m)
        # A bootstrap draw can contain one class only. The metrics then raise variously - ValueError from
        # sklearn's own checks, IndexError where a metric indexes np.unique(y)[1] for the positive class - and
        # a draw that cannot be scored is skipped rather than allowed to end the run. Catching ValueError
        # alone let IndexError through, which crashed every small-n study that reached a one-class draw.
        try: bs.append((j, delta(metric, val(A[j], i), val(B[j], i))))
        except (ValueError, IndexError, ZeroDivisionError): dropped += 1
    v = np.array([q for _, q in bs])
    if not len(v): raise ValueError(f"every one of {n} bootstrap draws failed to score {metric!r}")
    if dropped: print(f"  paired_ci({metric}): {dropped} of {n} draws dropped for holding one class only")
    return point, *np.nanpercentile(v, [2.5, 97.5])

def save_predictions(study, runs, ids=None, suffix=""):
    """Per-sample OOF predictions (gzip TSV) plus folds; multiclass scores as JSON."""
    fs = []
    for r in runs:
        s = np.asarray(r["score"]); sc = s if s.ndim == 1 else [json.dumps(np.round(v, 5).tolist()) for v in s]
        y = r["y"]; y = y if y.ndim == 1 else [f"{a:g}|{int(b)}" for a, b in y]
        fs.append(pd.DataFrame(dict(sample=np.asarray(ids)[r["index"]] if ids is not None else r["index"], index=r["index"], condition=r["condition"], seed=r["seed"], fold=r["fold"], y=y, score=sc, pred=r["pred"])))
    p = ROOT / "results/predictions" / f"{study}{suffix}.tsv.gz"; p.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(fs).to_csv(p, sep="\t", index=False, float_format="%.6g"); return p


def record(study_id, runs, task="binary", dataset="", model="", ids=None, suffix="", append=False):
    """Write the per-condition metrics and the per-sample out-of-fold predictions of one study.

    Returns **only the rows just written** for this dataset and model. It used to return the whole file when
    appending, which made `record(...).groupby("condition")` average across a study's datasets without saying
    so; two studies were written against that and had to recompute. For the merged file, read it back:
    `pd.read_csv(ROOT / "results/reproduction" / f"{study_id}_metrics.tsv", sep="\t")`.
    """
    t = summarise(runs, task)
    t.insert(0, "study_id", study_id); t.insert(1, "dataset", dataset); t.insert(2, "model", model); t["task"] = task
    f = ROOT / "results/reproduction" / f"{study_id}_metrics.tsv"; f.parent.mkdir(parents=True, exist_ok=True)
    out = t
    if append and f.exists():
        prev = pd.read_csv(f, sep="\t")
        keep = ~(prev.dataset.astype(str) + "|" + prev.model.astype(str)).isin({dataset + "|" + model})
        out = pd.concat([prev[keep], t])
    out.to_csv(f, sep="\t", index=False, float_format="%.6g")
    save_predictions(study_id, runs, ids, suffix)
    return t
