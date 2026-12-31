"""P1221: what the choice of segment is worth, and the per-sample predictions the audit needs.

The released notebook decomposes each of the 78 retention-time segments separately, cross-validates XGBoost on
each one's sample-mode loadings, ranks all 78 by micro-averaged area under the ROC curve, and reports the top
of that ranking as the method's result. The decomposition leak is already measured segment by segment by
run.py. This script measures the other step: choosing which segment to report.

Two quantities are written.

  top      the segment the published ranking puts first, scored under A and under B. This is the row the
           aggregated tables carry, and its per-sample held-out predictions are saved here so that A and B
           can be checked to cover the same 39 samples.

  nested   the same rule applied inside the loop: for each held-out sample, the segment is chosen using only
           the other 38 samples' held-out predictions, and that segment's prediction for the held-out sample
           is the one kept. This is an approximation and is labelled as one: the other 38 predictions come
           from models whose training sets contained the held-out sample, so it leaks at second order through
           those fits. It is an upper bound on the honest value, not the honest value, and the direction of
           the bias is towards the published number, not away from it.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from rba4.metrics import save_predictions                                    # noqa: E402

RUNS = Path("/data/rba4/runs/P1221")
D = Path("/data/rba4/processed/P1221")


def load():
    """Per condition and segment, the held-out score matrix in sample order."""
    out = {}
    for f in sorted(RUNS.glob("seg*.pkl")):
        runs, _ = pickle.loads(f.read_bytes())
        for r in runs:
            o = np.argsort(r["index"])
            out[(r["condition"], r["segment"])] = (np.asarray(r["y"])[o], np.asarray(r["score"])[o])
    return out


def micro(y, S, classes):
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import label_binarize
    P = np.asarray(S, float); P = P / P.sum(1, keepdims=True)
    return float(roc_auc_score(label_binarize(y, classes=classes).ravel(), P.ravel()))


def main() -> None:
    sc = load()
    segs = sorted({k for _, k in sc})
    y = sc[("A", segs[0])][0]
    classes = sorted(set(y))
    n = len(y)
    print(f"{len(segs)} segments, {n} samples")

    rows, runs_out = [], []
    for cond in ("A", "B"):
        # the published rule: rank every segment on all samples, keep the first
        rank = {k: micro(y, sc[(cond, k)][1], classes) for k in segs}
        top = max(rank, key=rank.get)
        S = sc[(cond, top)][1]
        # the top-segment rows are the paper's own reported result, so they carry the plain condition names
        # that the aggregation pairs on; the nested rule is kept beside them under its own name
        runs_out.append(dict(condition=cond, seed=0, fold=0, index=np.arange(n), y=y,
                             score=np.asarray(S).max(1), pred=np.asarray(classes)[np.asarray(S).argmax(1)]))

        # the same rule inside the loop, as an approximation (see the module docstring)
        keep = np.zeros((n, len(classes)))
        chosen = []
        for i in range(n):
            other = np.setdiff1d(np.arange(n), [i])
            best, bv = None, -1.0
            for k in segs:
                yk, Sk = sc[(cond, k)]
                v = micro(yk[other], Sk[other], classes)
                if v > bv:
                    best, bv = k, v
            chosen.append(best)
            keep[i] = sc[(cond, best)][1][i]
        runs_out.append(dict(condition=f"{cond}_nested", seed=0, fold=0, index=np.arange(n), y=y,
                             score=keep.max(1), pred=np.asarray(classes)[keep.argmax(1)]))

        rows += [dict(condition=cond, metric="auroc_micro_top", value=rank[top]),
                 dict(condition=cond, metric="auroc_micro_nested", value=micro(y, keep, classes)),
                 dict(condition=cond, metric="n_distinct_segments_chosen", value=len(set(chosen)))]
        print(f"{cond}: top segment {top} = {rank[top]:.4f} | nested = {micro(y, keep, classes):.4f} "
              f"| {len(set(chosen))} distinct segments chosen over the {n} folds")

    t = pd.DataFrame(rows)
    t.insert(0, "study_id", "P1221"); t.insert(1, "dataset", "wine")
    t.insert(2, "model", "XGBoost on Tucker loadings, segment chosen by the published rule")
    t["seed"] = 0; t["task"] = "multiclass"
    f = ROOT / "results/reproduction/P1221_selection.tsv"
    t.to_csv(f, sep="\t", index=False, float_format="%.6g")
    save_predictions("P1221", runs_out, [str(i) for i in range(n)], "")
    print(f"wrote {f} and the per-sample predictions")
    out = json.loads((ROOT / "studies/P1221/results.json").read_text())
    out["selection"] = {f"{r.condition}_{r.metric}": r.value for r in t.itertuples()}
    (ROOT / "studies/P1221/results.json").write_text(json.dumps(out, indent=1))


main()
