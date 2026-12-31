"""N0263 - the two reference levels plan section 9's Reversed clause needs, fixed before inspection.

The paper's claim is a selection claim: StepCox[both] + SuperPC is the best of the candidate
combinations, by C-index across the training and the validation cohorts.  Plan section 9 asks two
separate questions of such a claim, and this script computes the inputs to both.

1. Ranking.  Every candidate is fitted on TCGA under the *honest* screen (TCGA-only) and scored on
   the external samples alone.  That gives an honest external C-index for all of them, hence the
   rank of the combination that condition A selects, and the mean of the comparators.  Reversed
   fires if A's pick, evaluated honestly, falls below the average comparator.

2. Chance.  A C-index has a known chance level of 0.5.  Each arm is bootstrapped on its own over the
   external samples to get its own interval, so the clause "A's lower bound is above chance while
   B's interval contains chance" can be checked directly.

Run after run.py: PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/N0263/ranking.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from coxfast import cindex                                    # noqa: E402
from pipeline import COMBOS, Combo, CoxFilter, ScreenCache    # noqa: E402
from rba4.metrics import ROOT                                 # noqa: E402

PROC = Path("/data/rba4/processed/N0263")
SEED = 0
CHANCE = 0.5


def honest_external_scores(seed=SEED):
    """Every candidate, fitted on TCGA with the training-only screen, scored on the external rows."""
    import run as R
    X, pool, s = R.load()
    time_, event = s["OS.time"].values.astype(float), s["OS"].values.astype(int)
    coh = s.cohort.values
    tr = np.flatnonzero((s.cohort == "TCGA").values)
    te = np.flatnonzero((s.cohort != "TCGA").values)

    filt = CoxFilter().fit(X[tr], time_[tr], event[tr], groups=coh[tr])
    Xf = X[:, np.flatnonzero(filt.get_support())]
    cache = ScreenCache()

    def one(name):
        try:
            m = Combo(name, seed, cache, "train").fit(Xf[tr], time_[tr], event[tr])
            r = m.risk(Xf[te])
            per = {c: float(cindex(time_[i], event[i], m.risk(Xf[i])))
                   for c in pd.unique(coh)
                   for i in [np.flatnonzero((coh == c))]}
            return name, float(cindex(time_[te], event[te], r)), per
        except Exception as e:
            return name, float("nan"), {"error": f"{type(e).__name__}: {e}"}

    # one worker: the screen cache is shared and the combinations are cheap once it is warm
    out = [one(n) for n in sorted(COMBOS())]
    return {n: {"external_cindex": v, "per_cohort": p} for n, v, p in out}


def bootstrap_arm(d, cond, n=2000, seed=0):
    """Sample-level bootstrap of one arm's own external C-index, averaged over its repetitions."""
    g = np.random.default_rng(seed)
    sub = d[d.condition == cond]
    vals = []
    for sd, blk in sub.groupby("seed"):
        t = blk.y.str.split("|", expand=True)
        time_ = t[0].astype(float).values
        event = t[1].astype(int).values
        risk = blk.score.astype(float).values
        m = len(risk)
        for _ in range(n // max(1, sub.seed.nunique())):
            i = g.integers(0, m, m)
            try:
                vals.append(cindex(time_[i], event[i], risk[i]))
            except Exception:
                pass
    v = np.array(vals, float)
    point = float(np.mean([cindex(blk.y.str.split("|", expand=True)[0].astype(float).values,
                                  blk.y.str.split("|", expand=True)[1].astype(int).values,
                                  blk.score.astype(float).values)
                           for _, blk in sub.groupby("seed")]))
    return point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def main():
    res = json.loads((HERE / "results.json").read_text())
    scores = honest_external_scores()
    ok = {k: v["external_cindex"] for k, v in scores.items() if np.isfinite(v["external_cindex"])}
    order = sorted(ok, key=lambda k: -ok[k])

    picks = res["chosen_combination"]["A"]
    pick = max(set(picks), key=picks.count)          # the combination A selects most often
    out = {
        "honest_external_cindex_by_combination": {k: round(v, 5) for k, v in ok.items()},
        "n_scored": len(ok),
        "A_pick": pick,
        "A_pick_honest_external_cindex": round(ok.get(pick, float("nan")), 5),
        "A_pick_rank_of": (order.index(pick) + 1) if pick in order else None,
        "best_honest": order[0] if order else None,
        "best_honest_cindex": round(ok[order[0]], 5) if order else None,
        "paper_pick": "StepCox[both] + SuperPC",
        "paper_pick_honest_external_cindex": round(ok.get("StepCox[both] + SuperPC", float("nan")), 5),
        "paper_pick_rank": (order.index("StepCox[both] + SuperPC") + 1)
                           if "StepCox[both] + SuperPC" in order else None,
        "comparator_mean_excluding_A_pick": round(float(np.mean([v for k, v in ok.items() if k != pick])), 5),
        "comparator_median": round(float(np.median(list(ok.values()))), 5),
        "chance_level": CHANCE,
    }
    out["reversed_ranking_test"] = (
        "fires" if out["A_pick_honest_external_cindex"] < out["comparator_mean_excluding_A_pick"]
        else "does not fire")

    d = pd.read_csv(ROOT / "results/predictions/N0263.tsv.gz", sep="\t")
    arms = {}
    for cond in ("A", "B", "C_cox", "C_tuning"):
        if (d.condition == cond).any():
            arms[cond] = [round(v, 5) for v in bootstrap_arm(d, cond)]
    out["own_interval"] = arms
    a, b = arms.get("A"), arms.get("B")
    out["reversed_chance_test"] = (
        "fires" if (a and b and a[1] > CHANCE and b[1] <= CHANCE <= b[2]) else "does not fire")

    (HERE / "ranking.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "honest_external_cindex_by_combination"}, indent=1, default=str))
    print("\ntop 12 honest:", [(k, round(ok[k], 4)) for k in order[:12]])
    print("bottom 5 honest:", [(k, round(ok[k], 4)) for k in order[-5:]])


if __name__ == "__main__":
    main()
