"""S002: move ComBat harmonisation from the whole cohort into the outer training set.

Conditions (see docs/analysis_plan.md section 2):
  A        ComBat fitted on every participant, the order the paper states in sections 2.4 and 2.7 and
           restates in its Limitations; the min-max scaler is fitted inside the fold, which is what
           section 2.7 step 1 and the released pipeline both do.
  B        ComBat and the scaler fitted inside the outer training set.
  K_scale  only the min-max scaler fitted on every participant (section 2.6.1 read literally), ComBat in fold.
  K_both   both fitted on every participant.
  D        no harmonisation at all, everything else inside the fold.
Outer scheme: the paper's own one - a stratified 80/20 split, the C of the linear support vector classifier
chosen by a 10-fold grid search inside the 80%, the held-out 20% scored once; repeated over 20 seeds
(docs/analysis_plan.md section 6, cv_type=holdout). The majority class is sub-sampled once per seed, before the
split, so that every condition of that seed scores exactly the same participants.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from rba4 import Pipe, Stage, oof, splits
from rba4.metrics import evaluate, paired_ci, record
from pipeline import ComBatSite, Passthrough, cohort

D = Path("/data/rba4/processed/S002")
SEEDS = range(20)
TEST_SIZE = 0.2
# SVCModel.py of the released code; the paper's text says 0.1 to 2.0 in 0.05 steps (see meta.yaml, assumptions)
C_GRID = [0.1, 0.25, 0.5, 0.7, 0.9, 1.0, 1.1, 1.5, 2.0]
# (table, dataset name, positive SDx, negative SDx, the paper's SVM accuracy, released >9 label-by-site filter)
# The dataset names are chosen so that the primary target sorts first: scripts/statistics/aggregate.py marks the
# primary row with `cand.sort_values(["dataset", "model"]).index[0]`, so the paper's first reported value has to
# be alphabetically first among this study's datasets.
# min_group=0 keeps the paper's own cohort; min_group=10 is the filter of enigma_data.partition. ComBat is not
# well posed without it for the lateralisation and FA cohorts, where a site would contribute one participant or
# would miss the training split entirely; see results.json["site_coverage"].
PRIMARY = "all_TLE_HS_vs_HC"
TASKS = [
    ("all", "all_TLE_HS_vs_HC", (3, 4), (0,), 0.75, 0),             # section 3.1, the Results' first value: PRIMARY
    ("all", "all_TLE_HS_vs_HC_sitefilter", (3, 4), (0,), 0.75, 10),  # the same, with the released cohort filter
    ("all", "all_lateralisation_L_vs_R", (4,), (3,), 0.83, 10),     # section 3.1, lateralisation
    ("FA", "diffusion_FA_TLE_HS_vs_HC", (3, 4), (0,), 0.76, 10),    # section 3.2.1
]
acc_scorer = lambda yt, s: float(((np.asarray(s) > 0).astype(int) == np.asarray(yt)).mean())


def make_pipe(harmonise=True):
    head = ComBatSite() if harmonise else Passthrough()
    return Pipe([Stage("combat", head, leak="L2" if harmonise else ""),
                 Stage("scale", MinMaxScaler(), leak="L2")],
                LinearSVC(penalty="l2", dual=True, max_iter=10000),
                grid={"est__C": C_GRID}, scorer=acc_scorer, inner=10)


CONDS = {"A": ("combat",), "B": (), "K_scale": ("scale",), "K_both": ("combat", "scale")}


def check_site_coverage(d, pos, neg, min_group):
    """Every site of the cohort must survive into the training part of every split, or ComBat cannot map it;
    and a site of one participant leaves ComBat nothing to shrink towards. Both are reported, per seed."""
    out = dict(min_site_in_cohort=[], min_site_in_train=[], sites_absent_from_train={})
    for seed in SEEDS:
        X, y, _, site = cohort(d, pos, neg, seed=seed, min_group=min_group)
        tr, te = splits(y, "holdout", seed=seed, test_size=TEST_SIZE)[0]
        c = pd.Series(site).value_counts(); ct = pd.Series(site[tr]).value_counts()
        out["min_site_in_cohort"].append(int(c.min())); out["min_site_in_train"].append(int(ct.min()))
        absent = sorted(set(np.unique(site)) - set(np.unique(site[tr])))
        if absent: out["sites_absent_from_train"][seed] = [absent, int(np.isin(site[te], absent).sum())]
    out["min_site_in_cohort"] = min(out["min_site_in_cohort"])
    out["min_site_in_train"] = min(out["min_site_in_train"])
    return out


def one(d, pos, neg, min_group, cond, seed):
    X, y, idx, _ = cohort(d, pos, neg, seed=seed, min_group=min_group)
    p = make_pipe(cond != "D")
    leaky = CONDS.get(cond, ())
    r = oof(p, X, y, splits(y, "holdout", seed=seed, test_size=TEST_SIZE), leaky, seed=seed, nested=True, n_jobs=1)
    r["index"] = idx[r["index"]]        # row of the parsed table, so a prediction can be traced back to a participant
    r.update(condition=cond, seed=seed)
    return r


def main():
    out = {"cohorts": {}, "site_coverage": {}, "results": {}}
    for opt, name, pos, neg, published, min_group in TASKS:
        d = pd.read_pickle(D / f"{opt}.pkl")
        X0, y0, _, site0 = cohort(d, pos, neg, seed=0, min_group=min_group)
        key = name
        out["cohorts"][key] = dict(n=int(len(y0)), n_pos=int(y0.sum()), n_neg=int((y0 == 0).sum()),
                                   n_features=int(X0.shape[1] - 3), n_sites=int(len(np.unique(site0))),
                                   released_site_filter=min_group,
                                   n_pos_before_balancing=int(d.SDx.isin(pos).sum()),
                                   n_neg_before_balancing=int(d.SDx.isin(neg).sum()))
        out["site_coverage"][key] = check_site_coverage(d, pos, neg, min_group)
        runs = Parallel(16)(delayed(one)(d, pos, neg, min_group, c, s) for c in list(CONDS) + ["D"] for s in SEEDS)
        record("S002", runs, "binary", dataset=key, model="LinearSVC", ids=None,
               suffix="" if key == PRIMARY else "_" + key,
               append=key != PRIMARY)
        tab = pd.DataFrame([(r["condition"], r["seed"], k, v) for r in runs
                            for k, v in evaluate(r["y"], r["score"], r["pred"]).items()],
                           columns=["condition", "seed", "metric", "value"])
        mean = tab.pivot_table(index="condition", columns="metric", values="value", aggfunc="mean")
        sd = tab.pivot_table(index="condition", columns="metric", values="value", aggfunc="std")
        res = {c: {m: [round(float(mean.loc[c, m]), 4), round(float(sd.loc[c, m]), 4)] for m in ("accuracy", "auroc", "sensitivity", "specificity")}
               for c in mean.index}
        res["published_accuracy_SVM"] = published
        res["delta_A_minus_B_pp"] = {m: round(100 * float(mean.loc["A", m] - mean.loc["B", m]), 3) for m in ("accuracy", "auroc")}
        res["paired_ci_A_vs_B"] = {m: [round(float(v), 5) for v in paired_ci(runs, m)] for m in ("accuracy", "auroc")}
        res["chosen_C"] = {c: pd.Series([q["est__C"] for r in runs if r["condition"] == c for q in r["params"]]).value_counts().to_dict()
                           for c in mean.index}
        out["results"][key] = res
        print(key, json.dumps(res, indent=1), flush=True)
    (ROOT / "studies/S002/results.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
