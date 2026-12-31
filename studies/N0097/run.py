"""N0097 — cohort-wide quantile normalisation and presence filter, and a cohort-chosen P-value cutoff.

The feature selection (the vote over Student's t, Wilcoxon, empirical Bayes and SAM) is inside the
leave-one-out loop in the paper and is inside the estimator here, so it is fitted on the training
patients in *every* condition. That is the point of this paper: it isolates the L2 and L6 paths.

The tensor passed to `oof` holds all 58 patients, but a fold's training set contains only the patients
of the group being evaluated. A step in the leaky set is therefore fitted on all 348 arrays, which is
what the paper did, and a corrected step on the 6 x (n_group - 1) arrays of the training patients.

Conditions
  A  = A0   quantile normalisation, presence filter and the P-value cutoff all from the whole cohort
            (the paper's own order; its reported leave-one-out accuracy is exactly this)
  B         all three inside the training set, the cutoff by an inner leave-one-out
  C_/K_     one step moved at a time
  D         a decision tree on the marker set of day 0 alone, selected inside the training set
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from joblib import Parallel, delayed
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci
from pipeline import (QuantileNorm, PresenceFilter, C45Chain, PCUT_PUBLISHED, PCUT_GRID,
                      vote_pvalues, vote_mask, SAM_S0)

D = Path("/data/rba4/processed/N0097")
N_JOBS = 3        # N0080 is holding six workers while this runs
DAYS = [0, 1, 2, 7, 14, 28]
GROUPS = ["AA", "CA"]                      # AA is the primary task; CA is reported as a second dataset
PUBLISHED = {"AA": dict(accuracy=0.857, confusion=[[16, 3], [1, 8]]),
             "CA": dict(accuracy=1.0, confusion=[[17, 0], [0, 13]]),
             "all": dict(accuracy=0.724, confusion=[[28, 8], [8, 14]])}

T = np.load(D / "mas5.npy")
P = pd.read_csv(D / "patients.csv")
y = (P.label.values == "poor").astype(int)          # 1 = poor response, the state the model detects
ids = np.array([f"P{p}" for p in P.patient.values])
assert T.shape == (58, 6, 22283)


def pipe(group, mode, leaf=2):
    return Pipe([Stage("quantile", QuantileNorm(), leak="L2"),
                 Stage("presence", PresenceFilter(), leak="L2")],
                C45Chain(pcut=PCUT_PUBLISHED[group], pcut_mode=mode, min_samples_leaf=leaf))


CONDS = {                      # (pcut mode, stages fitted on all 58 patients = all 348 arrays)
    "A":          ("fixed", ("quantile", "presence")),
    "B":          ("inner", ()),
    "C_quantile": ("fixed", ("presence",)),
    "C_presence": ("fixed", ("quantile",)),
    "C_pcut":     ("inner", ("quantile", "presence")),
    "K_quantile": ("inner", ("quantile",)),
    "K_presence": ("inner", ("presence",)),
    "K_pcut":     ("fixed", ()),
}
# the whole reporting curve of the L6 path: condition A with the cutoff held at each candidate value.
# The authors chose theirs "in the preliminary research ... to balance the numbers of differentially
# expressed genes", so this shows how much the reported accuracy depends on that choice.
PCUT_SWEEP = {f"A_pcut_{c:g}": c for c in PCUT_GRID}
# sensitivity: the same A and B with sklearn's default leaf size instead of C4.5's
LEAF_SENS = {"A_leaf1": ("fixed", ("quantile", "presence")), "B_leaf1": ("inner", ())}


def folds_of(group):
    g = np.flatnonzero(P.race.values == group) if group != "all" else np.arange(len(y))
    return [(np.array([i for i in g if i != t]), np.array([t])) for t in g]


def job(group, name):
    if name in PCUT_SWEEP:
        p, leaky = pipe(group, "fixed"), ("quantile", "presence")
        p.est.set_params(pcut=PCUT_SWEEP[name])
    elif name in LEAF_SENS:
        mode, leaky = LEAF_SENS[name]
        p = pipe(group, mode, leaf=1)
    else:
        mode, leaky = CONDS[name]
        p = pipe(group, mode)
    t0 = time.time()
    r = oof(p, T, y, folds_of(group), leaky, seed=0, nested=False)
    r.update(condition=name, seed=0, group=group, seconds=time.time() - t0)
    print(f"  {group} {name:11s} {time.time() - t0:7.1f}s acc="
          f"{(r['pred'] == r['y']).mean():.4f}", flush=True)
    return r


def baseline(group):
    """Day 0 alone, marker set selected inside the training set, cutoff fixed at the published value."""
    out = []
    for tr, te in folds_of(group):
        Z = PresenceFilter().fit(T[tr]).transform(QuantileNorm().fit(T[tr]).transform(T))
        m = vote_mask(vote_pvalues(Z[tr, 0, :], y[tr]), PCUT_PUBLISHED[group])
        from sklearn.tree import DecisionTreeClassifier
        if m.sum() >= 1 and len(np.unique(y[tr])) > 1:
            t = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(Z[tr][:, 0, m], y[tr])
            p = t.predict(Z[te][:, 0, m]); s = t.predict_proba(Z[te][:, 0, m])[:, list(t.classes_).index(1)]
        else:
            p, s = np.zeros(len(te), int), np.zeros(len(te))
        out.append((te, p, s))
    i = np.concatenate([a[0] for a in out])
    return dict(index=i, y=y[i], score=np.concatenate([a[2] for a in out]),
                pred=np.concatenate([a[1] for a in out]), fold=np.arange(len(i)),
                params=[{}] * len(i), selected=[None] * len(i), condition="D", seed=0, group=group,
                seconds=0.0)


if __name__ == "__main__":
    # ---------------- reproduction checks on the whole cohort ----------------
    qn = QuantileNorm().fit(T); Z = qn.transform(T)
    pf = PresenceFilter().fit(Z); Zs = pf.transform(Z)
    checks = dict(n_probes_after_presence_filter=int(pf.mask_.sum()),
                  published_probes_after_filter="approximately 13620")
    de = {}
    for g in ["AA", "CA", "all"]:
        idx = np.flatnonzero(P.race.values == g) if g != "all" else np.arange(len(y))
        cut = PCUT_PUBLISHED[g]
        de[g] = dict(cutoff=cut,
                     n_de_per_day_s0_zero=[int(vote_mask(vote_pvalues(Zs[idx, j, :], y[idx], 0.0),
                                                         cut).sum()) for j in range(len(DAYS))],
                     n_de_per_day_samr_s0=[int(vote_mask(vote_pvalues(Zs[idx, j, :], y[idx], None),
                                                         cut).sum()) for j in range(len(DAYS))])
    checks["de_counts"] = de
    checks["published_ca_day1_probes"] = 30
    # what an inner leave-one-out would pick for the cutoff, fitted on each whole group
    checks["inner_cutoff_curve"] = {}
    for g in GROUPS:
        idx = np.flatnonzero(P.race.values == g)
        m = C45Chain(pcut=PCUT_PUBLISHED[g], pcut_mode="inner", inner_k=0).fit(Zs[idx], y[idx])
        checks["inner_cutoff_curve"][g] = dict(grid=sorted(PCUT_GRID), accuracy=m.inner_accuracy_,
                                               chosen=m.pcut_, published=PCUT_PUBLISHED[g],
                                               scheme="leave-one-out on the whole group")
        print(g, "inner cutoff curve", m.inner_accuracy_, "->", m.pcut_, flush=True)
    print(json.dumps(checks, indent=1), flush=True)

    # ---------------- conditions ----------------
    jobs = [(g, c) for g in GROUPS for c in list(CONDS) + list(PCUT_SWEEP) + list(LEAF_SENS)]
    runs = list(Parallel(N_JOBS)(delayed(job)(g, c) for g, c in jobs))
    runs += [baseline(g) for g in GROUPS]

    out = dict(n_patients=int(len(y)), n_arrays=int(len(y) * len(DAYS)), days=DAYS,
               published=PUBLISHED, reproduction_checks=checks, sam_s0=SAM_S0, pcut_grid=list(PCUT_GRID),
               A0_note="A0 is identical to A: the paper's reported value is a leave-one-out accuracy "
                       "obtained under its own order of operations, with no separate split and no "
                       "synthetic samples, so there is nothing for A0 to add.",
               groups={})
    for g in GROUPS:
        rs = [r for r in runs if r["group"] == g]
        record("N0097", rs, "binary", dataset=f"GSE7123 {g} patients",
               model="chained decision tree over six time points", ids=ids,
               suffix=f"_{g}", append=(g != GROUPS[0]))
        per = {}
        for r in rs:
            e = evaluate(r["y"], r["score"], r["pred"])
            cm = [[int(((r["y"] == a) & (r["pred"] == b)).sum()) for b in (0, 1)] for a in (0, 1)]
            per[r["condition"]] = dict(accuracy=e["accuracy"], auroc=e["auroc"], mcc=e["mcc"],
                                       sensitivity=e["sensitivity"], specificity=e["specificity"],
                                       n_correct=int((r["pred"] == r["y"]).sum()), n=int(len(r["y"])),
                                       confusion_true_by_pred=cm, seconds=r["seconds"])
        out["groups"][g] = dict(
            per_condition=per,
            delta_A_minus_B_accuracy=per["A"]["accuracy"] - per["B"]["accuracy"],
            ci_A_vs_B={m: list(map(float, paired_ci(rs, m))) for m in ("accuracy", "auroc")},
            interaction_accuracy=float((per["A"]["accuracy"] - per["B"]["accuracy"])
                                       - sum(per["A"]["accuracy"] - per[f"C_{s}"]["accuracy"]
                                             for s in ("quantile", "presence", "pcut"))))
    (ROOT / "studies/N0097/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
