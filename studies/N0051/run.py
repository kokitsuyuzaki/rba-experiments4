"""N0051: the five-lncRNA pyroptosis risk signature, with the screens fitted on all 344 patients (A, the
paper's order) and inside the training part of each 7:3 split (B)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from joblib import Parallel, delayed
from rba4 import Pipe, Stage, oof, splits, evaluate, record, run_conditions, ROOT as RB
from pipeline import CoExpress, DiffExpress, UniCox, CoxLassoAIC, survival_roc_km, cox_fit

D = Path("/data/rba4/processed/N0051")
L = pd.read_pickle(D / "lnc_tumour.pkl"); Ln = pd.read_pickle(D / "lnc_normal.pkl")
P = pd.read_pickle(D / "prg_tumour.pkl"); clin = pd.read_pickle(D / "clin.pkl")
assert list(L.index) == list(clin.index) and list(L.columns) == list(Ln.columns)

lnc = L.columns.to_numpy(); n_prg = P.shape[1]
X = np.hstack([L.to_numpy(float), P.to_numpy(float)])
y = np.column_stack([clin.time.to_numpy(float), clin.event.to_numpy(float)])
ids = np.array(clin.index)
NORMAL = Ln.to_numpy(float)
TEST_SIZE = 0.3          # "The complete dataset enrolled for training and testing at a ratio of 7:3"
SEEDS = range(20)
YEARS = {"1y": 365.0, "3y": 365.0 * 3, "5y": 365.0 * 5}
print("patients", X.shape[0], "lncRNAs", len(lnc), "pyroptosis genes", n_prg,
      "deaths", int(y[:, 1].sum()), "median follow-up", float(np.median(y[:, 0])))


def pipe():
    return Pipe([Stage("de", DiffExpress(normal=NORMAL, n_prg=n_prg), leak="L2"),
                 Stage("coexp", CoExpress(n_prg=n_prg), leak="L2"),
                 Stage("ucox", UniCox(), leak="L1")],
                CoxLassoAIC(cv=10))


CACHE = D / "runs.pkl"          # the conditions take about an hour on this machine; cache them
if CACHE.exists():
    import pickle; runs = pickle.load(open(CACHE, "rb")); print("conditions loaded from", CACHE)
else:
    runs = run_conditions(pipe(), X, y, "holdout_reg", seeds=SEEDS, test_size=TEST_SIZE, n_jobs=2)
    import pickle; pickle.dump(runs, open(CACHE, "wb"))
t = record("N0051", runs, "survival", dataset="TCGA-LIHC (n=%d)" % len(y),
           model="five-PR-lncRNA Cox risk score", ids=ids)

# time-dependent ROC (R survivalROC, method = "KM"), the paper's own metric
rows = []
for r in runs:
    for tag, horizon in YEARS.items():
        v = survival_roc_km(r["y"][:, 0], r["y"][:, 1], np.asarray(r["score"], float), horizon)
        rows.append(dict(study_id="N0051", dataset="TCGA-LIHC (n=%d)" % len(y),
                         model="five-PR-lncRNA Cox risk score", condition=r["condition"], seed=r["seed"],
                         metric=f"auroc_{tag}", value=v, task="survival"))
f = RB / "results/reproduction/N0051_metrics.tsv"
pd.concat([pd.read_csv(f, sep="\t"), pd.DataFrame(rows)]).to_csv(f, sep="\t", index=False, float_format="%.6g")


def paired_td(runs, metric_fn, a="A", b="B", n=1000, seed=0):
    """Sample-level paired bootstrap of a time-dependent quantity, averaged over seeds."""
    d = {(r["condition"], r["seed"]): r for r in runs}
    seeds = sorted({s for c, s in d if c == a}); g = np.random.default_rng(seed)
    al = lambda r: (lambda o: (r["index"][o], r["y"][o], np.asarray(r["score"], float)[o]))(np.argsort(r["index"], kind="stable"))
    A, B = [al(d[a, s]) for s in seeds], [al(d[b, s]) for s in seeds]
    for x, z in zip(A, B): assert np.array_equal(x[0], z[0]), "A and B evaluate different samples"
    point = float(np.nanmean([metric_fn(x) - metric_fn(z) for x, z in zip(A, B)]))
    bs = []
    for k in range(n):
        j = k % len(seeds); m = len(A[j][0]); i = g.integers(0, m, m)
        sub = lambda R: (R[0][i], R[1][i], R[2][i])
        try: bs.append(metric_fn(sub(A[j])) - metric_fn(sub(B[j])))
        except Exception: continue
    v = np.array(bs, float)
    return point, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def mk(h): return lambda R: survival_roc_km(R[1][:, 0], R[1][:, 1], R[2], h)
def ci_fn(R):
    from rba4.metrics import cindex
    return cindex(R[1][:, 0], R[1][:, 1], R[2])


conds = sorted({r["condition"] for r in runs})
def mean_of(c, metric):
    v = [x.value for _, x in t[(t.condition == c) & (t.metric == metric)].iterrows()] if metric in set(t.metric) else []
    return float(np.mean(v)) if v else None


summary = dict(
    conditions=conds,
    cindex={c: float(np.mean([x["value"] for _, x in t[(t.condition == c) & (t.metric == "cindex")].iterrows()]))
            for c in conds},
    auroc={tag: {c: float(np.nanmean([r_["value"] for r_ in rows
                                      if r_["condition"] == c and r_["metric"] == f"auroc_{tag}"]))
                 for c in conds} for tag in YEARS},
    ci_A_vs_B={f"auroc_{tag}": list(paired_td(runs, mk(h))) for tag, h in YEARS.items()},
    n_test=int(np.mean([len(r["y"]) for r in runs if r["condition"] == "A"])),
)
summary["ci_A_vs_B"]["cindex"] = list(paired_td(runs, ci_fn))
for s in ("de", "coexp", "ucox"):
    summary.setdefault("ci_A_vs_C", {})[s] = list(paired_td(runs, mk(365.0), a="A", b=f"C_{s}"))

# what the paper's own order selects on all 344 patients, and the model it produces
p = pipe()
de = DiffExpress(normal=NORMAL, n_prg=n_prg).fit(X); Z1 = de.transform(X)
co = CoExpress(n_prg=n_prg).fit(Z1); Z2 = co.transform(Z1)
names2 = lnc[de.mask_][co.mask_]
uc = UniCox().fit(Z2, y); Z3 = uc.transform(Z2); names3 = names2[uc.mask_]
est = CoxLassoAIC(cv=10).fit(Z3, y)
chosen = names3[est.features_]
# the co-expression filter on its own, i.e. the paper's 307 PR-lncRNAs before differential expression
co_only = CoExpress(n_prg=n_prg).fit(X)
summary["selection_on_all_patients"] = dict(
    n_lncrna_in=int(X.shape[1] - n_prg),
    n_pr_lncrna_coexpression_only=int(co_only.mask_.sum()),
    n_differentially_expressed_of_all_lncrna=int(de.mask_.sum()),
    n_after_both_filters=int(co.mask_.sum()),
    n_univariate_cox=int(uc.mask_.sum()),
    n_in_final_model=int(len(chosen)),
    final_model=[{"lncRNA": str(g), "coef_standardised": float(c)} for g, c in zip(chosen, est.coef_)],
    lasso_alpha=float(est.alpha_),
    paper=dict(n_pr_lncrna=307, n_differentially_expressed=209, n_univariate_cox=71, n_in_final_model=5,
               signature={"HPN-AS1": -0.49, "MED8-AS1": 0.83, "MKLN1-AS": 0.96, "SREBF2-AS1": 0.27,
                          "ZNF232-AS1": 0.08}),
    signature_lncRNAs_surviving_each_step={
        g: dict(in_matrix=bool(g in set(lnc)),
                differentially_expressed=bool(g in set(lnc[de.mask_])),
                pr_lncrna=bool(g in set(names2)), univariate_cox=bool(g in set(names3)),
                in_reproduced_model=bool(g in set(chosen)))
        for g in ["HPN-AS1", "MED8-AS1", "MKLN1-AS", "SREBF2-AS1", "ZNF232-AS1"]},
)
# the paper's published signature, with its published coefficients, scored on all 344 patients
PUB = {"HPN-AS1": -0.49, "MED8-AS1": 0.83, "MKLN1-AS": 0.96, "SREBF2-AS1": 0.27, "ZNF232-AS1": 0.08}
have = [g for g in PUB if g in set(lnc)]
if len(have) == len(PUB):
    M = L[have].to_numpy(float); risk = M @ np.array([PUB[g] for g in have])
    summary["published_formula_on_all_patients"] = dict(
        auroc={tag: survival_roc_km(y[:, 0], y[:, 1], risk, h) for tag, h in YEARS.items()},
        cindex=float(ci_fn((None, y, risk))))
summary["published"] = dict(auroc_test={"1y": 0.735, "3y": 0.763, "5y": 0.714},
                            auroc_train={"1y": 0.775, "3y": 0.718, "5y": 0.688},
                            auroc_entire={"1y": 0.760, "3y": 0.726, "5y": 0.683},
                            cindex_signature_entire=0.707, n_training=240, n_testing=102, n_entire=342)
(ROOT / "studies/N0051/results.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps(summary, indent=1, default=float))
