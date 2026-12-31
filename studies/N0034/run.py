"""N0034: the 14 R5 septic patients, with the normalisation, the detection filter and the class-prediction
selection fitted on all 14 (A, the paper's order) and inside each leave-one-out fold (B)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from sklearn.neighbors import KNeighborsClassifier
from rba4 import Pipe, Stage, oof, splits, evaluate, record, paired_ci, run_conditions
from pipeline import PerGeneMedian, DetectFilter, Select1p5, FLOOR, split, join

D = Path("/data/rba4/processed/N0034")
E = pd.read_pickle(D / "expr.pkl"); Det = pd.read_pickle(D / "det.pkl")
S = pd.read_pickle(D / "samples.pkl"); ann = pd.read_pickle(D / "annot.pkl")
probes = E.columns.to_numpy()
symbol = ann.symbol.reindex(probes).astype(str).to_numpy()

r5 = S[S.is_r5].title.tolist()
y = np.array([1 if t.startswith("M") else 0 for t in r5])          # 1 = septicemic melioidosis, 0 = other organism
assert (y.sum(), (1 - y).sum()) == (8, 6)
Xall = join(np.maximum(E.to_numpy(float), FLOOR), Det.to_numpy(float))        # all 67 Hu6 V2 arrays
X = join(np.maximum(E.loc[r5].to_numpy(float), FLOOR), Det.loc[r5].to_numpy(float))
ids = np.array(r5)
folds = splits(y, "loo")

# Table 5 of the paper: the 37 classifiers, by the symbol (and 2008 alias) the BeadStudio annotation uses
TABLE5 = ["FAM26F", "MYOF", "LAP3", "HLA-DMA", "WARS", "RARRES3", "HLA-DMB", "PSME2", "C19orf12", "HLA-DRA",
          "CD74", "IQWD1", "APOL3", "DUSP3", "SEPT4", "CFH", "HLA-DPA1", "AIF1", "OLR1", "ASPHD2", "LGALS3BP",
          "PSMB2", "TMSB10", "STX11", "ZAK", "PSMB8", "MSRB2", "HLA-DRB3", "ELMO2", "SSB", "UBE2L3",
          "C16orf75", "AGPAT9", "MTHFD2", "PSMA5", "ZNF281", "ROBLD3"]
# the symbol each Table 5 gene carries in the 2008 BeadStudio annotation of the Hu6 V2 chip
ALIAS = {"FAM26F": "C6orf32", "MYOF": "FER1L3", "AGPAT9": "HMFN0839", "C16orf75": "MGC24665",
         "ROBLD3": "MAPBPIP"}
wanted = {ALIAS.get(g, g) for g in TABLE5}
pub_mask = np.isin(symbol, list(wanted))
found = sorted(set(symbol[pub_mask]))
missing = sorted(g for g in TABLE5 if ALIAS.get(g, g) not in set(symbol))
print("Table 5 symbols matched on the chip: %d of 37 (%d probes); not on the chip: %s"
      % (len(found), int(pub_mask.sum()), missing))

# reference quantities for condition A0: the medians and detection calls over every array of the platform
ref_sig = np.maximum(E.to_numpy(float), FLOOR)
ref_det = Det.to_numpy(float)


def pipe(k=None, fixed=None, reference=False):
    r_s = ref_sig if reference else None
    r_d = ref_det if reference else None
    return Pipe([Stage("pergene", PerGeneMedian(reference=r_s), leak="L2"),
                 Stage("detect", DetectFilter(reference=r_d), leak="L2"),
                 Stage("select", Select1p5(k=k, fixed=fixed), leak="L1")],
                KNeighborsClassifier(n_neighbors=5))


def published_mask_after(stages_mask):
    """pub_mask reduced to the columns that survive a detection filter mask."""
    return pub_mask[stages_mask]


results, summary = {}, {}
for label, k in [("KNN k=5 on the P<0.01 / 1.5-fold set", None), ("KNN k=5 on the 40 most significant probes", 40)]:
    runs = run_conditions(pipe(k), X, y, "loo", seeds=[0], n_jobs=1)
    # A0: the published analysis - the per-gene medians and detection calls come from all 67 arrays of the
    # platform ("the median intensity value for all samples"), the selection from all 14 R5 samples
    r = oof(pipe(k, reference=True), X, y, folds, ("pergene", "detect", "select"), 0, nested=False)
    r.update(condition="A0", seed=0); runs.append(r)
    # A0_published: the paper's own 37-classifier list, taken from Table 5 instead of refitted
    dfm = DetectFilter(reference=ref_det).fit(X).mask_
    r = oof(pipe(k, fixed=published_mask_after(dfm), reference=True), X, y, folds, ("pergene", "detect"), 0, nested=False)
    r.update(condition="A0_table5", seed=0); runs.append(r)

    tag = "all" if k is None else "top40"
    record("N0034", runs, "binary", dataset="GSE13015 region R5 (n=14)", model=label, ids=ids,
           suffix="" if k is None else "_top40", append=k is not None)
    acc = {x["condition"]: float((x["pred"] == x["y"]).mean()) for x in runs}
    correct = {x["condition"]: int((x["pred"] == x["y"]).sum()) for x in runs}
    auc = {x["condition"]: float(evaluate(x["y"], x["score"], x["pred"])["auroc"]) for x in runs}
    nsel = {x["condition"]: [int(len(s)) for s in x["selected"] if s is not None] for x in runs}
    summary[tag] = dict(
        accuracy=acc, correct_of_14=correct, auroc=auc,
        n_selected_median={c: (float(np.median(v)) if v else None) for c, v in nsel.items()},
        n_selected_range={c: ([int(min(v)), int(max(v))] if v else None) for c, v in nsel.items()},
        ci_A_vs_B={m: list(map(float, paired_ci(runs, m))) for m in ("accuracy", "auroc", "balanced_accuracy")},
        ci_A_vs_C={s: list(map(float, paired_ci(runs, "accuracy", a="A", b=f"C_{s}")))
                   for s in ("pergene", "detect", "select")},
        confusion_pred_by_true={c: [[int(((x["y"] == a) & (x["pred"] == b)).sum()) for a in (0, 1)] for b in (0, 1)]
                                for c, x in ((x["condition"], x) for x in runs)})
    results[tag] = runs
    print(tag, json.dumps(summary[tag], indent=1))

# the selection the paper's order produces on all 14 samples, compared with Table 5
runs = results["all"]
p = pipe(); Z = X
m1 = PerGeneMedian().fit(Z); Z1 = m1.transform(Z)
m2 = DetectFilter().fit(Z1); Z2 = m2.transform(Z1)
m3 = Select1p5().fit(Z2, y)
full = np.zeros(len(probes), bool); idxs = np.flatnonzero(m2.mask_)[np.flatnonzero(m3.mask_)]; full[idxs] = True
sel_sym = sorted(set(symbol[full]) - {"nan"})
hit = sorted(set(symbol[full]) & wanted)
out = dict(
    n_samples=int(len(y)), n_melioidosis=int(y.sum()), n_other=int((1 - y).sum()),
    r5_samples=r5, r5_pathogens=S[S.is_r5].pathogen.tolist(),
    n_probes=int(len(probes)),
    n_detected_in_two_of_14=int(m2.mask_.sum()),
    n_selected_all_14=int(full.sum()), n_symbols_selected_all_14=len(sel_sym),
    table5_probes_on_chip=int(pub_mask.sum()), table5_symbols_on_chip=len(found),
    table5_symbols_recovered=len(hit), table5_symbols_recovered_list=hit,
    table5_symbols_not_recovered=sorted(wanted - set(symbol[full]) - (set(wanted) - set(symbol))),
    published=dict(training_accuracy=1.0, test_set_1_accuracy=0.78, test_set_2_accuracy=0.80,
                   n_classifiers=37, n_probes_hu6v2=40,
                   claim="class prediction analysis identified a 37 transcript candidate diagnostic signature "
                         "that distinguished melioidosis from sepsis caused by other organisms with 100% "
                         "accuracy in a training set"),
    conditions=summary)
(ROOT / "studies/N0034/results.json").write_text(json.dumps(out, indent=1))
pd.DataFrame(dict(probe=probes[full], symbol=symbol[full], p=m3.p_[m3.mask_], fold=m3.fold_[m3.mask_])
             ).sort_values("p").to_csv(ROOT / "results/reproduction/N0034_selection.tsv", sep="\t", index=False,
                                       float_format="%.4g")
print(json.dumps({k: v for k, v in out.items() if k != "conditions"}, indent=1))
