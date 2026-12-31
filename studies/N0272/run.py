"""N0272: quantile normalisation and the most-variable-probe filter are fitted on all 255 samples.

"Data were normalized using the stratified quantile normalization procedure implemented in the
'preprocessQuantile' minfi function", "a detected batch effect (Slide) was corrected using the
'ComBat' method", "The most variable CpG probes were selected based on their Standard Deviation
(SD cutoff: 0.4, n = 48,452 probes) among all samples" -- and only then "For each comparison,
training (80%) and validation (20%) samples were randomly selected".

Two of those three steps are audited here.  The ComBat correction cannot be: BioStudies S-BSST831
contains the two beta matrices and no sample sheet, so the Slide of each sample is not public.
Condition B therefore still carries whatever the Slide correction contributed, and the A - B reported
here is a lower bound on the full correction.

Conditions
  A_pub / B_pub          the paper's own pipeline: its deposited normalised matrix, which already
                         carries the quantile normalisation and the Slide ComBat correction over all
                         255 samples.  A_pub is the published order (probe filter over all samples),
                         B_pub moves the one step that can still be moved into the training part.
                         A_pub is the condition the published 0.74 is compared with.
  A                      from the raw matrix: quantile normalisation and the SD filter on all 255
  B                      both fitted on the 80% training part of the split
  C_qnorm / K_sdfilter   only the normalisation corrected
  C_sdfilter / K_qnorm   only the probe filter corrected
  D                      age and sex, the only other variables Table S5 provides
Boruta runs on the training part in every condition, as the paper describes, and is never leaky.
A and A_pub differ by the ComBat step alone, which is why both are reported.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import Pipe, Stage, oof, evaluate, record, paired_ci, transform_fold
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import (QuantileNorm, Logit2, SdKeep, BorutaSelect, SD_CUT, BORUTA_ITER,
                      BORUTA_DEPTH, BORUTA_TREES, BORUTA_TREES_AUTO_WOULD_BE,
                      TABLE_S4_EHT_LR, TABLE_S7)

D = Path("/data/rba4/processed/N0272")
TEST_SIZE = 0.2
SEEDS = range(5)       # reduced from 20 by plan section 6: one repetition of the four condition
                       # sets is about 20 minutes of CPU on this machine
NJOBS = 4


def main():
    X = np.load(D / "beta_raw.npy", mmap_mode="r")
    probes = np.array((D / "probes.txt").read_text().split())
    s5 = pd.read_pickle(D / "samples.pkl")
    y = s5.eht.to_numpy(int)
    strat = s5.Hypertension_type.to_numpy()
    ids = s5.col.to_numpy()

    # Additional file 1, Table S9: LR with Ridge (L2) regularisation and cost strength C = 1.0.
    # No class weighting is named there, and the paper reports up- and down-sampling as separate
    # experiments (Fig. S3), so the base model is left unweighted.
    lr = lambda: LogisticRegression(penalty="l2", C=1.0, max_iter=5000)
    pipe = Pipe([Stage("qnorm", QuantileNorm(), leak="L2"),
                 Stage("mval", Logit2(), leak=""),
                 Stage("sdfilter", SdKeep(), leak="L2"),
                 Stage("boruta", BorutaSelect(), leak="")], lr())
    # the authors' own matrix is already quantile normalised and ComBat-corrected over all 255
    # samples, so on it only the probe filter can still be moved inside the fold
    pipe_pub = Pipe([Stage("mval", Logit2(), leak=""),
                     Stage("sdfilter", SdKeep(), leak="L2"),
                     Stage("boruta", BorutaSelect(), leak="")], lr())
    SETS = {"A": ("qnorm", "sdfilter"), "B": (), "only_qnorm": ("qnorm",), "only_sdfilter": ("sdfilter",)}
    ALIAS = {"A": ["A"], "B": ["B"], "only_qnorm": ["K_qnorm", "C_sdfilter"],
             "only_sdfilter": ["K_sdfilter", "C_qnorm"]}
    XN = np.load(D / "beta_norm.npy", mmap_mode="r") if (D / "beta_norm.npy").exists() else None
    if XN is not None:
        SETS["A_pub"] = ("sdfilter",)
        SETS["B_pub"] = ()
        ALIAS["A_pub"] = ["A_pub"]
        ALIAS["B_pub"] = ["B_pub"]

    def split(seed):
        return [(tr, te) for tr, te in StratifiedShuffleSplit(
            1, test_size=TEST_SIZE, random_state=seed).split(np.arange(len(y)), strat)]

    def one(seed, key):
        """One repetition of one condition set.  Boruta on 48,000 probes is the cost, so the work is
        spread over (seed, condition set) pairs rather than over folds: there is one fold apiece."""
        t0 = time.time()
        pub = key.endswith("_pub")
        r = oof(pipe_pub if pub else pipe, XN if pub else X, y, split(seed), SETS[key],
                seed=seed, nested=False, n_jobs=1)
        print(f"seed {seed} {key}: {round(time.time() - t0, 1)} s", flush=True)
        return seed, key, r

    jobs = [(seed, key) for seed in SEEDS for key in SETS]
    done = Parallel(n_jobs=NJOBS, verbose=0)(delayed(one)(s, k) for s, k in jobs)

    runs = []
    for seed, key, r in done:
        for name in ALIAS[key]:
            runs.append({**r, "condition": name, "seed": seed})
    base = np.column_stack([s5.Age.to_numpy(float), (s5.Sex == "M").to_numpy(float)])
    for seed in SEEDS:
        rd = oof(Pipe([], lr()), base, y, split(seed), (), seed=seed, nested=False)
        runs.append({**rd, "condition": "D", "seed": seed})

    record("N0272", runs, "binary", dataset="S-BSST831 whole-blood EPIC methylome, EHT vs PHT",
           model="logistic regression", ids=ids)

    # Which of the eleven probes Additional file 1's Table S4 lists for "EHT vs PHT LR" does the
    # published order of operations pick here?  oof only keeps the last selecting stage's indices,
    # which are relative to the probe filter's output, so one fold is refitted to compose the masks.
    s4 = {}
    if XN is not None:
        pn = np.array((D / "probes_norm.txt").read_text().split())
        tr, te = split(0)[0]
        _, _, _, fitted = transform_fold(pipe_pub, XN, y, tr, te, frozenset(SETS["A_pub"]), seed=0)
        f = dict(fitted)
        kept = np.flatnonzero(f["sdfilter"].mask_)[np.flatnonzero(f["boruta"].mask_)]
        s4 = dict(fold1_A_pub_selected=int(len(kept)),
                  fold1_A_pub_confirmed=int(f["boruta"].n_confirmed_),
                  fold1_A_pub_tentative=int(f["boruta"].n_tentative_),
                  fold1_A_pub_fallback=bool(f["boruta"].fallback_),
                  fold1_A_pub_overlap_with_table_s4=sorted(set(pn[kept]) & set(TABLE_S4_EHT_LR)),
                  table_s4_probes_present_in_matrix=sorted(set(pn) & set(TABLE_S4_EHT_LR)))
        print("Table S4 check:", json.dumps(s4), flush=True)

    mean = lambda c, m: float(np.mean([evaluate(r["y"], r["score"], r["pred"])[m]
                                       for r in runs if r["condition"] == c]))
    conds = ["A", "B", "K_qnorm", "C_qnorm", "K_sdfilter", "C_sdfilter", "D"]
    conds += [c for c in ("A_pub", "B_pub") if any(r["condition"] == c for r in runs)]
    sel = lambda c: [len(s) for r in runs if r["condition"] == c for s in r["selected"] if s is not None]
    out = dict(
        published_value=0.74,
        published_claim="balanced accuracy against PHT reached ... 0.74 for EHT using LR",
        cohort=dict(n=len(y), n_eht=int(y.sum()), n_pht=int((y == 0).sum()),
                    n_probes=int(X.shape[1]), seeds=len(list(SEEDS)), test_size=TEST_SIZE),
        balanced_accuracy={c: mean(c, "balanced_accuracy") for c in conds},
        auroc={c: mean(c, "auroc") for c in conds},
        accuracy={c: mean(c, "accuracy") for c in conds},
        sensitivity={c: mean(c, "sensitivity") for c in conds},
        specificity={c: mean(c, "specificity") for c in conds},
        ci={f"{a}_vs_{b}": {m: list(map(float, paired_ci(runs, m, a=a, b=b)))
                            for m in ("balanced_accuracy", "auroc")}
            for a, b in [("A", "B"), ("A", "C_qnorm"), ("A", "C_sdfilter")]
            + ([("A_pub", "B_pub")] if any(r["condition"] == "A_pub" for r in runs) else [])},
        n_boruta_selected_median={c: float(np.median(sel(c))) if sel(c) else None for c in conds if c != "D"},
        combat_slide="not reproducible: S-BSST831 has no sample sheet, so Slide is not public",
        split_sizes=dict(table_s7=TABLE_S7, here=dict(
            train=int(len(split(0)[0][0])), valid=int(len(split(0)[0][1])),
            train_pht=int((y[split(0)[0][0]] == 0).sum()), valid_pht=int((y[split(0)[0][1]] == 0).sum()))),
        boruta=dict(max_iter=BORUTA_ITER, max_depth=BORUTA_DEPTH, n_estimators=BORUTA_TREES,
                    source="Additional file 1, Table S8",
                    auto_would_be=BORUTA_TREES_AUTO_WOULD_BE),
        table_s4=dict(listed=TABLE_S4_EHT_LR, **s4),
        prepare_report=json.loads((D / "prepare_report.json").read_text()),
    )
    dAB = out["balanced_accuracy"]["A"] - out["balanced_accuracy"]["B"]
    out["interaction_balanced_accuracy"] = dAB - (
        (out["balanced_accuracy"]["A"] - out["balanced_accuracy"]["C_qnorm"]) +
        (out["balanced_accuracy"]["A"] - out["balanced_accuracy"]["C_sdfilter"]))
    (ROOT / "studies/N0272/results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
