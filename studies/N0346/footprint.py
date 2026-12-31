"""N0346: how much of the feature space the 'reliably detected' filter lets the testing datasets decide.

This study is not assessable end to end (see notes.md and meta.yaml: the "X" percentile is unreported and was
hand-tuned, three of the R packages the pipeline names are not installable here, one of the 22 datasets is
absent and one is served with a fifth of its probes, and recursive feature elimination over every baseline
feature for each of a thousand models with an eight-dimensional hyperparameter sweep afterwards is far outside
the compute budget). What *is* measurable without any of those is the footprint of the leaking step itself,
because the filter needs only the expression matrices.

The paper's rule, verbatim:

    "Then, within each gender and disease diagnosis group of a dataset, probes above the "X" percentile of the
     log2 expression scale in over 80% of the samples were deemed "reliably detected"."
    "Any probe labelled as "reliably detected" in any group (based on gender and diagnosis) was taken forward
     for further analysis from all samples within that dataset."
    "Finally, to enable cross-platform probes to be compared, probes were annotated to Entrez gene IDs ...
     Common "reliably detected" probes across all processed datasets ... were extracted from each dataset"

The last step is the leak: the intersection runs over all processed datasets, and ten of the twenty-two are
the independent testing cohort. A probe that the testing data does not reliably detect is removed from the
training data before any model is built, and a probe the testing data does detect survives. Nothing about the
labels is used, so this is an L2 (unsupervised preprocessing) leak and not an L1 one; what it changes is which
features exist, in a way a genuinely new subject could not reproduce - which contradicts the paper's own
design claim that "New subjects could be independently processed and predicted through the same classification
models without using any prior knowledge on gene expression variation of the data used to develop the
classification model".

What this script measures, and what it does not
-----------------------------------------------
It computes each dataset's detected-probe set over a sweep of X (the threshold the paper does not report), and
then, *within each platform family*, compares

    all   = the probes common to every dataset of that family           (the paper's order)
    train = the probes common to the family's training datasets only    (the corrected order)

Restricting to a platform family is what lets probe identifiers be compared without the Entrez annotation that
is not installable here. It therefore under-states the real footprint: the paper intersects across all
twenty-two datasets in gene space, so a testing dataset on one platform also constrains the features of a
training dataset on another. Every number here is a feature-space count. No model is fitted and no performance
figure is produced; `meta.yaml` records no Delta for this paper.

One group per dataset, not one per gender-and-diagnosis group: the per-sample diagnosis and the predicted sex
are what `massiR` and the bespoke group assignment would provide, and neither is available. Taking the whole
dataset as one group makes the filter stricter than the paper's union over groups, so the counts below are a
floor for `all` and for `train` alike, and the comparison between them - which is what the leak is about - is
made on the same footing in both arms.

    python studies/N0346/footprint.py
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

RAW = Path("/data/rba4/raw/N0346")
OUT = Path(__file__).parent / "footprint.json"

#: Table 1's assignment of each dataset to the training or the independent testing set, with its disorder.
#: E-TABM-940 (ALS, training) is not in the directory: ArrayExpress-native, no GEO mirror.
SETS = {
    "GSE63060":      ("train", "AD",  "GPL6947"),
    "GSE6613":       ("train", "AD/PD", "GPL96"),
    "GSE16214":      ("train", "MS",  "GPL570"),
    "GSE41890":      ("train", "MS",  "GPL6244"),
    "GSE38484":      ("train", "SCZ", "GPL6947"),
    "GSE46449":      ("train", "BD",  "GPL570"),
    "GSE46097":      ("train", "CD",  "GPL571"),
    "GSE74143":      ("train", "CD",  "GPL13158"),
    "GSE54837":      ("train", "COPD", "GPL570"),
    "GSE63061":      ("test",  "AD",  "GPL10558"),
    "GSE72267":      ("test",  "PD",  "GPL571"),
    "GSE24427-GPL96": ("test", "MS",  "GPL96"),
    "GSE27383":      ("test",  "SCZ", "GPL570"),
    "GSE38481":      ("test",  "SCZ", "GPL6883"),
    "GSE23848":      ("test",  "BD",  "GPL6106"),
    "GSE59867":      ("test",  "CD",  "GPL6244"),
    "GSE12288":      ("test",  "CD",  "GPL96"),
    "GSE54629":      ("test",  "RA",  "GPL6244"),
    "GSE42296":      ("test",  "RA",  "GPL6244"),
    "GSE42057":      ("test",  "COPD", "GPL570"),
}
#: GSE42057's series matrix carries 12,531 of the platform's 54,675 probes: the submitters filtered it and the
#: paper processed the raw CEL files. It is kept out of the per-family intersections and reported separately,
#: because a truncated probe list would dominate every intersection it entered for reasons that are not the
#: leak.
TRUNCATED = {"GSE42057"}
PERCENTILES = [10, 20, 30, 40, 50, 60]
FRACTION = 0.80     # "in over 80% of the samples"


def read_matrix(path):
    """The expression table of a GEO series matrix: (probe ids, values)."""
    probes, rows = [], []
    with gzip.open(path, "rt", errors="ignore") as f:
        on = False
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                on = True
                next(f)                       # the sample-accession header row
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if on:
                p = line.rstrip("\n").split("\t")
                probes.append(p[0].strip('"'))
                rows.append([np.nan if v in ("", "null", "NA") else float(v) for v in p[1:]])
    return np.array(probes, str), np.asarray(rows, float)


def detected(M, pct, frac=FRACTION):
    """The paper's rule: above the X percentile of the log2 expression scale in over `frac` of the samples."""
    thr = np.nanpercentile(M, pct)
    return np.nanmean(M > thr, axis=1) > frac


def main():
    files = {re.sub(r"_series_matrix\.txt\.gz$", "", p.name): p for p in sorted(RAW.glob("*.gz"))}
    missing = sorted(set(SETS) - set(files))
    per = {}
    for name, (arm, disorder, plat) in SETS.items():
        if name not in files:
            continue
        probes, M = read_matrix(files[name])
        if M.max() > 100:                      # a few series are served on the linear scale
            M = np.log2(np.clip(M, 1, None))
        per[name] = dict(arm=arm, disorder=disorder, platform=plat, n_probes=int(len(probes)),
                         n_samples=int(M.shape[1]),
                         detected={str(x): sorted(probes[detected(M, x)].tolist()) for x in PERCENTILES})
        print(f"{name:16s} {plat:9s} {arm:5s} {M.shape[0]:6d} probes x {M.shape[1]:4d} samples  "
              + " ".join(f"p{x}={len(per[name]['detected'][str(x)]):6d}" for x in PERCENTILES), flush=True)

    fams = {}
    for plat in sorted({v["platform"] for v in per.values()}):
        members = [k for k, v in per.items() if v["platform"] == plat and k not in TRUNCATED]
        tr = [k for k in members if per[k]["arm"] == "train"]
        te = [k for k in members if per[k]["arm"] == "test"]
        if not tr or not te:
            continue                           # a family with no testing dataset cannot show the footprint
        rows = {}
        for x in map(str, PERCENTILES):
            A = set.intersection(*[set(per[k]["detected"][x]) for k in members])
            B = set.intersection(*[set(per[k]["detected"][x]) for k in tr])
            rows[x] = dict(n_common_all=len(A), n_common_train_only=len(B),
                           n_removed_by_the_testing_datasets=len(B - A),
                           fraction_of_train_set_removed=(len(B - A) / len(B)) if B else None,
                           n_in_all_not_in_train=len(A - B))
        fams[plat] = dict(members=members, train=tr, test=te, by_percentile=rows)
        print(f"\n{plat}: train {tr} / test {te}", flush=True)
        for x, r in rows.items():
            print(f"  X={x:>2}  common(all)={r['n_common_all']:6d}  common(train only)="
                  f"{r['n_common_train_only']:6d}  removed by the held-out datasets="
                  f"{r['n_removed_by_the_testing_datasets']:6d} "
                  f"({0 if r['fraction_of_train_set_removed'] is None else 100 * r['fraction_of_train_set_removed']:.1f}%)",
                  flush=True)

    out = dict(
        note="feature-space footprint only; no model is fitted and no performance figure is produced",
        percentiles=PERCENTILES, fraction=FRACTION,
        datasets={k: {a: b for a, b in v.items() if a != "detected"} for k, v in per.items()},
        n_detected={k: {x: len(v) for x, v in d["detected"].items()} for k, d in per.items()},
        families=fams,
        datasets_absent=missing,
        truncated=sorted(TRUNCATED),
        # the keys the brief asks every study to record: here they count probes, not selected features of a
        # model, because no model was fitted
        n_selected_all_samples=None, n_selected_A=None)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT}; absent from the directory: {missing or 'none'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
