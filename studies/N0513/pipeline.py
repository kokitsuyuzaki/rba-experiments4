"""N0513 (doi:10.1016/j.xcrm.2026.102919): what the deposit contains, what the reported figure is scored
against, and why no condition of the analysis plan can be built for it.

No A, B, C or K condition is run for this paper. This module is the check that says why, in numbers that can
be recomputed from the Zenodo deposit alone, and it is what `tests/test_N0513.py` exercises.

The reported figure. Results, "A simplified signature for assessing the severity of host-microbiome
interaction alterations": "We applied a 5-fold cross-validation scheme to assess the model's accuracy for
cluster 1 identification and calculated a mean classification area under the curve of 0.951". The thing being
identified - cluster 1 of Factor 4 - is not a clinical outcome. It is a label produced by the analysis itself:
MEFISTO is factorised over all discovery samples, Factor 4 is one of its fifteen latent factors, and the
clusters are consensus k-means over that factor.

Three facts, each checkable here:

1. **The target is not deposited.** `clinical_ibis_patient_shared_deid.csv` carries sex, age, Severity, Death,
   Has.HAP, Has.ARDS and comorbidities, and no cluster assignment of any kind. The released
   `fft_risk_train_predict.R` reads the label from a trained model object -
   `sm_ibis = readRDS(file.path(out_dir, "ibis_common_mefisto_2025_slow_with_clusters.rds"))` and
   `clinical <- "cluster_fac4"` - and `MEFISTO_model_figures.R` is where that object is written. Neither that
   object nor any table of cluster memberships is in the Zenodo record, whose nine files this module lists.
   So the labels the 0.951 is scored against cannot be obtained, and condition A0 cannot be run.

2. **The features the tree is scored on are not deposited either**, because they are the MEFISTO *denoised*
   values: `extract_denoised_matrix(sm = sm, ...)` in the same script. The raw inputs are deposited, so a
   factorisation could be refitted - but a refitted factorisation gives a different Factor 4, different
   clusters and therefore a different target, which is not the paper's.

3. **The authors do not project held-out samples onto the trained model; they refit it.** STAR Methods,
   "External cohort validation": "The external validation cohort underwent MEFISTO modeling to obtain denoised
   multi-omic data." A model refitted on the held-out cohort is not an out-of-sample extension of the training
   model, and the factors of two separate fits are not identified with one another in sign, order or scale.
   Section 9 of the instructions asks what the out-of-sample projection is and whether it recovers the
   training coordinates: for the linear part of a MOFA-type model it is the least-squares projection
   Z_new = Y_new W (W'W)^-1, which `rba4.steps.ProjPCA` implements and `projection_recovers_training_scores`
   below verifies on the deposited matrices. It exists; it is simply not what was done, and it cannot be
   applied here because the deposit contains no weight matrix W to project onto.

A fourth obstacle is recorded for completeness. The L2 path the triage quoted - "we performed background
subtraction and channel-based percentile normalisation using the 99.9th percentile of each marker across the
whole dataset" - cannot be varied either, because the deposited cytometry matrix is the output of that step
and not its input; the companion workbook is distributed under the name "Nantes HAP2 DATA NORM.xlsx".
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0513")
SHARE = "deidentified_share/"

#: the nine files of the Zenodo record, as `studies/N0513/downloads.tsv` records them
DEPOSIT = ["Nantes_HAP2_DATA_NORM.xlsx", "deidentified_share.zip", "fft_risk_train_predict.R",
           "MEFISTO_model_figures.R", "MEFISTO_common_features_IBIS_PrevHAP.R", "mixKernel.R",
           "corr_by_effect_metab_micro.R", "procrustes.R", "microbiome_analysis.R"]

#: the five MEFISTO views, as the deposit names them
OMICS = {"metabolome": "ibis_metabolome_mat_deid.csv",
         "microbiome": "ibis_microbiome_mat_deid.csv",
         "cytometry_mfi": "ibis_cytometry_mfi_mat_deid.csv",
         "cytometry_freq": "ibis_cytometry_freq_mat_deid.csv",
         "luminex": "ibis_luminex_mat_deid.csv"}

#: the four cues of the published fast-and-frugal tree (Results, Figure 4A)
CUES = ["CXCR5 membrane expression on B cells", "frequencies of transitional B cells",
        "central memory CD4 T cells", "acetyl tributyl citrate"]

#: words that would name the target in a deposited table, if it were there
TARGET_WORDS = ("cluster", "factor", "fac4", "highrisk", "high_risk", "endotype", "mefisto", "mofa")


def read(name):
    with zipfile.ZipFile(RAW / "deidentified_share.zip") as z:
        with z.open(SHARE + name) as f:
            return pd.read_csv(f)


def cohort():
    """Sample and patient coverage of the deposited discovery matrices, against the paper's own counts."""
    per = {}
    samples = set()
    for k, f in OMICS.items():
        d = read(f)
        s = d["sample"].astype(str)
        per[k] = dict(n_samples=int(len(s)), n_features=int(d.shape[1] - 1),
                      n_patients=int(s.str.rsplit("_", n=1).str[0].nunique()))
        samples |= set(s)
    pat = {s.rsplit("_", 1)[0] for s in samples}
    tp = sorted({s.rsplit("_", 1)[1] for s in samples})
    return dict(per_omic=per, n_unique_samples=len(samples), n_unique_patients=len(pat), timepoints=tp,
                paper_states_discovery="157 discovery patients (652 samples)")


def target_columns():
    """Every column of the two deposited clinical tables that could carry the Factor 4 cluster label."""
    out = {}
    for name in ("clinical_ibis_patient_shared_deid.csv", "clinical_pvh_patient_shared_deid.csv"):
        cols = list(read(name).columns)
        out[name] = dict(columns=cols,
                         candidate_target_columns=[c for c in cols
                                                   if any(w in c.lower() for w in TARGET_WORDS)])
    return out


def released_label_source():
    """The two lines of the released code that say where the label comes from."""
    txt = (RAW / "fft_risk_train_predict.R").read_text(errors="ignore")
    lines = [ln.strip() for ln in txt.splitlines()
             if "with_clusters" in ln or 'clinical <- "cluster_fac4"' in ln]
    written = [ln.strip() for ln in (RAW / "MEFISTO_model_figures.R").read_text(errors="ignore").splitlines()
               if "with_clusters" in ln]
    return dict(read_in_fft_script=lines, written_in_figures_script=written,
                object_present_in_deposit=any("with_clusters" in f for f in DEPOSIT))


def projection_recovers_training_scores(n_components=4, seed=0):
    """Section 9's check, on the deposited matrices: a linear factor model's out-of-sample projection.

    The sample scores of the training rows are recomputed by the same least-squares map that a held-out row
    would go through. If the map is the model's own, the training rows come back unchanged - which is what
    makes it an honest extension rather than a refit. This says nothing about MEFISTO's published factors; it
    establishes only that the projection the instructions ask for is well defined for a model of this family,
    and the point of recording it is that the paper refits the model on the held-out cohort instead.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from rba4.steps import ProjPCA
    d = read(OMICS["cytometry_mfi"]).drop(columns=["sample"])
    X = d.to_numpy(float)
    X = X[:, np.isfinite(X).all(0)]
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    g = np.random.default_rng(seed)
    tr = g.permutation(len(X))[: int(0.8 * len(X))]
    m = ProjPCA(n_components=n_components).fit(X[tr])
    Z_fit = ((X[tr] - m.mu_) / m.sd_) @ m.V_
    Z_proj = m.transform(X[tr])
    held = m.transform(X[np.setdiff1d(np.arange(len(X)), tr)])
    return dict(n_rows=int(len(X)), n_features_used=int(X.shape[1]), n_components=n_components,
                max_abs_difference_on_training_rows=float(np.abs(Z_fit - Z_proj).max()),
                held_out_rows_projected=int(len(held)),
                held_out_scores_finite=bool(np.isfinite(held).all()))


def summary():
    return dict(deposit=DEPOSIT, cohort=cohort(), target=target_columns(),
                label_source=released_label_source(),
                projection=projection_recovers_training_scores(),
                cues=CUES)


if __name__ == "__main__":
    import json
    s = summary()
    (Path(__file__).resolve().parent / "structure_check.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "target"}, indent=1))
    for f, v in s["target"].items():
        print(f, "-> candidate target columns:", v["candidate_target_columns"])
