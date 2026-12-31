# N0513 — the thing being predicted is an output of the steps under test, and it was not deposited

doi:10.1016/j.xcrm.2026.102919, *Cell Reports Medicine*. Reason code **LABEL_MISSING**, with **CODE_MISSING**
and **RAW_MISSING** secondary. No condition A, B, C or K was run. The judgement below, and
`studies/N0513/pipeline.py`, are the deliverable.

A note on identity first: the brief that commissioned this study described N0513 as a pan-cancer multi-omics
paper using BIDIFAC+ and a Bayesian spike-and-slab accelerated failure time model. The accession N0513 in
`literature/triage_441_520.tsv` and in `literature/implementation_queue.tsv` is this paper instead — host-lung
microbiome, MEFISTO and a fast-and-frugal tree. The triage row and the queue agree with each other and with
the downloaded deposit, so the accession was followed and the description set aside. Both are matrix-factorisation
studies, so section 9 of the instructions governs either way, and it is what the projection check below answers.

## What the reported number is

Results, *A simplified signature for assessing the severity of host-microbiome interaction alterations*:

> "We applied a 5-fold cross-validation scheme to assess the model's accuracy for cluster 1 identification and
> calculated a mean classification area under the curve of 0.951"

The thing identified is not a clinical outcome. It is **cluster 1 of Factor 4**: MEFISTO is factorised over
every discovery sample into fifteen latent factors, Factor 4's sample scores are partitioned by consensus
k-means ("repeated 500 times ... with optimal k set to 3 clusters"), and cluster 1 is the partition element
that turned out to be associated with unfavourable outcome. The four cues the tree uses come from per-omic
differential testing of that cluster against the other two, on the model's denoised values, over the same
samples.

## Why no condition exists

**1. The label is not in the deposit.** The released `fft_risk_train_predict.R` sets `clinical <- "cluster_fac4"`
and reads it from `sm_ibis = readRDS(file.path(out_dir, "ibis_common_mefisto_2025_slow_with_clusters.rds"))`.
`MEFISTO_model_figures.R` is where that object is written. The Zenodo record has nine files and none of them is
that object; `studies/N0513/pipeline.py` enumerates all nine, lists all 22 columns of
`clinical_ibis_patient_shared_deid.csv` and all 24 of `clinical_pvh_patient_shared_deid.csv`, and finds no column
whose name contains cluster, factor, fac4, highRisk, endotype, mefisto or mofa. Without the labels there is no
A0 to compare with 0.951.

**2. Refitting the model changes the target, so A and B could not be scored on the same thing.** The per-omic
input matrices *are* deposited, so a factorisation could be refitted inside each fold — that is what the
implementation queue proposed. But a refitted MEFISTO gives a different Factor 4, a different k-means partition
and therefore a different label. Requirement 1 of this audit is that A and B evaluate the same samples against
the same target; here the target is itself a function of the fit scope. That is the same structure as
`studies/S001`, where the tensor's modes were the outcome, and it is not repaired by projecting held-out samples.

**3. The authors do not project held-out samples; they refit.** STAR Methods, *External cohort validation*:

> "The external validation cohort underwent MEFISTO modeling to obtain denoised multi-omic data."

A model refitted on the held-out cohort is not the training model's extension, and the factors of two separate
fits are not identified with one another in sign, order or scale.

Section 9 of the instructions asks for the projection to be stated and checked rather than asserted, so it is.
For the linear part of a MOFA-family model the out-of-sample map is least squares onto the fixed weights,
`Z_new = Y_new W (W'W)^-1`, which `rba4.steps.ProjPCA` implements.
`pipeline.projection_recovers_training_scores` fits it on 163 of the 204 deposited cytometry-MFI samples over
514 finite channels, projects the fitting rows back through the same map, and gets their own scores to a
maximum absolute difference of **0.0** over four components, with the 41 held-out rows projecting to finite
coordinates. So the projection exists and is exact on the training rows for this family of model. It still
cannot be used here, for the plain reason that the deposit contains no weight matrix to project onto — and it
would not rescue the study anyway, because the *label* and not only the features depends on the fit.

**4. The upstream normalisation cannot be varied.** The L2 path the triage quoted —

> "To balance the influence of markers with different dynamic ranges, we performed background subtraction and
> channel-based percentile normalisation using the 99.9th percentile of each marker across the whole dataset"

— is a genuine cross-sample step, and the quoted sentence settles it at E1. But the deposited cytometry matrix
is that step's **output**: the companion workbook is distributed under the name "Nantes HAP2 DATA NORM.xlsx",
and the deidentified matrices are described in the availability statement as the "matrices used for MEFISTO
analysis", which is downstream of the normalisation. `RAW_MISSING` for that path.

MOFA2 and mofapy2 are not installed in either environment, which would have been a further obstacle; it is
recorded last because it is the only one that could have been removed by installing a package.

## What the cohort check did establish

The deposited discovery matrices cover **exactly the paper's 157 patients**, over 383 unique
patient-by-timepoint samples at D0, D4 and D7: metabolome 330 x 1293, microbiome 292 x 497, cytometry MFI
204 x 514, cytometry frequency 204 x 41, Luminex 123 x 34. The paper states "157 discovery patients (652
samples)"; 652 matches neither the 383 unique samples nor the 1153 omic-by-sample rows, and is recorded as
unexplained rather than reconciled by a guess. The four published cues are all nameable in the deposited
matrices, so it is the label and not the feature space that is missing.

## One finding that does not depend on the data at all

The released cross-validation does not re-select the tree. In `fft_risk_train_predict.R` the fold loop takes
`tree_id <- fft$trees$best$train` — the tree chosen by balanced accuracy on **all** the training data — pins its
cue definitions in `def`, and then refits only `make_leaf_prevalence_scorer` inside each fold. The cues, their
directions and their thresholds are constant across the five folds and were chosen with every fold's samples in
hand. So the published 0.951 cross-validates a calibration around a structure that has already seen the
held-out rows. That is recorded as the L6 path at E1 on the released code, and it is true whether or not the
labels are ever deposited.

## Verdict

`Not_assessable`, by the first clause of section 9 of the analysis plan — the claim cannot be recomputed. The
leak classification (L1, L2, L3, L4, L6 at E1) stands on the paper's own sentences and on its own released
code, and is reported; the performance comparison is not.
