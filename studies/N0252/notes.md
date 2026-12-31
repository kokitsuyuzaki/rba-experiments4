# N0252 — ComBat across nine batches, with a split that is by batch

## What the paper does, in one sentence of its own

> "Training and tests sets were treated independently except for batch normalization, which was
> carried out for all patients (including samples collected after d0 and COV- samples) together."
> (STAR Methods > Method details > Machine learning)

and, three sentences earlier in the same paragraph:

> "d0 COV+ patient samples within batches 1-6 made up the training set and d0 COV+ patient samples
> from batches 7 through 9 made up the test set."

So the one step that crosses the split is the one whose unit *is* the split. This is the cleanest E1
case I have seen: the authors name the step, name what it saw, and name what it did not.

## Reproduction (A0)

The Metabolomics Workbench deposit ST001849 carries four analyses — HILIC positive and negative
(105 + 130 = 235 polar metabolites) and reversed-phase positive and negative (314 + 158 = 472 lipids),
707 in all, on 700 plasma samples — exactly the numbers the paper reports. Of these, 322 are d0
samples and 263 are d0 SARS-CoV-2-positive patients, of whom **123 were admitted to the ICU**
(severe) and 140 were not. Batches 1-6 hold **163** of those patients and batches 7-9 hold **100**.
Every one of those five counts is the paper's.

Rerunning the authors' model on that split — top 33% of metabolites by |Pearson r| with severity,
fitted on the training patients only, then `ElasticNet(alpha=10, l1_ratio=0)` on 233 metabolites —
gives a **test AUC of 0.724** against the published **0.72**. Difference 0.4 pp: **reproduced**
(plan §7). Using all 707 metabolites instead gives 0.719, close to the paper's own reduced-predictor
figure of 0.70.

## Why A and B had to move to batches 1-8

The deposited matrix is *downstream of the step under audit*. In log2 space the nine per-batch
metabolite means have a spread of **0.018** against a within-batch spread of **1.015**; the batch
effect that Figure S2A shows in the raw data is gone. The authors' released repository makes the
reason explicit: `notebooks/covid_19_vent_prediction_qTOF_id_features_normalize_data.ipynb` runs
`combat.combat(...)` over every sample and then writes `data[areaCols] <- 2^corrected` to a file named
`*_normalized.csv`, and the deposit carries those back-exponentiated values. A matrix that has already
been ComBat-corrected across all nine batches cannot be the input to a ComBat step that is being
refitted, so for the nine-batch cohort the reason code is `RAW_MISSING`.

The same repository does, however, ship the pre-ComBat peak areas for batches 1-8:
`data/old/QTof-B1-8_pHILIC_HSS_pos-neg_forMPP.csv`, the same 707 metabolites on 616 samples, whose
per-batch means still differ with a spread of **0.677** against 1.009 within. Two checks identify it
as the genuine input:

* applying `rba4.steps.ComBat` to log2 of it reproduces the authors' own
  `QTof-B1-8_pHILIC_HSS_pos-neg_forMPP_normalized.csv` to a **maximum absolute difference of 0.001**
  in log2 units — which also validates the library's ComBat against the implementation the paper used;
* its smallest value is exactly 2.0, the `alt_min` of the authors' `helper.imputeRowMin`.

A and B therefore run on the 227 d0 COV+ patients of batches 1-8 (104 severe), with the remaining 389
samples of that table — longitudinal draws, COV- controls, technical re-injections — available as
context for the correction, exactly as the authors had them. Batch 9 and its 36 patients are out.
This is the paper's own cohort minus one batch, not a different cohort, but it is a deviation and the
primary A - B below is reported for the 8-batch subset.

## The question the batch-wise split forces

`rba4.steps.ComBat` estimates a grand mean, a residual scale, and a location and scale parameter for
each batch. Fit it on the training rows of a by-batch split and the held-out batches have no
parameters at all. There are two defensible things to do, and the paper's own design makes both
available, so both are reported.

**B — leave the held-out batch unharmonised.** With gamma = 0 and delta = 1 the transform reduces to
the identity, so a held-out sample passes through on its raw log2 scale while the training batches are
pulled to the training grand mean. This is the only map that exists for a single new sample arriving
alone, with no batch mates, which is the inductive setting cross-validation is meant to imitate. It is
the honest worst case and the one I take as the primary B, because nothing whatever from the held-out
rows reaches a fitted step.

**B_self — harmonise the held-out batch from its own samples, without their labels.** Every batch in
this study contains samples that are never evaluated: NIST reference injections, COV- controls, the
d3-to-d84 follow-up draws. Fitting ComBat on the training d0 rows *plus* all 389 never-evaluated rows
gives each held-out batch location and scale parameters estimated from its own material, using no
label and no evaluated held-out row. A laboratory that runs a new plate and harmonises it against that
plate's own QC samples is doing precisely this, so it is a legitimate prospective procedure and not a
leak; it is transductive only in the weak sense that it needs a whole batch rather than one sample.
Its one blemish is that a follow-up draw from a patient whose d0 sample is held out contributes to
that batch's parameters — label-free, and one sample among forty, but worth naming.

I would call B_self the correct corrected analysis for this design and B the inductive bound. Both are
in `results.json` and in `results/reproduction/N0252_metrics.tsv`.

## What changed

Pooled out-of-fold AUC, mean over 20 seeds of a 4-fold split that holds out two whole batches at a
time (so that the corrected conditions face the same unseen-batch problem the paper's split creates):

| condition | AUROC | accuracy |
|---|---|---|
| A — ComBat on every sample (= K_combat) | 0.718 | 0.660 |
| B — ComBat on the training rows, held-out batches unharmonised (= C_combat) | 0.741 | 0.678 |
| B_self — ComBat with each batch's own label-free samples | 0.710 | 0.651 |
| D — age and BMI only (the paper's baseline) | 0.662 | 0.645 |

* **A - B = -0.022 AUROC, 95% paired bootstrap [-0.068, +0.033]**. Correcting the leak in the strict
  inductive sense *raises* AUC by 2.2 pp. The interval is wide and contains zero.
* **A - B_self = +0.009 AUROC, [-0.001, +0.021]**. Under the correction I regard as right, the leak is
  worth nine tenths of a percentage point — below the plan's 2 pp "no change" threshold.
* B_self - B = -0.031 [-0.080, +0.025]: harmonising a held-out batch from its own samples is, if
  anything, slightly worse than not harmonising it at all.

There is one leaking stage, so C_combat coincides with B and K_combat with A; both are written out
under their own names and there is no interaction term to report.

By plan §8 the primary |Delta| of 2.2 pp is a change rather than a null, but it is a change in the
*favourable* direction, and by §9 the verdict on the paper's claim (test AUC 0.72) is **Maintained**:
A0 reproduced, |Delta| is far below 5 pp, the interval is 10 pp wide and the proposed model stays well
above the age-and-BMI baseline in every condition.

## Why so little moves

ComBat with no covariates centres each batch on the grand mean. Severity is not evenly spread over
the batches — batch 1 has 10 ICU patients and no non-ICU d0 patients at all, batch 8 has 10 against
25 — so centring a batch removes a little real signal along with the instrument drift. Fitting that
centring with or without the held-out rows changes the estimates by a small amount in a step that is
already a mild, signal-destroying operation. The leak the authors declared is real, and on this data
it costs nothing.

## Not done

* The nine-batch cohort as published: `RAW_MISSING` for the pre-ComBat input (see above).
* The authors' 20-fold model-selection grid over five algorithms. The paper fixed the winner and its
  hyperparameters (ElasticNet, alpha = 10, rho = 0), so by the brief no inner loop was added; the
  search budget is identical in every condition.
* `https://github.com/e-stan/covid_19_analysis/archive/refs/heads/main.zip` 404s (the default branch
  is `master`); the archive was fetched from `codeload.github.com/.../zip/refs/heads/master` instead
  and lives in `/data/rba4/src/N0252/`.
* Worth recording for anyone rerunning this: the released notebook that produced the final figures,
  `covid_19_ICU_prediction_qTOF_id_features_batch1_9_modeling_results_uniform_normalization_reproducible_exclude.ipynb`,
  has the ComBat call commented out (`d_whole_norm = d_whole_imput#combat.combat(...)`) and takes
  `X_train = np.log2(samp_train_int)` straight from the `*_normalized.csv` file. That is not a second
  pipeline; it is the same one, with the correction already baked into the input file.
