# N0070 — the selection step reproduces exactly, and it is worth nothing

## The claim

> "The predictive performance of machine learning models on testing set … In eutopic endometrial tissue …
> LASSO 0.75 | 0.765 | 0.6 | 0.867 | 0.76 | **0.846**"
> (Table 2: sensitivity, specificity, PPV, NPV, accuracy, AUC)

Four models — binary logistic regression, LASSO, SVM-RFE and XGBoost — are trained on a 125-sample
eutopic endometrial cohort (85 endometriosis, 40 control; GSE25628 + GSE51981, paper Table 1) and scored
on a 20 % test set. The abstract gives no number, so by the plan's section 5 the representative value is
the highest eutopic testing AUC in Table 2, 0.846, which LASSO and XGBoost share.

## What is fitted before the split

Three learned steps run over all 125 arrays before the 80/20 split is ever drawn. The paper never says so
in one sentence; the order is fixed by where each step appears in the Methods, and by the Results, which
report both selection counts as cohort-level numbers. Evidence level **E2**.

**qnorm (L2)** — Methods, *Data collection, pre-processing and normalization*:

> "Subsequently, the 'affy' package in R software (version 4.3.0) was applied to conduct multi-array
> analysis (RMA) background correction, complete log2 transformation, quantile normalization, and median
> polish algorithm summarization."

RMA's quantile normalisation takes its reference from the mean sorted intensity vector of every array in
the batch, and its median-polish summarisation fits each probeset's probe affinities across every array.
Both cross the split. RMA's other half — the convolution background correction and the log2 — is per
array and is left in place in every condition.

**degs (L1)** — Methods, *Identification of DEGs* and *Screening for disulfidptosis-related DEGs*:

> "Specifically, DEGs in EMs patients were screened by the R "limma" package with a threshold of P-value
> < 0.05 and |log2 fold change (FC)| >1."

> "we overlapped the disulfidptosis-related genes with DEGs in eutopic and ectopic endometrium tissues of
> EMs, separately (P < 0.05 and |log2FC)|>0.2, which were designated as the disulfidptosis-related DEGs."

**corfilt (L2)** — Methods, *Construction of disulfidptosis-related diagnosis model based on machine
learning*, immediately before the split is introduced:

> "To further conduct the multivariable DEGs selection, we first eliminated the high mean absolute
> correlation of DEGs by using the correlation matrix method. For each DEGs, the mean absolute correlation
> based on the pair-wise correlations was calculated. If a pair-wise correlation was > 0.7, the DEGs with
> greater absolute correlation were removed by using the caret package in R"

> "In addition, the datasets were divided into a derivation set and a testing set according to the ratio
> of 80% and 20%. Model training and hyperparameter tuning were conducted on the derivation set (80%)."

The hyperparameter search is *not* one of the audited paths: the paper puts it inside the derivation set,
and so does every condition here (the tuning lives inside `LogisticRegressionCV` and `RFECV`, which see
only the rows they are fitted on). The one thing that moves between conditions is which arrays the three
fitted steps saw.

## Getting the paper's own intermediate results out of its supplement

The paper never lists the disulfidptosis gene universe, citing "previous studies [6, 20–23]". Two
supplementary files, fetched from the publisher, make the chain checkable anyway:

* **Supplement Table 1** ("Immune localization of EMs signature genes") names 22 genes and marks each as a
  eutopic and/or ectopic disulfidptosis-related DEG. They split **20 eutopic / 16 ectopic** — exactly the
  paper's "we obtained 20 and 16 disulfidptosis-related DEGs in eutopic and ectopic endometrial tissue,
  respectively". Those 22 are the assumed 24-gene universe minus NDUFA11 and MYL6.
* **Supplement Figure 1A** is the correlation plot of the eutopic genes *remaining after* the filter, and
  it is labelled: SLC7A11, IQGAP1, LRPPRC, MYH10, NUBPL, GYS1, PDLIM1, ACTB, ACTN4, TLN1 — the **10**.

So the published chain is 24 → 20 → 10 → 7, and three of its four links can be checked gene by gene.

## What reproduces

`prepare.R` reads the CEL files with affy, applies only the per-array background correction and exports
the probe-level PM matrix; `pipeline.py` does the two cross-array steps in Python so they can be refitted
inside a fold. The reimplementation was pinned against the R packages it replaces:

| check | result |
|---|---|
| quantile normalisation vs `preprocessCore::normalize.quantiles` | median relative difference 7e-5 |
| qnorm + median polish vs `affy::rma()` on the same 125 arrays | median 2.3e-4 (U133A 2.0), 9.5e-5 (Plus 2) log2; max 0.019 |
| `find_correlation` vs `caret:::findCorrelation_exact` | identical on all 30 random matrices tested |
| cohort | 125 = 85 + 40, GSE25628 14 + GSE51981 111, exactly Table 1 |
| **disulfidptosis-related DEGs** | **20, gene for gene the supplement's 20; none missing, none extra** |
| after the correlation filter | **9, against the paper's 10; 6 shared** |

Two details were worth getting right. Median polish is order dependent: sweeping the probes first, as affy
does, leaves a 1e-4 discrepancy, and sweeping the arrays first leaves a systematic 0.03 log2 offset. And
the intensities here are heavily quantised — one array has only 8,748 distinct values among 247,899 probes
— so quantile normalisation has to average the reference over tie runs, as preprocessCore does, rather
than use raw ranks.

The one link that does not reproduce is the correlation filter. The paper keeps 10 of the 20; the stated
procedure keeps 9 here, dropping its ACTB, ACTN4, IQGAP1 and LRPPRC and keeping DSTN, MYH9 and NCKAP1
instead. It cannot be a question of which caret branch or which correlation: IQGAP1 and LRPPRC correlate
at 0.738 on this matrix, so any 0.7 filter must drop one of them, and the paper keeps both. Pearson and
Spearman, the all-sample, EMs-only and GSE51981-only matrices, caret's exact and fast branches, and six
probeset-collapse rules were all tried; the best overlap with the paper's ten is 7. Recorded as
`METHOD_UNDERSPECIFIED` for that link and handled by carrying the published ten genes as their own arm,
**A_pub**, rather than by adjusting anything.

## The conditions

20 repetitions of the paper's stratified 80/20 holdout; each test set is 25 samples. Values are the mean
over the 20 repetitions, on the paper's own metric.

| | AUROC | accuracy | published (Table 2) |
|---|---|---|---|
| A_pub — paper's order, paper's ten genes | 0.9221 | 0.848 | — |
| **A** — paper's order, procedure's nine genes | **0.8842** | 0.834 | 0.846 / 0.76 |
| **B** — all three steps inside the derivation set | **0.9107** | 0.838 | |
| C_qnorm | 0.9022 | 0.844 | |
| C_degs | 0.8846 | 0.818 | |
| C_corfilt | 0.9074 | 0.844 | |
| K_qnorm | 0.9074 | 0.832 | |
| K_degs | 0.9129 | 0.842 | |
| K_corfilt | 0.8945 | 0.820 | |

All four models agree in sign:

| model | A | B | A − B | published AUC |
|---|---|---|---|---|
| LASSO | 0.8842 | 0.9107 | −0.0265 | 0.846 |
| BLR | 0.8982 | 0.9059 | −0.0077 | 0.809 |
| SVM-RFE | 0.8941 | 0.9022 | −0.0081 | 0.816 |
| XGBoost | 0.8717 | 0.8691 | +0.0026 | 0.846 |

## Reproduction

**reproduced.** A_pub, the closest rerun of the published model, gives 0.9221 against the published 0.846.
That gap alone is 7.6 pp, which the plan's 5/10 pp bands would call *partial* — but the plan also counts a
published value that falls inside A0's 95 % interval as reproduced, and across the 20 draws A_pub spans
[0.826, 0.993]. Condition A, the procedure rerun with the genes it yields itself, gives 0.8842, 3.8 pp
away, which is reproduced on the plain 5 pp rule as well. Nothing was tuned towards either number.

The gap is not mysterious, and it is the most useful thing this paper's design shows. A 20 % test set of
125 samples is 25 people. Across the 20 draws, A_pub's AUROC runs from 0.809 to 1.000 with a standard
deviation of 0.048, and condition A's from 0.676 to 1.000. The paper reports one draw. Its 0.846 is an
ordinary member of that distribution, and so would 0.95 have been.

## What the correction does

Delta = A − B = **−0.0265 AUROC**, that is, the corrected arm is *better*; the plan's sample-level paired
bootstrap gives **[−0.1755, +0.0703]**.

Applying the plan's section 9 in order: the claim is recomputable, so not *Not assessable*; A0 reproduced,
but the interval above is 24.6 pp wide and contains zero, which is the plan's second trigger for
**Inconclusive**, and the rule stops there.

That verdict should be read as "this evaluation design cannot resolve it", not as "the leak might have
been large". The interval is wide because the paper scores 25 people, not because the arms disagree. Every
point estimate is a null or a small gain, in all four models. Taking instead the spread of the 20
repetitions of the paired difference — a different statistic from the plan's, and recorded separately in
`results.json` under `across_seed_delta_auroc` — the mean difference is pinned to [−0.0454, −0.0075]: a
small but consistent *improvement* from doing the preprocessing honestly.

## Which step, and why the supervised one is free

| step | A − C_step (AUROC) | across-seed 95 % |
|---|---|---|
| corfilt (L2, unsupervised) | −0.0232 | [−0.0415, −0.0048] |
| qnorm (L2, unsupervised) | −0.0180 | [−0.0295, −0.0065] |
| **degs (L1, supervised)** | **−0.0004** | [−0.0123, +0.0116] |

Interaction = (A − B) − Σ(A − C_i) = −0.0265 − (−0.0416) = +0.0151.

The supervised step is the one the leakage literature flags hardest — a limma screen fitted on all 125
arrays *and all 125 labels*, the features of the model chosen with the test patients' diagnoses in hand —
and here it is worth four ten-thousandths of an AUROC point. The reason is visible in the selections. The
candidate universe is 23 genes wide and the differences are enormous, so the all-sample labels tell the
screen nothing the derivation set does not already say: across the 20 derivation sets the DEG step's
Jaccard against the all-sample selection is **0.953** (minimum 0.900), and 17 of the 21 genes ever chosen
are chosen in all 20 folds.

The unsupervised filter is the unstable one. Its Jaccard is **0.717** (minimum 0.545), it produces 17
distinct selections in 20 folds, and genes sit on a knife edge — TLN1 is kept in 11 folds of 20, ACTB in 5,
IQGAP1 in 4 — because r = 0.7 falls in the middle of this gene set's correlation distribution. Refitting it
per fold is what moves the number, and it moves it upward.

This is the inverse of the pattern the rest of this audit keeps finding, and it is worth stating plainly:
*supervised selection on all samples is not dangerous in itself; it is dangerous when the selection has
room to overfit.* A screen that picks 20 genes out of 23, at effect sizes this large, has no room. A
screen that picks 3 genes out of 59,197, as in N0203, has nothing but room.

## What is not done

* The ectopic task, and the two Illumina validation cohorts (GSE141549, GSE58178), are not audited; the
  plan's representative-target rule takes the first task, which is eutopic.
* The paper's ten correlation-filtered genes could not be re-derived (`METHOD_UNDERSPECIFIED`).
* The gene universe is an assumption, not a quotation (`METHOD_UNDERSPECIFIED`), corroborated by
  Supplement Table 1 reproducing the paper's own 20 and 16 counts exactly.
* No condition D: the analysis has no covariates to build a simple baseline from. `chance.json` carries
  each arm's own interval and the majority-class rate instead — majority class 0.68 accuracy, and AUROC
  lower bounds of 0.61 (A), 0.71 (B) and 0.73 (A_pub) against a chance level of 0.5, so no arm is anywhere
  near chance and the Reversed test could not have fired even had the rule been reached.
* GSE25628 and GSE51981 are different array designs pooled with no batch correction. That is the paper's
  design, not a leak; it is held identical in every condition and is noted rather than audited.
