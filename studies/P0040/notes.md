# P0040 — gene screening before cross-validation in a pediatric medulloblastoma survival model

## The leak, in the authors' own words
The suspicion was gene selection on all samples before the cross-validation of the survival models. It is there,
it is the paper's central processing step, and the paper states it outright (Methods, "Gene screening and feature
selection using FDR"):

> Because the number of genes greatly exceeded the sample size, screening was conducted on the full cohort as an
> initial dimensionality-reduction step to define a stable pool of candidate predictors prior to model training.
> All subsequent model fitting, hyperparameter tuning, and performance evaluation were performed within the
> cross-validation framework using held-out data.

The Discussion concedes the consequence, though it describes it as modest:

> gene screening was performed prior to cross-validation … consequently, predictive performance may reflect a
> modest degree of optimism.

That is **L1 at evidence level E1**: the screen is a univariate Cox test of each gene against overall survival, so
the survival times and event indicators of every patient who will later be held out are read before the folds are
drawn. There is no released code, so the text is the whole record (`CODE_MISSING`).

Two further paths ride along:

- **L6.** The screening threshold itself (1% to 6% FDR) and the choice among the six survival models were both made
  by looking at the same 10-fold cross-validated C-index and IBS that are then reported: "Using a 10-fold cross
  validation framework, gene subsets selected at each screening proportion were evaluated across all survival
  models. … These metrics were used to identify the optimal screening proportion, the best performing model, and
  the corresponding set of prognostic genes for downstream analysis." The reported 0.800 is therefore the maximum
  of a grid evaluated on the reporting cross-validation, not an estimate of a pre-specified procedure.
- **L2.** Genes are z-scored across the whole cohort before modelling. This one is innocuous in practice (the
  Elastic Net standardises internally), and the experiment below confirms it contributes nothing.

## Getting the matrix that goes *into* the screen
The paper takes its data from GlioVis, which needs a login, so the audit went to the primary sources instead: the
GEO accession **GSE85217** (Cavalli et al. 2017, 763 medulloblastomas, 21,641 genes, the supplementary
subtype-study matrix) together with Table S1 of that paper (`mmc2.xlsx`, PII S1535610817302015) for age, sex,
histology, metastatic status, subgroup, vital status and overall survival. Restricting to patients under 21 with
complete subgroup, metastasis, vital-status and survival fields gives **exactly 487 patients**, the paper's cohort
size, and almost every descriptive statistic lands on the published value:

| | ours | paper |
|---|---|---|
| age < 3 | 74 | 74 |
| M+ / M0 | 156 / 331 | 155 / 332 |
| LCA / Classic / MBEN / desmoplastic | 55 / 271 / 14 / 62 | 55 / 271 / 14 / 63 |
| male / female | 315 / 169 | 315 / 169 |
| WNT / SHH / Group 3 / Group 4 | 40 / 115 / 102 / 230 | 40 / 116 / 102 / 229 |
| median follow-up | 4.15 y | "approximately 50 months" |
| deaths | 134 | 128 |

The deaths are the one real discrepancy; everything else is within one patient, which is what rounding and a
single ambiguous record produce. The baseline Cox coefficients also track Table 2 in sign and size.

**What could not be obtained: MYC and MYCN amplification** (`DATA_NONPUBLIC`). They are covariates in the paper's
Model 1 but appear in neither Cavalli Table S1 (arm-level calls only) nor Table S4 (subtype-level GISTIC peaks),
and re-deriving them would mean reprocessing 6.2 GB of GSE85212 methylation IDATs with conumee, which is not
installed. Two covariate sets are therefore run and reported side by side: `canonical_noamp` (age group,
metastasis, canonical subgroup, LCA), the closest reproducible form of Model 1B, and `nodisease` (without LCA),
which is *exactly* the paper's own "Model without histology (LCA) and MYC/MYCN amplification" and so has a directly
comparable published value.

## Validating the screen
The paper's screen is "univariate Cox" adjusted for the clinical covariates. Running 21,641 separate `coxph` fits
per fold per condition is not affordable, so the audit uses the Rao score test of each gene added to the covariate
model, vectorised over all genes with the nuisance coefficients profiled out. Against R's `survival::coxph` Wald
p-values on the full cohort the agreement is tight: **Spearman correlation of log p 0.99999** and **Jaccard 0.967**
(canonical) / **0.972** (nodisease) for the sets kept at 6% FDR. `tests/test_P0040.py` pins the derivation against
finite-difference gradients and Hessians of the Breslow partial likelihood.

**A gap that was reported, not tuned away:** the screen keeps 42 genes at 1% FDR and 424 at 6%, against the
published 15 and 146 (with `nodisease` covariates, 131 and 771). The direction is exactly what omitting MYC and
MYCN amplification predicts — both are strongly prognostic in the paper's Table 2 (HR 2.16 and 2.03) and correlate
with expression, so adjusting for them absorbs gene signal. No setting was moved to close it.
