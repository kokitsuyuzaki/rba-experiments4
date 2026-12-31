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

## The experiment
Conditions follow the plan: **A** is the paper's order (z-score and screen fitted on all 487 patients, Elastic Net
Cox refitted inside each fold), **B** puts both learned steps inside the outer training set, **C_step** moves one
step inside, **K_step** leaves one step leaking, **D** is the clinical/molecular Cox baseline, and the
`*_fdrchoice` pair adds the FDR threshold as a tuned parameter — leaky (chosen on the reporting cross-validation,
as the paper does) in `A_fdrchoice`, honest (chosen in a 3-fold inner loop) in `B_fdrchoice`. Five repetitions of
10-fold cross-validation, identical folds across conditions, Harrell's C-index on pooled out-of-fold risk scores,
plus the Integrated Brier Score the paper also reports.

| condition | C-index, canonical_noamp | C-index, nodisease |
|---|---|---|
| published | 0.800 (Model 1B) | 0.797 |
| **A** (paper's order) | **0.735** | **0.757** |
| **B** (nothing leaks) | **0.624** | **0.631** |
| C_screen (screen inside the fold) | 0.624 | 0.630 |
| C_scale (z-score inside the fold) | 0.736 | 0.756 |
| K_screen (only the screen leaks) | 0.736 | 0.756 |
| K_scale (only the z-score leaks) | 0.624 | 0.630 |
| A_fdrchoice (threshold chosen on the reporting CV) | 0.741 | 0.759 |
| B_fdrchoice (threshold chosen in an inner loop) | 0.635 | 0.638 |
| D (clinical/molecular Cox, no genes) | 0.658 | 0.623 |
| published baseline | 0.690 (Model 1A) | 0.633 |

### Reproduction
On `nodisease`, the covariate set the paper itself reports separately, **A = 0.757 against the published 0.797**
(4.0 pp) and **D = 0.623 against the published baseline 0.633** (1.0 pp): both inside the plan's 5 pp band, so
**reproduced**. On `canonical_noamp` A = 0.735 against 0.800 is 6.5 pp, **partial**, which is the expected cost of
the two missing covariates (MYC and MYCN amplification). The reproduction is F3 — the text alone, with assumptions
for the Elastic Net mixing parameter, the inner tuning scheme and the exact screening statistic.

### What the correction changes
**A − B = 0.111 (canonical_noamp), 95% paired bootstrap CI [0.080, 0.152]; 0.126 (nodisease), [0.094, 0.164].**
Eleven to thirteen points of C-index — far above the plan's 2 pp threshold, and the interval is nowhere near zero.
The Integrated Brier Score moves the same way: 0.146 to 0.181 and 0.143 to 0.182 (lower is better).

Per-step attribution is unambiguous. `C_screen` lands on `B` and `K_screen` lands on `A` to within 0.001; `C_scale`
lands on `A` and `K_scale` on `B`. The whole effect is the screen; the cohort-wide z-scoring contributes nothing
(the Elastic Net standardises internally anyway), and the interaction term (A−B) − Σ(A−C_i) is 0.001 — additive.
The L6 threshold choice adds a further half point on its own: letting the reporting cross-validation pick the FDR
(`A_fdrchoice` 0.741 / 0.759) beats fixing it at the paper's 6% (`A` 0.735 / 0.757), and the gap between
`A_fdrchoice` and `B_fdrchoice` is 0.106 / 0.116.

Why the screen matters so much is visible in the gene sets. At 6% FDR the all-sample screen keeps 424 genes
(771 without LCA); inside the folds the count swings from 66 to 816 (144 to 1315) and the average Jaccard overlap
with the all-sample set is only **0.47** (0.54). The "stable pool of candidate predictors" is not stable: it is
largely a function of which patients happen to be in the data.

### The claim does not survive
The paper's claim is comparative — "Model 1B showed clearly improved predictive performance relative to Model 1 A,
with a higher C-index (0.800 vs. 0.690)". Reproduced in the paper's own order, that improvement is there:
**A − D = +0.076 [0.009, 0.143]** on canonical_noamp and **+0.134 [0.067, 0.201]** on nodisease. Evaluated without
the leak it disappears: **B − D = −0.034 [−0.107, 0.029]** and **+0.008 [−0.069, 0.079]**. On the covariate set
closest to Model 1B the honest signature is nominally *worse* than the clinical baseline it was supposed to beat,
and on both sets the interval covers zero. The IBS agrees (B 0.181 against D 0.155; 0.182 against 0.160).

By the plan's ladder this is **Reversed**: the direction of the reported comparison does not hold once the gene
screen is fitted inside the folds. The gene signature's apparent value was the screen having seen the outcomes of
the patients it was later scored on.

### What could not be done
- **MYC and MYCN amplification** are not in any public table of this cohort, so Model 1 could not be reproduced
  exactly; `nodisease`, which the paper reports without them, is the clean anchor (`DATA_NONPUBLIC`).
- **No code was released** (`CODE_MISSING`), so the screening statistic, the Elastic Net mixing parameter and the
  inner tuning scheme are reconstructions from the text, and the gene counts at a given FDR do not match (42/424
  against 15/146). That gap is reported, not tuned away; it does not touch the A-versus-B comparison, which uses
  the same screen in both arms.
- **5 repetitions instead of 20**, because one repetition of the nested condition exceeds ten minutes on a heavily
  shared machine (plan section 6 permits this and requires it to be recorded). The paired bootstrap that carries
  the uncertainty is over samples, not repetitions, so this does not widen the intervals.
