# N0080 — positive control for the audit machinery

An Exploratory Seven-Gene Expression Signature Obtained from Vasculogenic Mimicry-Related Genes
Stratifies Prognosis in Cervical Cancer. *International Journal of Molecular Sciences* 2026;
doi:10.3390/ijms272210482; PMC13802349.

**This study is run as a positive control, not as a contributed finding.** The authors published the
apparent estimate, a fully nested estimate and a bootstrap-corrected one side by side, and released the
code that produced all three. If the audit's condition set is right, it must land on their numbers.

## What the authors did

290 TCGA-CESC patients (71 deaths), 187 of 190 vasculogenic-mimicry genes present in the UCSC Xena
HiSeqV2 matrix. Gene-wise z-score across the cohort, a univariate Cox screen at P < 0.05 (28 genes), a
LASSO-penalised Cox fit at λ = 0.070 chosen by ten-fold cross-validation with the one-standard-error
rule (seven genes), and a multivariable Cox model on those seven.

> "Its apparent C-index of 0.752 fell to 0.655 under fully nested cross-validation and 0.671 after
> bootstrap correction" — Abstract

> "Because this value is estimated on the same patients used to select the genes and to fit the
> coefficients, we separated the two sources of optimism." — 2.3

Section 2.3 also reports a middle scheme: "A simpler scheme, in which only the penalised regression was
refitted in each training fold, gave 0.665 ± 0.098; the paired difference between the two schemes … was
−0.009 (95% CI −0.034 to 0.016)".

Leak classification (all E1, all from the paper's own text): **L1** the univariate Cox screen on the
whole cohort, **L2** the gene-wise z-score across the whole cohort, **L6** the penalty chosen by
cross-validation in the full cohort and then held fixed. The 190-gene candidate list is an external
reference and is *not* a leak; nor is the median dichotomisation, which is used only for the
Kaplan–Meier display.

## How the conditions map onto the authors' arms

This is the part worth stating precisely, because the mapping is not the obvious one. Under the plan's
definitions the estimator is always refitted inside the outer fold, so:

| plan condition | what it is | the authors' name for it |
|---|---|---|
| **A0** | no split at all: everything fitted on all 290 patients and scored on them | the **apparent** C-index, 0.752 |
| **A** | the paper's order of operations: z-score, screen and λ from the whole cohort, the penalised fit refitted in each training fold | their **Arm P**, the "simpler scheme" of §2.3, 0.665 |
| **B** | every fitted step inside the outer training set, λ re-selected by inner ten-fold CV with the 1SE rule | their **Arm N1**, the fully nested estimate, 0.655 |

So condition A is *not* expected to equal the apparent 0.752; A0 is. Their released
`建模_03_完全嵌套CV.py` implements Arm P and Arm N1 explicitly, and their stored results give
apparent 0.7522927449, Arm P 0.6639817880, Arm N1 0.6552392744, Arm N2 (λ.min) 0.6730679126 and
bootstrap-corrected 0.6710729434.

## Agreement

| quantity | authors | here |
|---|---|---|
| apparent C-index (A0) | 0.7522927449378007 | **0.7522927449378007** |
| published apparent | 0.752 | 0.752293 |
| Arm P / condition A, fold mean over 50 folds | 0.6639817880077683 | **0.6639817880077684** |
| published "simpler scheme" | 0.665 ± 0.098 | 0.6640, fold SD 0.111 |
| Arm N1 / condition B, fold mean | 0.6552392743582781 | 0.6580 |
| published nested | 0.655 | 0.658 |

**A0 reproduces the apparent estimate to all sixteen digits, and condition A reproduces the authors'
Arm P to all sixteen digits.** Condition B lands 0.28 pp above their Arm N1; that residual is the inner
λ grid, which is this audit's nine-point grid rather than glmnet's own data-dependent λ path.

Further anchors, all independent of the C-index:

* The univariate Cox screen against **Supplementary Table S10** (`screen_check.py`, `screen_check.json`):
  187 of 187 genes, largest hazard-ratio difference **5.1e-5**, largest difference in log10 P **2.6e-4**,
  **187/187 selection agreement**, 28 selected here and 28 in Table S10.
* The LASSO at λ = 0.070 selects exactly ITGA5, WNT3A, VEGFA, BCL2, CD177, ROCK2, NFATC3 — the published
  signature. λ = 0.045 gives 13 genes and λ = 0.10 gives 2, both as the paper states.
* Cohort assembly: 290 patients, 71 deaths, radiotherapy 179 yes / 77 no; 190 candidate symbols of which
  187 are in the matrix; no missing values in the expression block.

The verdict is therefore **reproduced**, fidelity **F1** (the authors' data, from the same public URL,
and their own released procedure). Two deviations are recorded: their scripts carry absolute Windows
paths and are not runnable as-is, so the procedure is transcribed into `pipeline.py`; and the gene list
is taken from Supplementary Table S1 rather than from `VMRGs_genecards.csv`, which the archive does not
redistribute.

## Conditions

Ten-fold cross-validation, five repeats (50 folds in total, the authors' own scheme), seeds
20261011–20261015 — their `BASE_SEED + rep`. Five repeats rather than twenty: one inner-λ condition takes
about 2000 s a seed, far past the plan's ten-minute rule (§6).

| condition | pooled OOF C-index | fold mean | SD over folds | SD over seeds | candidate genes |
|---|---|---|---|---|---|
| A | 0.6601 | 0.6640 | 0.111 | 0.0238 | 28 |
| B | 0.6454 | 0.6580 | 0.122 | 0.0174 | 30 |
| C_zscore | 0.6597 | 0.6640 | 0.111 | 0.0238 | 28 |
| C_screen | 0.6480 | 0.6525 | 0.116 | 0.0247 | 30 |
| C_lam | 0.6537 | 0.6640 | 0.123 | 0.0085 | 28 |
| K_zscore | 0.6457 | 0.6580 | 0.122 | 0.0174 | 30 |
| K_screen | 0.6534 | 0.6640 | 0.123 | 0.0085 | 28 |
| K_lam | 0.6479 | 0.6525 | 0.116 | 0.0247 | 30 |
| A0 (no split) | 0.7523 | — | — | — | 28 |
| D (Cox on age, stage, radiotherapy, in-fold) | 0.5924 | — | — | 0.0090 | — |

**Δ (A − B) = +0.0147 C-index, 95% paired-bootstrap CI (−0.0436, +0.0709)** on the pooled
out-of-fold predictions; +0.0060 on the fold means. Per seed: +0.021, +0.004, +0.033, −0.008, +0.023.
Interaction −0.0040.

Per-step contribution, read off the pooled values:

* **L1, the univariate Cox screen: 0.0121 of the 0.0147.** Correcting it alone (`C_screen`) gives 0.6480,
  within 0.003 of B; adding it back alone (`K_screen`) gives 0.6534, recovering 0.0080. Screening inside
  the fold also *widens* the candidate set, from a fixed 28 to a median of 30 (range 23–40 across folds),
  because the P < 0.05 threshold is applied to 261 rather than 290 patients.
* **L6, the penalty: 0.0064.** `C_lam` 0.6537, `K_lam` 0.6479. Choosing λ by inner cross-validation
  almost halves the spread of the fold means across seeds (0.0085 against 0.0247), i.e. it buys stability
  at a small cost in level.
* **L2, the gene-wise z-score: 0.0004.** `C_zscore` 0.6597 against A's 0.6601, `K_zscore` 0.6457 against
  B's 0.6454. Standardising across all 290 patients instead of the training 261 is worth nothing here,
  which is what one expects of a location-scale step on 290 samples.

## Conclusion

**Maintained** (plan §9). Δ = +1.47 pp is below the 2 pp "no change" threshold; the interval is 11.5 pp
wide, inside the 20 pp inconclusiveness bound, and includes zero; A0 reproduces the published value
exactly. The ladder's second attenuation clause does not fire either: against the clinical baseline D
(0.5924, a Cox model on age, FIGO stage and radiotherapy with nothing learned from the expression matrix),
condition A's margin is 6.8 pp and condition B's is 5.3 pp, well over half.

That verdict is the expected one and the reason for running this paper. The optimism in this analysis is
almost entirely the A0 − A gap of **8.8 pp** — the difference between scoring the patients the model was
fitted on and not doing so — and the authors measured and published that gap themselves. Once the
estimator is refitted out of sample, moving the remaining three fitted steps inside the fold changes
little. The paper is not a source of a previously unreported difference; it is evidence that the
condition set, the fold machinery and the C-index path in `scripts/rba4` reproduce an independently
published leakage decomposition to sixteen significant figures.

## Compute

40 condition×seed jobs on six workers, plus condition D (added afterwards, in `baseline.py`, because the
condition set takes 2.5 hours; the folds, seeds and scoring are identical and its rows are appended to the
metrics file under their own model name so the A/B rows are untouched). The four fixed-λ conditions take about 25 s a seed; the four
inner-λ conditions about 2000–2250 s a seed on a machine at load ~180. About 2.5 hours in total. The
vectorised Efron partial-likelihood solver in `pipeline.py` (`cox_univariate`) is ~79× faster than
looping `lifelines` over the 187 genes and agrees with it to 2e-4 in the coefficient
(`tests/test_N0080.py`).

## Paths

```
studies/N0080/prepare.py         HiSeqV2 + clinical matrix + Table S1/S10 -> /data/rba4/processed/N0080/{expr,surv}.pkl
studies/N0080/pipeline.py        ZScoreImpute, CoxScreen, LassoCox, cox_univariate
studies/N0080/run.py             A0, A, B, C_*, K_*
studies/N0080/screen_check.py    the univariate screen against Supplementary Table S10
studies/N0080/screen_check.json
studies/N0080/baseline.py        condition D, the clinical Cox baseline, on the same folds and seeds
studies/N0080/baseline.json
studies/N0080/results.json
studies/N0080/published_table_s10.csv, studies/N0080/published_vmrg_symbols.txt
tests/test_N0080.py              contract of the three custom steps and of the leaky/corrected switch
results/reproduction/N0080_metrics.tsv
results/predictions/N0080.tsv.gz
/data/rba4/raw/N0080/            the untouched downloads, including the extracted Supplementary_Code.zip
```
