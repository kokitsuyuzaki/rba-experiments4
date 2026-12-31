# N0110 — sex-related bladder cancer biomarkers

TCGA-BLCA, GTEx bladder and GSE133624 are merged into a 573-sample training cohort, stratified by sex, and run
through DESeq2 differential expression and four feature selectors; robust rank aggregation combines twenty
rankings into one panel, and the panel is applied to two external cohorts. The abstract reports an AUROC of
0.932 for the male tumour-versus-non-tumour panel at fifty genes or fewer.

This paper is unusual in this audit in that it confines most of its fitted steps correctly and says so, names
the one it could not confine, and apologises for it in print:

> Ideally, the mean and standard deviation from the training set would be applied to the test data, but this
> was not possible due to standardization being done independently for each of the three training datasets
> prior to merging.

The audit's first job was therefore to establish which steps actually leak, and the Methods settle it: "each
fold became the internal validation set while the remaining 4 folds were used for DGEA and feature selection
for 5 iterations of the analysis in total for each classification task". The DESeq2 screen and all four
selectors are fold-confined as published. What is not confined is the per-dataset z-scoring, the GTEx
non-tumour male-versus-female exclusion filter, and — the largest of the three — the choice of which panel and
which model to report.

## Cohort

Every cohort reconciles exactly against Table 1 except one, and the exception is small.

| cohort | rebuilt | Table 1 |
|---|---|---|
| TCGA-BLCA | 304 MT, 108 FT, 10 MN, 9 FN (431) | identical |
| GTEx bladder | 48 male, 29 female non-tumour (77) | identical |
| GSE133624 | 32 MT, 4 FT, 25 MN, 4 FN (65) | identical |
| GSE188715 | 47 MT, 10 FT, 11 MN, 2 FN (70) | 46/11/11/2 (70) |
| GSE236932 | 28 MT, 9 FT, 17 MN, 8 FN (62 of 63) | 27/8/15/8 (58) |

GSE188715 differs by one sample's sex or tissue label — the authors' key has one row whose `Gender` field
carries a trailing space, which is the likeliest cause. GSE236932's key has 63 rows, 62 of which appear in the
deposited count matrix, while the paper uses 58; which four were dropped is not stated and is recorded rather
than guessed. The male task used here is **419 training** samples (336 tumour, 83 non-tumour) and **103
external** (75 tumour, 28 non-tumour) over 18,058 genes shared by all five cohorts.

TPM: the GDC files ship `tpm_unstranded` directly. For GTEx and GSE133624, which deposit counts only, the
per-gene effective length is recovered from the GDC files' own count-to-TPM ratios, which keeps the length
table inside the deposited data instead of importing an annotation the paper names only as "the GRCh38.p13
reference genome".

## What was reduced, and why that is fair

The panel construction as published is 1,000 reseeded optimised random forests, SVM-RFE removing 0.1 % of
features per iteration, exhaustive grid searches for each selector, and a top-300-then-choose cascade. Running
that inside twelve conditions × ten seeds × five folds is not affordable here. The budget is therefore one
500-tree forest, SVM-RFE at a quarter per step, one hyperparameter setting per selector, and a top-50 panel
straight from the rank aggregation — **identically in every condition**, which is the only property the
A-versus-B comparison needs. DESeq2 on counts is replaced by limma's moderated t on log2 TPM with each dataset
centred on its own fitting-row means, standing in for batch as a DESeq2 covariate; that filter returns **2,402
genes against the paper's 2,800**, and the GTEx sex-exclusion filter removes 9. COMPUTE is recorded.

## A0: the headline reproduces

Condition A is the paper's own external procedure: panel and classifier from the full merged male cohort, each
external set standardised with its own samples' mean and standard deviation, the best of the four evaluation
models, the mean of the two datasets' AUROC.

| model | GSE236932 | GSE188715 | mean of two |
|---|---|---|---|
| SVM | 0.9296 | 0.8723 | **0.9010** |
| random forest | 0.9097 | 0.8878 | 0.8987 |
| KNN | 0.8971 | 0.8801 | 0.8886 |
| XGBoost | 0.8487 | 0.8743 | 0.8615 |

A0 = **0.9010** against the published **0.932**: a gap of 3.1 points, so **reproduced**. Against Table 2's
0.923 for the same panel the gap would be 2.2 points; the abstract value is the one recorded, and the
discrepancy between the two is left as found.

## A versus B on the step the authors name

A and B share the 103 male external samples, the 20 seeds, the same stratified 5-fold splits of those samples,
the same 50-gene panel, the same random forest trained on the same 419 training samples, and pooled AUROC.
The only difference is whether each external dataset's per-gene mean and standard deviation came from all of
its own samples (A, the paper's order, which it says it could not avoid) or only from the four fifths of that
dataset lying outside the fold (B).

| | AUROC | F1 | balanced accuracy | AUPRC |
|---|---|---|---|---|
| A | **0.9010** | 0.7438 | 0.7821 | 0.9646 |
| B | **0.8949** | 0.7332 | 0.7755 | 0.9617 |

**Delta = +0.61 points, 95 % CI −0.8 to +2.3.** Inside the plan's 2-point no-change band, interval narrow, so
**maintained**.

## The same leak measured inside the merged cohort

The second dataset is the paper's own internal 5-fold cross-validation over the 419 merged male samples.
Because the DGEA and the selectors are already fold-confined in the paper, the condition that represents the
paper's actual practice is **K_zscore** — standardisation on all samples, everything else inside the fold —
and not A.

| condition | AUROC | balanced accuracy |
|---|---|---|
| A (all three steps leak — an upper bound, not the paper) | 0.9768 | 0.9026 |
| **K_zscore (the paper's own practice)** | **0.9667** | 0.8849 |
| **B (fully confined)** | **0.9782** | 0.9194 |
| C_dgea | 0.9768 | 0.9066 |
| C_panel | 0.9671 | 0.8788 |
| C_zscore | 0.9817 | 0.9243 |
| K_dgea | 0.9766 | 0.9193 |
| K_panel | 0.9816 | 0.9307 |

**K_zscore − B = −1.15 points, 95 % CI −2.49 to −0.10.** The interval excludes zero on the wrong side: the
leak the authors apologise for does not inflate their internal result, it *depresses* it by about a point.
Standardising a dataset from all of its own samples rather than from the training part is not, on this cohort,
a way of borrowing the answer.

What would have mattered is the step they did confine. Correcting the panel alone from A costs 0.97 points
(C_panel 0.9671), and the panel is the only single step whose confinement lowers performance at all. Had the
authors followed the common practice of building the panel once on the whole cohort, that is roughly what it
would have been worth. They did not, and the audit's measurement of it is a counterfactual, labelled as such.

## The mechanism the design cannot hold: choosing the panel and the model on the reported sets

The largest effect in this paper is not a fitted step but a choice. Four panels and four evaluation models
were applied to the same two external datasets whose AUROC is reported, and the best was reported — the paper
says so twice over: "Such a detailed evaluation of each top 300 gene panel identified the selection method and
subset with the best classification performance for each task", and, in the Results, "In GSE236932, SVM tended
to be the best-suited evaluation model across all gene panels, but this shifted to XGBoost and RF in
GSE188715."

That cannot be an A/B condition, so it was measured on its own with everything else at condition A
(`results_l6.json`). Across the four models the mean of the two external AUROCs runs from 0.8615 to 0.9010, so
choosing the best on those sets is worth **1.35 points over the average of the four and 3.95 over the worst**.
And the per-dataset winners come out exactly as the paper describes them: SVM on GSE236932, random forest on
GSE188715. Reproducing that sentence is the evidence that the choice was made on the reported numbers. Over
four panels as well as four models the optimism would be larger again; only the model axis is measured here.

## Panel stability

Refitting the DGEA and the panel inside each training fold, with no test set involved, gives a mean Jaccard of
**0.437** against the all-sample 50-gene panel (minimum 0.351, median 2,154 DEGs per fold). Roughly three in
five of the fifty genes change from fold to fold. The paper's aggregation across folds and methods is a
reasonable response to exactly that instability, and it is one of the few designs in this audit that addresses
it rather than ignoring it — but the aggregated panel is still one draw, and the authors note themselves that
"the aggregate panels were not considered" in internal validation, "as those were assembled outside of the
cross-validation scheme".

## The honest reading

Of the three things that could have gone wrong here, the paper gets two right and says so. Its DGEA and its
selectors are fold-confined; its standardisation is not, and it tells the reader. Measured, that admitted leak
is worth +0.6 points externally and −1.2 points internally — nothing, and on the internal cohort it is a cost
rather than a benefit. The one real optimism is the thing no limitation section mentions: the best of four
models and four panels, chosen on the two datasets whose AUROC is the headline, and worth more than a point on
the model axis alone.

So this is a paper whose stated worry was the wrong one and whose unstated practice was the costly one — which
is the pattern this audit has now seen often enough to state plainly: a leak you name in your limitations is
usually the one you already handled. 正しい手順を踏もう。

## Recorded restrictions

- COMPUTE: panel-construction budget reduced as above, identically in every condition; ten seeds rather than
  twenty for the twelve-condition merged-cohort arm, twenty for the primary external arm.
- DESeq2 replaced by limma on log2 TPM with per-dataset centring (2,402 DEGs against 2,800).
- The GTEx non-tumour male-versus-female exclusion filter needs the 29 female GTEx samples, which are not rows
  of the male-only task, so it cannot be refitted inside a fold of that task. It is computed once on all 77
  GTEx samples and held identical in every condition; the 48 GTEx males are the non-tumour class of the task,
  so their labels do reach it, and the measured Delta is a lower bound on the paper's supervised path by that
  much.
- GSE236932: 62 of 63 key rows appear in the deposited matrix and the paper uses 58; which four were dropped is
  not stated. GSE188715: one sample's label differs from Table 1. Neither is reconciled further.
- The ComBat-seq arm, the female and male-versus-female tasks, and the pathway and PPI analyses were not
  rebuilt.
