# P0417 — Block Forests: what the audit found

## The suspected leak is not there
The step we were sent to test — a variable pre-filter applied to the whole data set before the cross-validation of
the survival models — is **absent**. The paper states the opposite of the suspicion in so many words
("In the case of blocks with more than 2500 variables, we conducted supervised variable selection **on the training
data sets within cross-validation**, selecting the 2500 variables that featured the smallest p-values in univariate
Cox regression", Methods / Study design), and the released code agrees: in every one of the six model wrappers of
`Functions/Functions_AnalysisCluster.R` the univariate Cox p-values are computed on `Xtrain`/`ytrain`, the training
rows of the fold, which were split off ~650 lines earlier. Reason code `LEAK_ABSENT`.

## What is fitted on all samples, and why it could not be tested
Three unsupervised steps do run on the whole cohort before the folds:

| step | where | disclosed |
|---|---|---|
| kNN imputation of the clinical block (`knnImputation(clin, k = 10)`) | `Data/PreprocessingForAnalysis/*_preparation.R:376` | yes, with the overoptimism caveat and a citation |
| cpm filter + TMM + voom of the RNA and miRNA blocks | `Build_RNA_Matrices.R:26-33`, `Build_miRNA_Matrices.R:34-37` | no |
| dropping CNV loci with no event anywhere in the cohort | `Build_CNV_Matrices.R:70` | no |

None of them uses the outcome, so in the vocabulary of the plan they are a departure from the conditions of
inductive evaluation rather than a supervised leak. None could be moved inside the folds either: the matrices that
go into them are, in the authors' own words, "available from the corresponding author upon request", which this
audit is not allowed to do, and the TCGA legacy releases that `Download.R` fetched through TCGAbiolinks 2.10 in 2018
are no longer served in that form. Rebuilding approximate matrices from today's GDC would change the samples, the
counts and the clinical missingness pattern all at once, which is precisely the comparison the plan forbids. Reason
code `DATA_NONPUBLIC`.

## What the released results did allow
Additional file 2 ships every held-out prediction of the comparison study (22,806 Rda files, 1,470,981 patient
predictions). Recomputing the published statistics from them gives **condition A0 at fidelity F1**, and it
reproduces the paper closely: per-cohort sample sizes match Table 1 exactly; the multi-omics mean ranks differ from
the published ones by at most 0.45 with the same ordering; the Bonferroni-Holm adjusted p-values come out 0.031
(published 0.027) for BlockForest and 0.058 (0.056) for RandomBlock; the median rank of BlockForest is 2.5 as
published and it beats RSF on 14 of 20 cohorts as published. In the clinical-plus-RNA setting the agreement is even
closer (ranks 2.60/4.10/4.35/4.75/… against 2.65/4.10/4.35/4.70/…, adjusted p 0.011 against 0.01, 17 of 20 cohorts
as published). The small residuals are consistent with our using `lifelines` where the authors used
`survcomp::concordance.index`.

One trap is worth recording for anyone else reading this appendix: each `res<i>.Rda` carries a `settingind` element
that is **not** the row of the scenario grid it belongs to — in folders where iterations are missing it is the rank
of the file among those present. The authors' own evaluation script keys on the file name instead. Using
`settingind` silently mislabels every data set and method and destroys the agreement with the paper.

## The leaking choice that could be tested: dropping PRAD after seeing its results
The paper removes the cohort PRAD from the comparison after its results are known, and says so plainly, including
the risk ("it is a very delicate issue to exclude a data set from a study after having observed the results for this
data set. Doing so offers potential for mechanisms related to fishing for significance"). Its stated reason — 98%
censoring, seven observed events — is a property of the data, not of the results, and would have justified the
exclusion in advance. It is nevertheless an L6 path, it is the only one the released material lets us undo exactly,
and the paper notes in the same paragraph that "the variant BlockForest that performed best overall, performed worst
in comparison to RSF for this data set among all data sets".

With the published 20 cohorts (A) BlockForest beats RSF by 0.0266 in mean C index, 95% interval over cohorts
[0.0093, 0.0457], Bonferroni-Holm adjusted p = 0.031. With all 21 cohorts (B) the difference is 0.0188,
[-0.0050, 0.0415], adjusted p = 0.330. RandomBlock's 0.058 likewise becomes 0.330. The performance figure moves by
0.8 pp, well under the plan's 2 pp threshold, but the paper's headline is a significance claim and that claim does
not survive: **Reversed** for the multi-omics setting by the plan's rule, because the lower bound of the interval
crosses zero. In the two two-block settings the claim is **Maintained** (clinical + RNA 0.011 -> 0.028;
clinical + mutation 0.002 -> 0.005).

## What stands
The substantive ordering is robust. BlockForest still has the best mean rank (2.95) and the best median rank (2.5)
with all 21 cohorts, and it is still first when the five folds of each repetition are pooled before the C index is
computed instead of averaged (mean rank 2.60 multi-omics, 2.55 clinical + RNA, 3.21 clinical + mutation). What the
PRAD exclusion buys the paper is the p-value, not the ranking.
