# N0286 — ribosomal stress genes in ovarian cancer

Zhang and colleagues merge four GEO ovarian-cancer series, correct the batch effect with ComBat, cut the
result down to 456 differentially expressed genes, intersect those with a GeneCards list of 1,549
ribosomal-stress genes to get 45 DE-RSRGs, and then take the intersection of LASSO, mSVM-RFE and random-forest
rankings to arrive at six feature genes: SPP1, MAPK13, LCN2, JUP, DSP and BMP6. Only then do they split the
cohort 7:3, train ten algorithms on the training part, and report the best test-half AUC, 0.968 for partial
least squares. The six genes carry the paper: SHAP, immune deconvolution, the risk model and a wet-lab
knockdown of BMP6 all follow from them.

## What was rebuilt and from what

The authors deposit their own matrices. Supplementary Table S1 has a sheet per series after normalisation, a
sheet `merge.preNorm` holding the concatenation of all four, and a sheet `merge.normalize` holding the
batch-corrected matrix; Supplementary Table S2 has the RSRG list. `prepare.py` checks that `merge.preNorm` is
the concatenation of the four per-series sheets (largest discrepancy 5e-6, which is their rounding), checks
every GSM against its series matrix, and writes the 292 × 7,251 matrix. The cohort comes out exactly as
printed: GSE6008 103, GSE4122 67, GSE12470 53, GSE66957 69, 234 tumour against 58 normal.

Because the input is the authors' own, the fidelity is F2 rather than F3 for everything up to the merge. Two
substitutions were needed downstream and are recorded as assumptions: glmBoost, which has no Python
equivalent, became an L1-penalised logistic regression, and the custom `SHAP12.msvmRFE.R` became scikit-learn's
`RFECV` with a linear SVC.

## The batch correction saw the batches, not the outcome

This audit has found two papers whose batch correction was handed the outcome labels, and that mechanism is
far larger than merely fitting on all samples, so it had to be settled here rather than assumed. It can be
settled exactly, because the authors deposited both the input and the output of the step.

Fitting ComBat with the series as the only design column to `merge.preNorm` reproduces `merge.normalize` to a
maximum absolute difference of **6.9 × 10⁻¹⁴** — floating-point noise. Adding the Treat/Control label to the
design matrix instead moves values by up to **14.63** expression units, which is five times the interquartile range of the
matrix itself (2.81). The Methods sentence is consistent with the first and not the second:
"constructing an initial merged matrix containing all samples, and then using the ComBat() function to
estimate and adjust parameters under known batch labels". So this is the scope-of-fit kind of batch
correction, not the design-content kind, settled at E1 against the authors' own deposited matrices rather than
inferred from their prose.

That turns out to matter for the result: scope of fit is worth almost nothing here. Confining ComBat alone to
the training half costs 0.09 points of AUROC (C_combat 0.9555 against A 0.9564), and ComBat as the only
leaking step recovers 0.9267 against B's 0.9138. The step the paper's own PCA figure makes the most of is the
step that changes the least.

## The cascade reproduces, the six genes do not

Run on all 292 samples, the pipeline reproduces the paper's counts exactly: **456 DEGs** (267 up, 189 down —
the paper's figures) and **45 DE-RSRGs** (the paper's 45). All six published feature genes are among the 45.

The final intersection does not reproduce. LASSO selects 18 genes, matching the paper's 18; the random forest
top-15 matches by construction; but `RFECV` keeps 5 where the paper's mSVM-RFE kept 25, and the three-way
intersection is therefore 3 genes — JUP, MAPK13, SPP1 — rather than 6. The missing three (LCN2, DSP, BMP6) are
excluded by the narrower RFE step, not by a disagreement about the data. This is a consequence of the
substitution, recorded rather than tuned away: the paper states only "the optimal number of features was
determined based on the minimum cross-validation error criterion", which does not fix a number.

## A0: the published AUC reproduces

Condition A0 repeats the paper's own procedure — all-sample features, 20 random stratified 7:3 splits, the ten
algorithms trained on the training part with fivefold repeated CV, AUC on the test part — and reports the mean
over splits for each algorithm:

| algorithm | A0 mean AUROC | published |
|---|---|---|
| PLS | 0.9506 | 0.968 |
| LDA | 0.9506 | — |
| logistic | 0.9497 | 0.960 |
| glmBoost* | 0.9491 | 0.963 |
| neural net | 0.9436 | — |
| random forest | 0.9367 | — |
| SVM | 0.9302 | 0.946 |
| KNN | 0.9268 | — |
| XGBoost | 0.9236 | 0.944 |
| GBM | 0.9171 | — |

\* substituted, see above. PLS is the best algorithm here as it is in the paper, and the gap on it is 1.74
points — inside the plan's 5-point band, so **reproduced**. Every algorithm the paper names comes in 1–2
points below its published value, which is what one expects when a single favourable split is replaced by the
mean of twenty: the published 0.968 sits between the mean and the maximum of A0's own twenty PLS splits, whose
range is 0.903 to 0.985.

## A versus B

A and B share the 292 samples, the 20 seeds, the same stratified 7:3 splits, the same ten-algorithm grid with
the same fivefold inner tuning, and AUROC on the test half. The only difference is which samples ComBat, the
limma/RSRG filter, the selector intersection and the tuning were fitted on.

| condition | AUROC | balanced accuracy |
|---|---|---|
| A — everything on all samples | **0.9564** | 0.8482 |
| B — everything inside the training half | **0.9138** | 0.8042 |
| C_combat | 0.9555 | 0.8593 |
| C_deg | 0.9604 | 0.8695 |
| C_select | 0.9419 | 0.8364 |
| C_tuning | 0.9419 | 0.7937 |
| K_combat | 0.9267 | 0.8173 |
| K_deg | 0.9202 | 0.8148 |
| K_select | 0.9492 | 0.8310 |
| K_tuning | 0.9361 | 0.8351 |

**Delta = +4.26 points, 95 % CI −1.3 to +14.5.** Outside the plan's 2-point no-change band, inside its 5-point
attenuation threshold, so the rule gives **maintained**.

The decomposition says which step does it. Correcting ComBat alone is worth 0.09 points and correcting the
limma/RSRG filter alone is worth −0.40 (it helps, slightly). The two steps that cost anything are the selector
intersection (1.45) and the algorithm choice (1.45). Together the single steps account for 2.59 of the 4.26
points, leaving an interaction of +1.67 — the usual sign that two leaks reinforce one another, here because a
selector fitted on all samples also makes the all-sample tuning look better than it is. Run the other way
round, the selectors as the only leaking step give 0.9492, within 0.7 points of A, which is the same
conclusion stated from the other end: **the three selectors carry the effect**.

## What does not survive

The AUROC survives the correction; the six genes do not. Per-fold stability, measured with no test set
involved at all:

- the 45 DE-RSRGs repeat across folds with mean Jaccard **0.81** (minimum 0.57, 27 to 61 genes);
- the final feature-gene intersection repeats with mean Jaccard **0.27** (minimum **0.00**, 2 to 7 genes).

Twice in fifty folds the intersection shared no gene at all with the all-sample set. So a fold-confined
version of this pipeline would not have named SPP1, MAPK13, LCN2, JUP, DSP and BMP6; it would have named
something else each time, and classified about as well. The paper's diagnostic figure is reproducible and
robust. Its biomarker claim is neither, and it is the biomarker claim that the SHAP analysis, the immune
deconvolution and the BMP6 knockdown are built on.

That is the shape of the finding, and it is why "maintained" here is a statement about an AUROC and not about
a paper. 正しい手順を踏もう。

## Recorded restrictions

- glmBoost and mSVM-RFE substituted, as above; identical in every condition, so the comparison is unaffected.
- The reported AUC is a single 7:3 split in the paper and a mean over 20 in every condition here; the paper's
  own split is not recoverable because `createDataPartition`'s seed is not given (METHOD_UNDERSPECIFIED, for
  that detail only).
- The SHAP, CIBERSORT, prognostic-model and cell-line sections are downstream of the six genes and were not
  rebuilt; the per-fold instability above is the measurement that bears on them.
