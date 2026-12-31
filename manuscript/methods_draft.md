## Methods

### Finding candidate papers

Europe PMC was searched on 2026-12-30 with twelve queries over the whole open full text, not only titles and
abstracts, each split into six publication periods (up to 2009, 2010-2014, 2015-2019, 2020-2022, 2023-2024,
2025-2026) so that older work was not crowded out by recent work. The queries pair wording that places a step
before the evaluation split ("before cross-validation", "prior to splitting", "on the entire dataset") with the
name of a step that learns from data: feature or variable selection, differential expression, univariate screening,
standardisation, normalisation, imputation, batch correction, principal component analysis, independent component
analysis, matrix and tensor factorisation, autoencoders, and synthetic over-sampling. Two further queries catch
papers that describe a fixed feature set carried into cross-validation without saying when it was fixed. Every
query, its period, the time of retrieval, the number of hits and the number of records actually retrieved are in
Supplementary Table S1; where a period returned more records than the retrieval cap, the shortfall is listed there,
and those records are missing from the screen. Records were merged on digital object identifier, PubMed identifier,
PubMed Central identifier and normalised title. Reviews, editorials, letters, comments, errata and retractions were
removed by publication type.

### Deciding which papers to read

Full text was fetched for every record in PubMed Central that survived the type filter. Each document was split
into sentences, keeping the title of the section each sentence came from, and a sentence was kept when it named a
step that learns from data and either placed it before the evaluation split or applied it to the whole dataset,
cohort or sample. Papers were then separated into those that contain such a step and those whose subject is
leakage itself; the latter are prior work, not audit material, and are listed separately. The screen is a way of
ordering reading, not a measurement: papers that use the whole data without saying so are not found by it, and the
set that reaches the audit is therefore not a sample from which a rate of leakage in the literature could be
estimated.

### Reading a paper

For every paper that was read in full, the sentences that fix the order of operations were recorded verbatim with
their section titles, and each path by which information from held-out samples reaches a fitted step was classified:
supervised feature selection (L1), unsupervised preprocessing such as standardisation, imputation or batch
correction (L2), representation learning such as principal component analysis, matrix or tensor factorisation or an
autoencoder (L3), selection of components by their relation to the outcome (L4), resampling such as synthetic
over-sampling (L5), and selection of features, ranks, models or hyperparameters using the same cross-validation that
is reported as the result (L6). The strength of the evidence was recorded separately: stated in the text with the
cross-validation it refers to (E1), fixed unambiguously by the text, an equation or a figure (E2), ambiguous in the
text but settled by released code (E3), suspected but not established (E4), correct handling confirmed (E5), or a
different evaluation aim, so outside the scope (E6). Papers whose order of operations is settled only by released code, with the text silent or ambiguous, carry evidence level E3 and are reported both in the ledger and as one of the pre-specified sensitivity subsets, where the primary comparison is recomputed with them removed; they are not given a separate column in every table.

A step that uses nothing beyond the sample it transforms is not a path: scaling each sample to its own mean and
variance, logarithms, fixed external references, projections used only for a figure, and selection carried out
inside a training set. Where a paper's text and its released code disagree, both are reported and the paper is held
until the version that produced the published numbers can be identified.

### Rebuilding a benchmark

Each audited paper was rebuilt from its own data with its own model, cross-validation scheme, hyperparameters,
search budget and metric. Five conditions were compared. P is the value printed in the paper. A0 reproduces the
authors' analysis as closely as their code, environment and split allow, including, where they did so, evaluation
on synthetic samples. A keeps the authors' order of operations but uses the outer folds, seeds and evaluation
samples shared with the corrected run. B fits every step that learns from data inside the training part of each
outer fold and applies the fixed result to the held-out samples; where the paper chooses a feature count, a rank, a
model or a hyperparameter, B makes that choice by an inner cross-validation within each outer training set, and
where the paper fixed them, no inner loop was added. Conditions of the form C correct one step and leave the rest as
published; conditions of the form K leave one step as published and correct the rest, which together separate the
contribution of each step from their joint effect. Simple baselines were added where a paper's claim rests on a
comparison. The difference of interest is A minus B; the difference between the printed value and the corrected run
mixes it with everything that failed to reproduce, and is never reported as the effect of the correction.

For a decomposition, placing a held-out sample in a space built from the training samples is part of the method and
is stated explicitly: for principal components, the centring, scaling and directions estimated on the training rows
are applied unchanged; for non-negative factorisation, the basis is held fixed and the coordinates of a new sample
are found by non-negative least squares; for canonical polyadic and Tucker decompositions, the factors of the modes
other than the sample mode, and the core, are held fixed and the sample's coordinates are found by least squares on
the sample-mode unfolding. Each implementation was checked by confirming that it returns the training samples'
own coordinates when applied to the training data. Where no such extension exists, because the construction of the
input itself needs the held-out label, the paper is reported as a structural case rather than forced into a
substitute analysis.

### What was measured

Each paper's own metric decides its result. Classification was summarised by accuracy, balanced accuracy, the area
under the ROC curve, average precision, F1, Matthews correlation, sensitivity, specificity, log loss and the Brier
score; regression by root mean squared error, mean absolute error, the coefficient of determination and rank and
product-moment correlation; survival by Harrell's concordance. Areas under curves were computed from the pooled
held-out predictions of all folds rather than averaged over folds, which for leave-one-out is the only definition
available. Differences are reported so that a positive value means the corrected run performed worse: for a metric
where larger is better, A minus B, and for an error, B minus A. Metrics are never averaged across families; a
difference in the area under a ROC curve and a difference in a root mean squared error are reported separately,
and only the counts of papers whose result dropped, held or improved are pooled, using a band of two percentage
points, with one and five points as sensitivity analyses. One comparison represents each paper, chosen by a rule
fixed before the results were seen: the task and metric the paper's abstract reports first for the model it
proposes or singles out. Intervals around a paper's own difference come from a paired bootstrap over its samples,
resampling the same samples for both conditions; intervals across papers come from a bootstrap over papers,
repeated with papers that share a public dataset resampled as one cluster.
