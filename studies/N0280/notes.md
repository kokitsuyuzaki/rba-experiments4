# N0280 — a headline computed on the training cohort, and six fitted steps behind it

## The claim

> "(D) ROC curves showing the predictive performance of the random forest model in the TCGA training
> set. The model achieved AUCs of 0.976, 0.972, and 0.950 for 1-, 3-, and 5-year survival predictions,
> respectively."
> (Figure 4 caption)

0.976 is the first performance value in the abstract's orbit and so, by the plan's section 5 rule, this
study's representative value. It has to be said plainly what it is: **a resubstitution value**. The caption
says so itself — "the random forest model in the TCGA training set" — and the TCGA cohort of 177 patients is
the cohort the random survival forest was fitted on. No cross-validation stands behind it and no sample was
held out from it. The paper's own out-of-sample numbers are the GSE57495 ones, 0.784 / 0.702 / 0.522 at one,
three and five years, and the merged-cohort ones, which are partly in-sample because the merged cohort
contains the training cohort.

So this study has two separate questions in it, and they must not be run together:

1. does the published arrangement reproduce? (condition A0, below: yes, all nine published AUCs within
   2.3 pp)
2. what does confining each fitted step to the training folds do? (conditions A and B, below)

The second question cannot be asked of the paper's own cross-cohort arrangement, because A and B have to
score the same samples and a train-on-TCGA / test-on-GSE57495 split has no samples in common between the
arms. The paired comparison is therefore run over a shared 5-fold cross-validation of the pooled 240
samples, with the same folds, seeds, model, grid and metric in both arms. That is recorded in meta.yaml.

## The six fitted steps

The paper's order of operations, every step of it fitted on the pooled 240 samples before the TCGA cohort is
separated out as the training set:

| name | what it is | class |
|---|---|---|
| `batch` | limma/sva correction across the TCGA and GSE57495 cohorts | L2 |
| `gsva` | the Gaussian kernel estimate of each gene's distribution across the samples, inside GSVA | L2 |
| `subtype` | the survival filter on the metabolic pathways, then the clustering into three subtypes | L1 + L3 |
| `genes` | the limma contrast between subtypes, then the univariate Cox screen | L1 |
| `zscore` | "Expression data were Z-score normalized" | L2 |
| `tuning` | the best of 117 algorithm strategies, chosen by the C-index that is then reported | L6 |

Three of these deserve a sentence of their own.

**`gsva` is a fitted step and the paper does not know it.** GSVA's expression-level statistic for gene *i* in
sample *j* is a Gaussian kernel estimate of gene *i*'s distribution *across the samples in the matrix*, with
bandwidth sd/4. Every sample's pathway score therefore depends on every other sample's expression. Running
GSVA once over all 240 pooled samples carries the held-out patients into the features, and nothing in the
paper flags it, because to the authors GSVA is a scoring function rather than something that is fitted. It
is separated here as its own path. The in-fold version is not an invention of this audit: GSVA's own C
routine `matrix_density_R` already takes the density samples and the evaluation samples as two separate
arguments.

**`genes` reaches into the cohort the paper calls external validation.** The Methods say it outright:

> "Prognostic genes were identified by univariate Cox regression analysis from the TCGA-PAAD and GSE57495
> cohorts. Expression data were Z-score normalized, with the TCGA cohort used for training and GSE57495 plus
> the combined dataset for validation."
> (Materials and methods > Machine learning algorithms for metabolic prognostic model construction)

and the Results give the mechanism:

> "Univariate Cox regression analysis was conducted on 627 genes from the TCGA, GSE57495, and combined
> cohort. ... After their intersection, a total of 47 bad genes and 12 good genes were selected for
> subsequent modeling (Fig. 4A)."
> (Results > Genes associated with pancreatic cancer prognosis identified by univariate Cox regression
> analysis)

The intersection is the point. GSE57495's survival labels decide which genes enter the model, and GSE57495
is then presented as the independent validation cohort. The 0.784 that the paper reports there is not an
external validation of a model chosen without reference to it.

**`subtype` is not the "target is a product of the pipeline" case, and that matters.** The three metabolic
subtypes are derived from the data, but the thing being predicted is overall survival, an outcome external
to the pipeline. The subtypes only decide which genes the next step contrasts. So, unlike a study whose
labels are its own clusters, every condition here predicts the same real outcome for the same real patients,
and the A-versus-B comparison is well posed.

## What was looked for and was not there

A batch correction whose design matrix carries the outcome is a different mechanism from one merely fitted
on all samples, and it was looked for specifically. The paper names "limma" and "sva", gives no model
formula, no covariate list and no mention of protecting a variable of interest, and released no code. No
variant with the outcome in the design was run, because that would be measuring a method the paper gives no
evidence of having used. If the authors did pass a subtype or risk term to `removeBatchEffect` or `sva`, the
`batch` path measured here understates that step. This is recorded in meta.yaml under
`leakage.checked_and_absent`.

The Limitations section names neither the batch correction, nor the pooled GSVA, nor the Cox screen that
crosses into the validation cohort. In full, it names "the lack of experimental validation" and that the
model "has not yet been tested in a prospective clinical setting".

## The pathway screen: a finding in its own right

The paper reports that "By GSVA and KM survival analysis, 27 metabolic pathways were significantly
associated with survival" out of 41. Reproducing that count turns out to pin down how the screen was done,
and the answer is not flattering:

| screen | pathways kept, of 40 |
|---|---|
| median split, log-rank | 4 |
| univariate Cox on the continuous score | 6 |
| cutpoint maximised from the 20th to the 80th percentile, uncorrected p | **22** |

Only the third reproduces the reported 27 of 41, and it is what `survminer::surv_cutpoint` — a package the
paper names — does: it scans cutpoints, keeps the one that maximises the log-rank statistic, and reports the
nominal p of that maximum without adjusting for the search. So the paper's set of "pathways significantly
associated with survival" rests on an optimal-cutpoint search whose p-values were never corrected for it,
and more than three quarters of the apparent significance is manufactured by the search: a median split at
the same threshold keeps 4.

This screen is **not** held fixed across conditions. It sits inside the `subtype` stage, so in condition A it
is fitted on all 240 samples and in condition B it is refitted inside each training fold, like everything
else in that stage. It is part of what is being measured, not background.

## What reproduces

`prepare.py` rebuilds the pooled cohort from the deposited data: 177 TCGA-PAAD primary tumours with a
positive survival time from the Xena GDC hub plus 63 GSE57495 samples, **exactly the paper's 177 + 63 =
240**, over 17,377 shared gene symbols against the paper's 17,247.

Nothing below was tuned toward any published value; the pathway-screen choice above was fixed by the
reported *count*, and everything else follows from it.

| quantity | paper | here |
|---|---|---|
| pooled samples | 240 | 240 |
| metabolic pathways | 41 | 40 |
| pathways kept by the survival screen | 27 | 22 |
| metabolic subtypes | 3 | 3 |
| subtype sizes | 57 / 111 / 72 | 96 / 73 / 71 |
| subtype survival difference | P = 0.008 | P = 0.000147 |
| differentially expressed genes between subtypes | 627 | **628** |
| genes after the Cox intersection | 59 | 74 |

and of the six genes the paper names as its model's strongest features — MET, CA12, COL17A1 as risk and
"C10L1", BEX2, VTN as protective — **five are in the 74** (the sixth, "C10L1", is not a current gene symbol).
So are ITGB6 and CD109, the two the paper singles out as showing "significant risk effects in both
datasets".

Condition **A0**, the paper's own arrangement — every step on all 240 samples, the forest fitted on the 177
TCGA samples — reproduces all nine published AUCs:

| cohort | published 1y / 3y / 5y | A0 |
|---|---|---|
| TCGA (the training cohort) | 0.976 / 0.972 / 0.950 | 0.9632 / 0.9755 / 0.9524 |
| GSE57495 | 0.784 / 0.702 / 0.522 | 0.8064 / 0.7221 / 0.5383 |
| merged | 0.919 / 0.889 / 0.859 | 0.9251 / 0.9104 / 0.8867 |

The largest discrepancy is 2.3 pp and the primary one is 1.3 pp, so by the plan's section 7 band the
published value is **reproduced**. What reproduces, note, includes the shape of the thing: 0.9632 on the
cohort the model was fitted on, 0.8064 on the one it was not, and 0.5383 — chance — at five years in the
cohort where no patient dies after 3.1 years.

## A caution about the GSVA reimplementation

The first version of the GSVA step here was wrong and did not look wrong. It ordered the random walk by the
rank *weight* |p/2 − rank| instead of by the rank, which is a one-line slip. The resulting pathway scores had
a plausible range and a plausible standard deviation, were stable across batch-correction variants, and were
**uncorrelated with the real thing**: median Pearson r of 0.06 against GSVA 2.4.9 on the same matrix. Nothing
in a summary statistic would have caught it; what caught it was installing the package the paper names and
comparing.

The fixed version matches GSVA 2.4.9 to a maximum absolute difference of 0.0175 on the 240 × 40 score matrix
(Pearson r 0.9999986), and `tests/test_N0280.py::test_gsva_matches_the_package` pins it there against a
reference written by `gsvaScores(gsvaRanks(gsvaParam(...)))`. Three things had to be right: the bandwidth
(sd/4), the rank convention (R's `ties.method = "last"`), and the walk (order by decreasing rank, weight
|p/2 − rank|, hit normalised by the set's total weight, miss by p − |set|, score = max + min). The
univariate Cox and log-rank reimplementations are pinned against lifelines in the same file.

This is worth recording because it is the failure mode an audit of other people's pipelines is most exposed
to: a reimplementation that is plausible on every summary you would think to look at, and wrong.

## RESULTS_PLACEHOLDER
