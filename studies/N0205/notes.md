# N0205 — what the reproduction shows

## The dataset and what reproduces

The paper builds a LASSO-Cox risk score for head-and-neck squamous cell carcinoma from TCGA-HNSC, over mRNAs
that are prognostic *and* co-expressed with cuproptosis genes and with m6A regulators ("mcrmRNA"). The deposited
input is the UCSC Xena GDC matrix, 60,660 × 566 on log2(count + 1). Restricting to protein-coding genes by the
GENCODE v36 probemap, summing duplicate symbols and keeping genes non-zero in more than a quarter of samples
gives **18,091 mRNAs** against the paper's 18,192 — 0.6 % apart — and one 01A or 01B aliquot per patient with a
positive survival time gives **519 patients and 221 deaths** against the paper's 494. The paper does not say how
it chose among a patient's aliquots or which samples it dropped.

Two things could not be rebuilt and are recorded as reason codes rather than worked around.

* **`METHOD_UNDERSPECIFIED`** — the m6A half of the co-expression filter. The Methods attribute "602 m6A
  regulators" to the RM2Target database, which publishes no downloadable regulator list and whose browse
  endpoint is not a public API, and the paper deposits no list of its own. Only the cuproptosis arm is
  reproduced, using the 19 genes quoted verbatim from the paper's own reference [11]. That yields the paper's
  **crmRNA** set rather than its mcrmRNA intersection. The missing filter is a further restriction applied
  identically in A and B, so the comparison stays fair and only the absolute level of every condition moves.
* **`NO_OOS_EXTENSION`** — the GSE41613 external validation is not reproduced. It scores a model fitted entirely
  on TCGA, so it cannot separate the two arms.

Two normalisation assumptions were also needed: `TCGA-HNSC.star_tpm.tsv.gz` was requested repeatedly and refused
with HTTP 429, so expression is log2(CPM + 1) from the deposited counts (a per-sample transform, which cannot
carry information across a split); and the Methods' "a correlation coefficient threshold of Cor > 0.50" is read
as |Cor| > 0.50. Fidelity **F3**.

With those in place the cascade has the paper's shape and is uniformly more permissive:

| step | published | here |
|---|---|---|
| mRNAs | 18,192 | 18,091 |
| univariate Cox, P < 0.05, all patients | 2,721 | 3,345 |
| cuproptosis co-expression (crmRNA) | 346 | 427 |
| genes in the risk model | 32 (mcrmRNA) | 35 (crmRNA only) |

### Which number the paper actually reports

The abstract carries no performance figure. The headline is one sentence in the Results:

> "Calibration plots indicated area under the curve (AUC) values of the prognostic model were 0.781 in the
> training set, 0.633 in the testing set, and 0.734 in the entire cohort."

A calibration plot has no AUC, and no time horizon is given, which no single time-dependent ROC can be. Three
readings were checked against the model refitted on all 519 patients: concordance index 0.727, 1-year AUC 0.761,
3-year 0.797, 5-year 0.755, against the paper's entire-cohort 0.734. The concordance index is both the closest
and the only horizon-free one, so **cindex** is the declared primary metric and the three time-dependent AUCs
are recorded next to it — the paper reports those separately, as 0.722 / 0.771 / 0.775 for 1, 3 and 5 years, so
both of its statistics can be compared on their own terms.

Condition **A0** runs the paper's order on its own evaluation sets — both screens on all 519 patients, then a
random 2:1 split, the LASSO penalty by 10-fold cross-validated deviance in the training two-thirds, and the
three figures reported separately, over 20 repetitions since the paper's seed is not given:

| quantity | published | A0 |
|---|---|---|
| training set | 0.781 | 0.733 (SD 0.037) |
| **testing set** | **0.633** | **0.638 (SD 0.031)** |
| entire cohort | 0.734 | 0.702 (SD 0.028) |
| entire cohort, 1-year AUC | 0.722 | 0.728 |
| entire cohort, 3-year AUC | 0.771 | 0.767 |
| entire cohort, 5-year AUC | 0.775 | 0.720 |

The testing-set value — the one computed on held-out patients, and the one condition A evaluates — reproduces to
**0.5 pp**, and all three concordance figures are inside the plan's 5 pp band. Verdict `reproduced`. The 1-year
and 3-year time-dependent AUCs also land within half a point; only the 5-year value is more than 5 pp away.

## What the leak is

Classification **L1 + L2, i.e. L7**; evidence **E1**. The Methods state the order and the count in the same
sentence:

> "First, a univariate Cox regression analysis was conducted on the mRNA gene data from a cohort of 494
> patients, resulting in the identification of 2,721 genes that exhibited significant associations with
> prognosis."

> "Subsequently, 19 genes related to cuproptosis were extracted from the latest literature [11], while 602 m6A
> regulators were retrieved from the RM2Target database ... Spearman correlation analysis was then performed,
> with a correlation coefficient threshold of Cor > 0.50 and a significance level of p < 0.001 ..."

and only then:

> "A cohort of 494 patients with HNSCC was randomly allocated into a training set and a testing set at a ratio
> of 2:1."

So the survival times and events of the testing third help choose the pool the LASSO draws from (**L1**), and
the co-expression filter is likewise computed across all patients, using no outcome but all the expression
(**L2**). What the authors do keep inside the training set is the model itself — "32 prognostic mRNAs were
identified in the training set" — and the 19 cuproptosis genes are a fixed external reference. One aliquot per
patient is kept, so there is no group defect to disentangle from this one.

## What the correction costs

20 repeated 2:1 splits, the same patients, folds, seeds, penalty rule and metric in every condition, 173
held-out patients scored per repetition.

| condition | C-index | 1-year AUC | 3-year AUC | 5-year AUC | genes reaching the LASSO (median) |
|---|---|---|---|---|---|
| A — the paper's order | **0.638** | 0.653 | 0.687 | 0.644 | 427 (always the same 427) |
| B — both screens inside the training 2/3 | **0.607** | 0.609 | 0.653 | 0.609 | 308 (122–688) |
| C_ucox — only the Cox screen corrected | 0.607 | 0.612 | 0.651 | 0.609 | 300 (126–629) |
| C_coexp — only the co-expression filter corrected | 0.630 | 0.638 | 0.683 | 0.642 | 444 (359–527) |
| K_ucox — only the Cox screen still outside | 0.630 | 0.638 | 0.683 | 0.642 | 444 (359–527) |
| K_coexp — only the co-expression filter still outside | 0.607 | 0.612 | 0.651 | 0.609 | 300 (126–629) |

With two fitted steps, C_ucox and K_coexp are the same condition (only the co-expression filter leaks) and
C_coexp and K_ucox are the same condition (only the Cox screen leaks); both forms are listed because the plan's
condition table asks for both, and their agreement is a consistency check.

Patient-level paired bootstrap, 1000 draws across the 20 repetitions:

| comparison | C-index difference | 95 % interval |
|---|---|---|
| A − B | **+3.11 pp** | −5.06 to +8.59 |
| A − C_ucox (Cox screen corrected) | +3.13 pp | −0.71 to +7.71 |
| A − C_coexp (co-expression filter corrected) | +0.77 pp | −3.68 to +5.22 |
| K_ucox − B (only the Cox screen left outside) | +2.35 pp | −5.43 to +9.24 |
| K_coexp − B (only the filter left outside) | −0.02 pp | −5.65 to +3.78 |

and on the paper's own horizons, A − B is +4.35 pp at 1 year (−6.27 to +11.43), +3.41 pp at 3 years
(−6.27 to +10.92) and +3.54 pp at 5 years (−4.86 to +11.86).

**The univariate Cox screen carries essentially the whole effect.** Correcting it alone moves A by +3.13 pp,
which is the entire A − B difference; correcting the co-expression filter alone moves A by +0.77 pp, and
leaving the filter outside the fold while the Cox screen is corrected recovers B exactly (−0.02 pp). The
interaction term is −0.79 pp. That ordering is what the leak classes predict: the Cox screen reads the outcome,
the co-expression filter does not.

The selection is correspondingly unstable. The 3,345 genes the screen keeps on all 519 patients are reproduced
at a **Jaccard of 0.470** by screens fitted inside the training two-thirds, which keep a median of 2,358 genes;
after the co-expression filter the overlap with the published 427 is **0.381**, with a median of 308 genes. Two
thirds of the patients do not identify the same gene pool as all of them.

## Reading

Applying `analysis_plan` §9 in order: A0 reproduced (not clause 1); the interval of Delta spans 13.7 pp, inside
the plan's 20 pp (not clause 2); no ranking or chance-level claim is at issue (not Reversed); Delta is +3.11 pp,
below the 5 pp threshold, and the margin over the 0.5 of no discrimination falls from 13.8 pp to 10.7 pp, which
is not halved (not Attenuated). The verdict is **Maintained**.

It should be read with its size attached rather than as a null. +3.11 pp is above the plan's 2 pp no-change band;
it is about a quarter of the discrimination the paper reports in its testing set; it appears at every horizon;
and it is attributable to one named step. A model whose honest testing-set concordance is 0.607 rather than
0.638 still separates the risk groups the paper separates, so the biological reading of the Kaplan–Meier curves
survives. What does not survive is the number: the reported 0.633 is not a clean held-out estimate, because the
held-out third helped choose which of 18,091 genes were eligible, and a reader comparing this model with another
on the strength of that figure is comparing an optimistic estimate with whatever the other paper did.

Two things about this study are worth separating from the leak, because they bear on the figure more than the
leak does. Its headline statistic is labelled as an AUC from a calibration plot with no horizon, which is not a
well-defined quantity and had to be identified by elimination; and the m6A half of its own feature definition
rests on a database that serves no list, so the defining step of the "mcrmRNA" concept cannot be reproduced by
anyone from the paper as published. Neither is fixed by moving a screen inside the fold.
