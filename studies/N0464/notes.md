# N0464 — the third case where it is the design matrix, not the scope of the fit

doi:10.3390/genes17070830, *Genes* 17(7):830. Atherosclerosis plaque-versus-control diagnosis from two merged
GEO series, ComBat harmonisation, limma → LASSO → random forest down to seven hub genes, logistic regression,
five-fold cross-validation.

This paper matters to the audit for one reason: it does what N0061 and N0203 do, and it says so in a single
sentence of its Methods.

> "Batch effects introduced by different microarray platforms were corrected using the ComBat algorithm
> implemented in the sva package (version 3.58.0) in R. ComBat employs an empirical Bayes framework to estimate
> batch-specific effects while incorporating the AS/Control grouping variable as a covariate, thereby
> minimizing technical variation while preserving biological differences between groups."

The outcome label of all 168 samples is a column of the design matrix of a transform applied to all 168
samples, before the cross-validation whose mean AUC is the headline figure. That construction has no honest
form for a sample whose label is unknown, which is why the corrected arm's ComBat uses design `~1`.

## The three arms, because "supervised" and "all-sample" are two different things

The brief for this study asked for the two to be separated, and they are separable only by running a third
condition: the same correction, over the same 168 samples, with the labels taken out of the design. Everything
else held in-fold, which is the cleanest isolation:

| arm | what ComBat saw | pooled OOF AUROC | fold-mean AUROC |
|---|---|---|---|
| `K_combat` | all 168 samples **and their labels** | **0.9579** | 0.9683 |
| `B` | the training fold only, design `~1` | 0.9473 | 0.9516 |
| `E_K_unsup` | all 168 samples, design `~1` | 0.9445 | 0.9483 |

The unsupervised all-sample fit is **worse** than the in-fold fit, by 0.28 points (95% CI −3.55 to +2.19), and
the supervised design is worth **+1.34 points** over it (−2.61 to +5.48). The same ordering holds with every
other step left at all-sample scope:
A 0.9702 with the labels in the design, `E_all_unsup` 0.9612 without them, `C_combat` 0.9643 with ComBat
in-fold — a design effect of +0.90 points and a scope effect of −0.31 points.

So in this paper too, **what leaks is the design matrix and not the reach of the fit**. That is the third
independent instance of the mechanism, and the third time the unsupervised all-sample variant has come out at
or below the in-fold one, which is what rules out the alternative explanation that merely standardising with
the test rows present is what inflates the score. Reporting it the other way round would have been just as
publishable here; it did not come out the other way round.

A caution on the size. In N0061 the labels-side maximum was 41.5 points; here the same mechanism is worth
1.3. A supervised ComBat is not a fixed amount of inflation — it is bounded by how much the design can still
add once the signal is this strong. With AUROC already at 0.95 in the corrected arm there is barely a point
and a half of room above it, and the mechanism takes most of what room there is.

## The whole decomposition

Twenty repetitions of the paper's own five-fold scheme, 168 samples, identical algorithm, identical grid
(there is none to search), identical metric. Pooled out-of-fold AUROC, mean over seeds:

| condition | AUROC | fold-mean | what moved |
|---|---|---|---|
| A0 | 0.9733 | **0.9822** | the paper's own seven hub genes, its own supervised all-sample ComBat |
| A | 0.9702 | 0.9803 | the paper's order, hub genes reselected by its own rule |
| C_deg | 0.9704 | 0.9806 | limma in-fold |
| C_combat | 0.9643 | 0.9696 | ComBat in-fold |
| K_hub | 0.9622 | 0.9690 | only the hub selection on all samples |
| E_all_unsup | 0.9612 | 0.9669 | A with the labels out of ComBat's design |
| K_combat | 0.9579 | 0.9683 | only ComBat on all samples, labels in the design |
| C_hub | 0.9571 | 0.9680 | hub selection in-fold |
| K_deg | 0.9474 | 0.9522 | only limma on all samples |
| **B** | **0.9473** | 0.9516 | every step in-fold |
| E_K_unsup | 0.9445 | 0.9483 | only ComBat on all samples, design `~1` |
| D | 0.9271 | 0.9324 | no ComBat, in-fold Welch top-7 |

**A − B = +0.0229 AUROC, 95% CI −0.0184 to +0.0597.** The interval contains zero, and that is said here rather
than left to the table: with AUROC already at 0.95 in the corrected arm and 168 samples to resample, a paired
bootstrap cannot separate +2.3 points from nothing. The only comparison in this study whose interval excludes
zero is A − D, +0.0431 (+0.0063 to +0.0845) — the whole pipeline against a plain in-fold Welch baseline. What
the decomposition below establishes is therefore the *ordering and the mechanism*, which is reproducible across
every seed, rather than a point estimate with a tight interval.

Single-step contributions: the LASSO/random-forest hub-gene step is the largest
(A − C_hub = +1.31 points, K_hub − B = +1.49), ComBat is second (A − C_combat = +0.59, K_combat − B = +1.06),
and **the limma differential-expression step contributes nothing at all** (A − C_deg = −0.02, K_deg − B =
+0.01). The three single-step C contributions sum to 1.88 points against the 2.29 of A − B, so the interaction
term is +0.42 — the steps are mildly super-additive, which is what one expects when a supervised selector runs
on top of a supervised harmonisation.

The limma result is worth stating in its own right, because the triage's leak classification put the DEG step
first. Running the moderated t on all 168 labelled samples instead of inside the fold changes nothing: 1342
DEGs on all samples against an in-fold median of 1311 (range 1122–1533), and the two conditions are
indistinguishable. With 1300-odd genes passing out of 17,574, a fold's worth of extra samples changes which
genes pass only at the margin, and the LASSO downstream does not care about the margin. The leak that matters
in a selection cascade is the *last* supervised step before the classifier, not the first.

## That the reimplementation is the paper's

The paper releases no code, so everything below is the check that the conditions above are measuring this
paper and not a near relative of it.

- **Cohort, exactly**: 32 plaque and 32 intact from GSE43292, 69 atherosclerotic and 35 control from
  GSE100927, giving the paper's 101 AS and 67 control.
- **Shared genes 17,574 against the paper's 17,573.** The paper does not say how it handles a probe annotated
  with several symbols; expanding such a probe to every symbol gives 17,574, dropping it gives 16,433 and
  keeping only the first gives 16,911. The count identifies the rule, and that choice was made before any
  condition was run.
- **ComBat against the authors' own package**: the Python implementation in `pipeline.py` reproduces
  `sva::ComBat` 3.58.0 — the version the paper names — to a maximum absolute difference of **1.95e-14** with
  the AS/Control design and **8.9e-15** with design `~1`, correlation 1.00000000 in both. The two designs
  differ from *each other* by up to **1.52 expression units**, which is the point: the supervised design is a
  real change to the matrix, not a formality.
- **limma against the authors' own package**: 1342 DEGs, 865 up and 477 down, from both the Python moderated t
  and R limma 3.66.0 — identical — against the paper's 1349, 870 and 479. IBSP's log2 fold change is 2.31 with
  adjusted p 1.34e-25 against the paper's 2.311 and 1.08e-25.
- **The published model**: logistic regression on the paper's own seven hub genes gives an in-sample AUC of
  **0.9916** against the published 0.992, and five-fold cross-validated **0.9822** against the published 0.984.

The hub-gene step is where the reconstruction parts company with the paper, and the parting is informative.
LASSO at `lambda.1se` on all 168 samples keeps 11 candidates at seed 0 against the paper's 16 — the paper names
all sixteen (MYBL1, IBSP, SAMD9L, XAF1, CDH19, SNORD116-4, SCAMP5, EGR2, CX3CR1, PCDH12, HLA-DOB, GPC3, SMPX,
CLTC-IT1, NR1D1, SERPINA3) and ten of this audit's eleven are among them, TRIM25 being the one that is not.
The top seven by `MeanDecreaseGini` recover five of the paper's seven hub genes — IBSP, XAF1, SCAMP5, SAMD9L
and MYBL1 — and put SNORD116-4 and TRIM25 where the paper has PCDH12 and CDH19. SNORD116-4 is the eighth gene
the paper itself ranked in and then dropped: "Because SNORD116-4 was unavailable across the independent
validation datasets due to platform differences, it was excluded from subsequent analyses." So this audit's
ranking independently reproduces the paper's, including the gene the paper had to discard for a reason that has
nothing to do with the ranking. The audit's rule is the top seven by Gini; the paper's is the top eight then
drop SNORD116-4, which differs by one gene. The rule is held identical in every condition, so A − B is
unaffected by the difference. Condition A0 fixes the paper's own seven named genes, and it is A0 that carries
the reproduction verdict.

## One thing the triage got wrong, and it is worth correcting

The triage row records L6 for this paper. It is **not established**. The seven genes are fixed by the Gini
ranking and by platform coverage; no sentence of the paper chooses a model, a feature count or a
hyperparameter by the cross-validated AUC it then reports, and there is no grid to search — the classifier is
`glm` with no tuned parameter. Recording an L6 here on the strength of "seven genes were chosen" would be the
kind of inference this audit exists to avoid.

## Verdict

**Reproduced**, and **Maintained**. The clause the verdict rests on is recorded in `meta.yaml` under
`conclusion_rule`: not assessable fails because A0 lands 0.18 points from the published figure, inconclusive
fails because that clause needs an interval both wider than 20 points and containing zero and this one is 7.8
points wide, reversed fails because the claim is a performance level rather than a
ranking and the corrected arm is nowhere near chance, attenuated fails because 2.29 points is below the plan's
five, so the final clause applies.

Maintained is the right verdict by the rule and it should not be read as a clean bill. Two and a third points
of a 98-point figure is small; it is also the whole of the remaining headroom, it is produced by a step whose
construction cannot be applied to an unlabelled sample at all, and the paper's text gives the reader no way to
know that the number was obtained that way beyond the clause "incorporating the AS/Control grouping variable as
a covariate". The plan's own two thresholds disagree about this paper — 2.29 points is outside the 2-point
no-change band of section 8 while being inside the 5-point attenuation threshold of section 9 — and both are
recorded rather than reconciled. 「ほとんど変わらなかった」は手を抜く理由にはならない。正しい手順を踏もう。
