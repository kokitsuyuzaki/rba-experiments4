# N0263 — a signature chosen on its own validation cohorts, and the one step that pays for it

## The claim

The paper builds an immune-related signature (IRS) for glioma and reports it as validated across five
cohorts. Two sentences do the work, and both were checked verbatim against the JATS XML:

> "Univariate Cox regression analysis was performed on the 259 common DEGs in all cohorts, and 42
> prognostic genes were exploited into the downstream analysis."
> (Results > Identification of immune-related subtypes and prognostic genes)

> "A total of 101 kinds of prediction models were fitted using the leave-one-out cross-validation
> (LOOCV) framework, and the C-index of each model was calculated across all cohorts. The optimal
> model was the combination of StepCox[both] and SuperPC, which had the highest average C-index."
> (Results > Construction of the immune-related signature)

> "Harrell's concordance index (C-index) was used to evaluate the predictive accuracy of each model."
> (Methods > Statistical analysis)

The eight genes are named in the text and given with coefficients in Supplementary Table 2: IGFBP2,
MEOX2, GLB1, SLC5A6, C1QB, RPN1, HEATR3, MYO1B.

**There is no C-index value anywhere in the article.** Not in the text, not in a table, not in either
supplementary file. The headline is a ranking claim — *this* combination beat the other 100 — with no
number attached to it.

## The three paths

**cox** — the 42-gene filter. "Univariate Cox … in all cohorts" fits the gene-by-gene survival model
on every cohort, including the three held up afterwards as external validation, and keeps the genes
that are prognostic there. The outcome being predicted is the outcome used to choose the predictors.
Classified **L1**, evidence **E1**: the sentence states the scope itself. The triage row had missed
this path and recorded only the next one.

**tuning** — the 101 combinations. Every combination is scored "across all cohorts" and the one with
the highest average wins. The reporting cohorts are the selection criterion. Classified **L6**,
evidence **E1**, and this is the paper's headline mechanism: the claim *is* the choice.

Both paths lean on the same thing — the external cohorts are not external to the fitting. They are
separable, and they are separated below, because a reader might reasonably expect the gene filter to
be the expensive one and it is not.

**pool** — a third step that is noted but not audited as leakage. The 259 common DEGs are the genes
that separate subtypes C1/C2/C3, and those subtypes are not given in the data: the pipeline invents
them, by CIBERSORT deconvolution and then ConsensusClusterPlus on the same expression matrix. So the
gene pool is derived from labels the analysis manufactured from its own input. This deserves saying
plainly, and it also deserves classifying honestly: **it is not supervised with respect to the
outcome.** Nothing about survival enters the clustering or the limma contrasts. Per plan §13 that
makes it a departure from the conditions of inductive evaluation — test inputs used in an
unsupervised step — and not an overestimate of accuracy. It is recorded as **L2** and left in both
arms identically, so it cannot contribute to any A−B difference reported here. The honest summary is
that the pool is a weak and circular construction, and that this is a separate criticism from leakage.

ComBat across GBM and LGG, and the per-cohort z-scoring, are in the same category: fitted on
everything, unsupervised, identical in both arms, not separated.

## What reruns, and what does not

The cohorts rebuild exactly. Supplementary Table 1 lists 1973 patients — TCGA 692, CGGA_693 657,
CGGA_325 313, GSE16011 261, GSE43378 50 — and all 692 TCGA barcodes are present in the Xena GBM+LGG
matrices with none missing. The text's "672 patients were retrieved from the TCGA database" is a typo
for 692; the supplementary table and the arithmetic both say so.

**Two of the five cohorts are gone.** www.cgga.org.cn returned HTTP 503 on the site root and on the
download endpoint, re-checked 2026-12-31. That is 970 of the 1973 patients, and no substitute was
used. Their *survival labels* survive in Supplementary Table 1; their *expression* does not, and
expression is what a gene filter and a model need. The consequence runs in a specific direction and
is worth stating: condition A's filter intersects three cohorts where the authors intersected five,
so A admits more genes than the authors' own run would, and the leak measured here is the smaller,
more conservative version of theirs. The direction is not ambiguous — more cohorts in the
intersection means a tighter filter and a stronger dependence on validation outcomes.

Three further substitutions, all recorded in `meta.yaml` as assumptions:

- **CIBERSORT's LM22 signature is licence-gated and ConsensusClusterPlus is not installed.** The
  subtypes are therefore a surrogate: ssGSEA on the hallmark collection, then subsampled k-means with
  average linkage on 1−consensus. Sizes 166/259/267, PAC(k=3) = 0.0500. This is a reimplementation of
  the *shape* of the authors' step, not their step, and the gene pool it feeds is 239 common DEGs
  against their 259 (the |log2FC| cut was chosen to land nearest their stated count; the whole count
  curve is in `prepare_check.json`). No registration or licence was accepted to get around this.
- **`TCGA-LGG.star_tpm.tsv.gz` would not download**: 17 attempts over 90 minutes, HTTP 429 throughout,
  while HEAD returned 200 and every other file on the same host succeeded. The S3 mirror returned 403.
  Counts were used instead, as log2(CPM+1). These are *not* equivalent to TPM — I asserted they were
  and my own check on TCGA-GBM, where both files existed, refuted it: median per-gene z-score
  correlation 0.986, mean absolute z difference 0.115, max 13.27. TPM divides by the length-weighted
  total Σ(c/L) and CPM by Σc, and that ratio varies per *sample*, so per-gene z-scoring removes the
  per-gene part of the discrepancy but not the per-sample part. Both arms use the same matrix, so this
  does not bias A−B; it is a fidelity limit, not a leakage one.
- **101 combinations are never enumerated.** The paper names ten algorithms and cites Liu et al. for
  the framework. The grid here is the full cross of those ten as implemented — 20 models (Enet at
  α = 0.1…0.9, Lasso, Ridge, StepCox forward/backward/both, RSF, CoxBoost, GBM, SuperPC, plsRcox,
  survival-SVM), six of which also act as first-stage screens — giving **134 combinations**. Not 101.
  Both arms get all 134; neither gets a different search budget. Where this document says "the 134"
  it means the reconstruction, and no claim here is stated as if it were the authors' 101.

Breslow tie handling is used throughout (R's `coxph` defaults to Efron). Verified against statsmodels
`ties="breslow"`, which it matches to 4 dp under heavy ties; the earlier gap against lifelines was
Breslow-vs-Efron and nothing else.

### A sign error, and why it is in this file

The first complete grid had all seven survival-SVM combinations at a C-index near 0.31 — the mirror
image of the ~0.69 the other 127 sat at. sksurv's `FastSurvivalSVM` with its default `rank_ratio=1.0`
optimises the ranking objective and its `predict` is already a risk; I was negating it. On synthetic
data with known coefficients, `corr(predict, true risk) = +0.99` and the C-index is 0.79 taking
`predict` as the risk against 0.21 taking its negative.

It could not have changed which combination condition A picked: A's best survival-SVM score was 0.316
against an overall maximum of 0.749, and no condition ever selected one. But it did contaminate the
comparator mean that the Reversed test reads — seven of 134 sitting 0.38 below where they belong pull
that mean down by about two points — and I could not rule out by inspection that condition B's inner
CV would choose differently, so the whole grid was rerun rather than patched. The numbers below are
the post-fix set. `tests/test_N0263.py::test_every_algorithm_is_oriented_as_a_risk` now asserts every
one of the 20 models is concordant on its own training data, because a sign error of this kind is
invisible in a ranking: the broken arm simply always loses.

## Design

The outer split is the paper's own — fit on TCGA (692), report on GSE16011 + GSE43378 (311) — which
is what makes a paired interval legitimate: both arms score risk for exactly the same 311 samples.
A TCGA-internal CV view would have given a second paired estimate but was not run (COMPUTE); the one
view here is the one the paper's claim is actually about.

| | the 42-gene Cox filter | the combination choice |
|---|---|---|
| **A** (authors' order) | all three cohorts in view | highest mean C-index across all cohorts |
| **B** (confined) | TCGA only | inner 5-fold CV within TCGA only |
| **C_cox** ≡ **K_tuning** | TCGA only | across all cohorts |
| **C_tuning** ≡ **K_cox** | all three cohorts | inner 5-fold CV within TCGA |

With exactly two audited steps, correcting one is the same experiment as leaking only the other, so
each distinct condition was computed once and the duplicate name mirrors it. Five repetitions, not the
plan's 20: one repetition of B is ~8 minutes of CPU, over §6's 10-minute clause (recorded as COMPUTE).
Both arms share samples, folds, seeds, the algorithm set, the grids and the metric.

The filter is capped at the paper's stated **42** genes in *both* arms, so the two arms differ only in
which cohorts are in view and never in dimension. Uncapped, the p<0.05 count differs sharply and that
is reported separately rather than folded into the headline. "In all cohorts" is read as an
intersection — a gene must reach p<0.05 in *every* cohort in view. The pooled single-regression
reading was tested and rejected: it keeps 88–100 % of the pool at every pool size from 68 to 2082,
which cannot be a filter that took 259 genes down to 42.

## Results

Pooled C-index over the 311 external samples, mean of 5 repetitions:

| condition | pooled | TCGA (in-sample) | GSE16011 | GSE43378 |
|---|---|---|---|---|
| **A** — authors' order | **0.677** | 0.838 | 0.664 | 0.744 |
| **B** — both steps confined | **0.578** | 0.881 | 0.560 | 0.664 |
| **C_cox** — filter confined only | 0.662 | 0.832 | 0.650 | 0.726 |
| **C_tuning** — choice confined only | 0.631 | 0.886 | 0.618 | 0.686 |

**A − B = +0.099, paired bootstrap 95 % CI [0.028, 0.150]**, on the same 311 samples in both arms.
That is outside the 2 pp no-change band and outside the 5 pp and 1 pp sensitivity bands too; the
interval is 12.1 pp wide and excludes zero.

Note the TCGA column, which is in-sample and therefore not evidence of skill. B scores *higher* there
than A (0.881 against 0.838) while scoring 10 points lower outside it. That is the shape of the whole
finding: the honest arm fits its training cohort better and transfers worse. The paper's own
"average C-index across all cohorts" includes this in-sample TCGA value in the average it ranks on,
which is a third way the criterion flatters itself, separate from the two audited paths.

## Which step carries it

The two audited steps are nothing like equal:

| step corrected | cost to A | 95 % CI | excludes 0 |
|---|---|---|---|
| the 101-combination choice (**L6**) | **4.6 pp** | [0.013, 0.080] | yes |
| the all-cohort Cox filter (**L1**) | 1.5 pp | [−0.022, 0.044] | no |

**The model-selection step carries the effect.** The gene filter — the path the triage row had missed
and which I added — is real, is correctly classified L1, and on its own is nearly free. It is worth
being plain that the step I went looking for is not the one that mattered.

Interaction = (A−B) − [(A−C_cox) + (A−C_tuning)] = **+3.8 pp**, about as large as the larger single
step. The two are super-additive: neither alone accounts for the gap, because a filter chosen on the
validation outcomes and a model chosen on the validation C-index reinforce each other.

The mechanism is visible in what each arm picks. A picks RSF-family combinations; B picks GBM in all
five repetitions. Scored honestly, the GBM family averages 0.585 on the external samples — the worst
family in the grid — while winning B's inner CV inside TCGA, where it reaches 0.886. B is not merely
deprived of information, it is actively misled by its own honest criterion. A avoids that trap only
because it can see the cohorts it will be judged on.

The 42 genes themselves barely survive the change of scope: **Jaccard 0.424** between the all-cohort
and TCGA-only selections, so fewer than half the signature is the same gene set. Uncapped, the
three-cohort intersection admits 153 of the 239-gene pool against TCGA's 223 — the filter is real and
it is selective, it just does not buy much C-index.

## Reproduction verdict

**no_published_value** (plan §7), fidelity **F3**.

There is no C-index in the article to compare against, so the primary metric has no published value.
I did not invent one, and `no_published_value` is not `not_reproduced` — it does not by itself force
Inconclusive.

What can be checked is the model's internals, because Supplementary Table 2 gives the eight genes with
a `Cox_Coefficient` and a `SuperPC importance score` — one column per stage of the paper's chosen
combination. Comparing each column against the stage that produces it, on the authors' own eight genes
and so independent of my surrogate gene pool:

| | mine vs published |
|---|---|
| StepCox[both] retains all eight genes | yes |
| Cox coefficients | Pearson **0.997**, sign agreement **8/8** |
| SuperPC importances | Pearson **0.996**, Spearman 0.976, rank order identical but for an all-but-tied C1QB/RPN1 swap |

My importances are about 2× the published ones in scale but proportional, which says the published
column is the univariate Cox score statistic on a different normalisation. I checked this was not an
artifact of reading the published column into my own slot: the values are 8.95/8.94/5.86/… against
4.50/4.14/2.87/….

This is a real and close reproduction of the published model, and it is worth separating from the
leakage finding: the authors' *signature* is reproducible and performs respectably (external pooled
C-index 0.721, better than any arm of my reconstruction). What does not survive is the *procedure*
they used to arrive at it.

## Conclusion verdict

**Reversed.** Plan §9 applied top-down:

1. **Not assessable** — does not fire. The claim is recomputable from deposited data for three of the
   five cohorts.
2. **Inconclusive** — does not fire. A0 is not `not_reproduced`; it is `no_published_value`, with the
   published coefficients reproduced at Pearson 0.997. The delta interval is 12.1 pp wide, inside the
   20 pp clause, and excludes zero.
3. **Reversed** — **fires**, on the ranking clause. This test was written into `ranking.py` before any
   result was seen, so the criterion is not fitted to the outcome. Every one of the 134 combinations
   was fitted on TCGA under the TCGA-only screen and scored on the 311 external samples. The
   combination A's own selection rule picks — RSF — comes 127th of 134 at 0.646, with only 7
   combinations below it, against a comparator mean of 0.693 and median 0.701. The proposed method
   does not beat the average of its comparators once the choice can no longer see the cohorts it is
   judged on. The chance clause does **not** fire: B's interval [0.522, 0.663] stays clear of 0.5, so
   the signature retains real predictive content.

### The caveat this verdict needs

This is a verdict on the selection **procedure** as reconstructed, not a finding that the authors'
named model is below average. **StepCox[both] + SuperPC, the combination the article actually reports,
ranks 46th of 134 honestly at 0.703 — above the comparator median.** Their model is fine; it is the
rule that produced it that does not survive being made honest, and in my reconstruction that rule
lands on RSF rather than on their combination.

Two things could account for that divergence and neither can be settled here: two of the five cohorts
are unavailable, and the gene pool is a surrogate for a licence-gated step. Either could change which
combination the rule selects. What the reconstruction does establish, and what does not depend on
which combination wins, is that *a C-index computed across the cohorts used to choose the model is not
an estimate of that model's performance* — here it overstates it by 9.9 points, and the rank of the
chosen combination under honest scoring is near the bottom of the grid rather than at the top.

## Not done, and why

- **CGGA_693 and CGGA_325 (970 of 1973 patients)** — `DATA_LINK_DEAD`. www.cgga.org.cn returned HTTP
  503 on both the site root and the download endpoint, re-checked 2026-12-31. Not worked around: no
  login, no substitute cohort. Their survival labels are in Supplementary Table 1; their expression is
  not recoverable.
- **`TCGA-LGG.star_tpm.tsv.gz`** — `DATA_LINK_DEAD`. HTTP 429 on 17 attempts over 90 minutes while the
  same host served every other file; S3 mirror 403. log2(CPM+1) from `star_counts` used instead, with
  the measured divergence from TPM recorded above. Affects both arms identically.
- **CIBERSORT / LM22 and ConsensusClusterPlus** — `OTHER`. Licence-gated and not installed
  respectively; the subtypes and therefore the 259-gene pool are a surrogate (239 genes here). No
  registration attempted. Held identical across all conditions, so it cannot contribute to A−B.
- **The exact 101 combinations** — `METHOD_UNDERSPECIFIED`. Never enumerated in the paper. 134 were
  run, the full cross of the ten named algorithms as implemented, identically in both arms. Also
  underspecified: the DEG threshold behind "259 common DEGs", the cross-cohort scaling, and whether
  "in all cohorts" means an intersection or a pooled regression (the pooled reading was tested and
  rejected on the evidence given above).
- **5 repetitions rather than 20** — `COMPUTE`. One repetition of B is about 8 minutes of CPU, over
  §6's 10-minute clause. Total grid ≈ 105 minutes on 2 workers.
- **A TCGA-internal CV paired view** — `COMPUTE`. Only the paper's own split (fit TCGA, report
  external) was run. That split is what legitimises the paired interval, since both arms score exactly
  the same 311 samples; `paired_ci` asserts this. It is also the only view the paper's claim is about.
  A second, internal-CV view would have cost 10 outer folds × inner CV over 134 combinations and was
  not attempted.
- **ComBat, per-cohort z-scoring** — noted, not separated. Unsupervised, fitted on everything,
  identical in both arms (`meta.yaml: noted_not_audited`).
- **The drug-sensitivity, docking and U87 experiments** — out of scope; not prediction claims.

## Paths

- `studies/N0263/prepare.py` — cohort assembly, surrogate subtypes, DEG pool
- `studies/N0263/coxfast.py` — vectorised Cox score test and Newton fitter (the grid is ~37 h via
  lifelines' DataFrame interface and 214 s this way)
- `studies/N0263/pipeline.py` — the 20 models, 6 screens, 134 combinations, and `CoxFilter`, the
  audited step
- `studies/N0263/run.py` — conditions A, B, C_cox/K_tuning, C_tuning/K_cox
- `studies/N0263/a0_check.py` / `a0_check.json` — the Supplementary Table 2 reproduction
- `studies/N0263/ranking.py` / `ranking.json` — the §9 Reversed test, written before any result
- `studies/N0263/metrics_rows.py` — per-cohort and cohort-mean rows for the metrics file
- `results/reproduction/N0263_metrics.tsv`, `results/predictions/N0263.tsv.gz`
- `tests/test_N0263.py` — 8 tests, including two that fail if a fitted step leaks and one that fails
  if any algorithm is inverted

### A note for whoever maintains the suite

`tests/test_N0263.py` must keep its module-level `import pipeline`. Every study folder has its own
`pipeline.py`, and `tests/conftest.py` restores the right one per test file only for files that bound
the name during *collection*. These tests import lazily inside their bodies, so without that line
whichever study is collected first keeps the name `pipeline` in `sys.modules` and five of these tests
— including **both** leakage tests — die with `ImportError` instead of running. Verified by removing
the line: `tests/test_N0124.py tests/test_N0263.py` then gives 5 failed / 10 passed, against 15 passed
with it, and the whole five-file suite gives 45 passed.

The failure mode is worth generalising: this file passed 21/21 on its own while its central guarantee
was not being checked at all in a multi-study run. A study's leakage test passing in isolation is not
evidence that CI is running it. Credit to the verifying agent, who caught this; I had only ever run
this file next to `tests/test_core.py`, which does not import a `pipeline` module and so never
triggered the clash.
