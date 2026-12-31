# N0051 — what the reproduction shows

## The cohort

344 patients of TCGA-LIHC with tumour RNA-seq and an overall survival of at least 30 days, 123 of them dead,
median follow-up 630.5 days. The paper reports 342 after the same exclusion from 377 cases. The two-patient
difference comes from the follow-up fields, not from the filter: `diagnoses.0.days_to_last_follow_up`, the field
a straightforward GDC clinical export gives, is empty for 34 of the 245 living patients, and the `follow_ups`
entity of the same endpoint was fetched to fill them. Nothing was adjusted to land on 342.

## The published model validates; the published pipeline does not reproduce

These are two different questions and they get two different answers.

**The signature itself reproduces.** Scoring the paper's own published formula — HPN-AS1 −0.49, MED8-AS1 0.83,
MKLN1-AS 0.96, SREBF2-AS1 0.27, ZNF232-AS1 0.08 — on all 344 patients of this matrix gives a c-index of
**0.704** against the paper's 0.707 for the same signature on the entire dataset, and 1-, 3- and 5-year AUCs of
**0.745, 0.712, 0.713** against the paper's entire-set 0.760, 0.726 and 0.683. All five lncRNAs are in the
matrix. So the expression values, the survival labels and the risk score are right.

**Refitting the paper's selection cascade gives a different model.** Run on all 344 patients, the three screens
as the paper describes them keep 379 differentially expressed lncRNAs of 6,386, 166 that are also co-expressed
with a pyroptosis-related gene, and **72 that pass univariate Cox at P < 0.05 — against the paper's 71**. The
LASSO at alpha 0.0709 and the AIC reduction then leave **four** lncRNAs, not five, and none of them is one of
the paper's: AP003469.2 (0.138), AC009779.2 (0.208), AL049840.5 (0.219), AL117336.2 (0.341).

Where the paper's five are lost is specific and worth recording: **four of the five fail the differential
expression filter** (P < 0.05 and |log2FC| >= 1 against the 50 solid-tissue normals). Only ZNF232-AS1 survives
all three screens, and it is not picked by the LASSO. The counts tell the same story from the other side — the
paper reports 307 PR-lncRNAs of 4,668 and 209 of those differentially expressed, while this matrix of 6,386
expressed lncRNAs yields 379 differentially expressed and 166 after both filters.

The co-expression filter is where the two cascades diverge most, and the divergence is the opposite of what the
later counts suggest: on its own, |Pearson R| > 0.4 with P < 0.001 against at least one of the 52 pyroptosis
genes keeps **2,703 of the 6,386 lncRNAs here (42%)**, against the paper's 307 of 4,668 (6.6%). A filter that
admits two in five features is not doing the work the paper's did. The paper states no transform, and these
correlations are computed on TPM as deposited; a log transform, a per-gene standardisation or a requirement to
correlate with more than one pyroptosis gene would each tighten it, and the paper's text distinguishes none of
them. No alternative was adopted, because choosing the one that lands nearest 307 would be fitting the pipeline
to the paper's numbers. The choice is in any case common to every condition, so it cannot bias the A/B contrast.
The paper gives no annotation release, no quantification pipeline, no expression filter and no software for the
differential expression test either, so the 4,668-lncRNA starting matrix cannot be rebuilt; that, rather than
any step of the modelling, is what the cascade fails to reproduce.

## Moving the fitted steps inside the loop

20 random 7:3 splits, 104 testing patients each; conditions differ only in where the three screens are fitted.

| condition | c-index | AUC 1 y | AUC 3 y | AUC 5 y |
|---|---|---|---|---|
| A (all three screens on all 344) | 0.629 | 0.677 | 0.626 | 0.600 |
| B (all three inside the training part) | 0.637 | 0.683 | 0.629 | 0.572 |
| C_de (only differential expression corrected) | 0.630 | 0.683 | 0.623 | 0.590 |
| C_coexp (only co-expression corrected) | 0.636 | 0.677 | 0.634 | 0.596 |
| C_ucox (only univariate Cox corrected) | 0.627 | 0.677 | 0.623 | 0.582 |
| K_de (only differential expression still global) | 0.629 | 0.673 | 0.622 | 0.574 |
| K_coexp (only co-expression still global) | 0.639 | 0.689 | 0.630 | 0.583 |
| K_ucox (only univariate Cox still global) | 0.648 | 0.691 | 0.645 | 0.599 |

**A − B on the paper's own metric, the 1-year AUC, is −0.60 pp, 95% paired bootstrap [−16.3, +20.2] pp**; on the
c-index it is −0.87 pp [−13.0, +10.4]. Both point estimates are negative, that is, the corrected pipeline scores
slightly *higher*. The per-step contributions are the same size as nothing at all: A − C_de = −0.53 pp
[−12.9, +11.6], A − C_coexp = +0.08 pp [−15.8, +15.2], A − C_ucox = +0.08 pp [−8.8, +10.5]. Across the eight
conditions the whole spread of the 1-year AUC is 1.8 pp and of the c-index 2.0 pp, against a standard deviation
of 5.2 pp across the 20 splits for condition A alone.

The honest reading is that the leak's effect here is not measurable: the point estimate is below the plan's 2 pp
"no change" threshold, but the intervals are 25 to 35 pp wide, because a time-dependent AUC on 104 patients with
roughly 20 deaths inside the first year is an extremely noisy quantity. Nothing can be concluded about the sign.

A structural reason supports the small point estimate. Of the three leaking steps only the univariate Cox screen
uses the outcome, and it is a per-feature marginal filter applied to 166 candidates at P < 0.05 — the kind of
screen that, with 123 events, admits a feature on roughly the same evidence that the subsequent LASSO would use
anyway. The other two steps use no labels at all, and the two per-step conditions that isolate them
(C_de, C_coexp) move nothing.

## Verdict against the published value

The primary target is the testing-set 1-year AUC, published as 0.735. Condition A averages **0.677** over 20
splits. The gap of 5.8 pp alone would make this "partial", but the published value sits inside the 2.5 to 97.5
percentile range of A across the splits, **[0.618, 0.777]** (the paper reports a single random 7:3 split and
gives no seed, so that range is the right reference), which by section 7 of the plan makes it **reproduced**.
The other two horizons are not: the published testing-set 3-year AUC of 0.763 against A's 0.626 is a 13.7 pp gap
and lies above A's range of [0.527, 0.698], and the 5-year 0.714 against 0.600 is 11.4 pp, above A's
[0.473, 0.668]. The paper's own numbers are odd in the same place — its testing-set 3-year AUC of 0.763 exceeds
its training-set value of 0.718 — which is what a single favourable split looks like.

## What this does to the paper's claim

The claim audited is a discrimination level. Condition A reproduces the primary published value, and A − B on
that value is −0.6 pp with an interval that spans ±20 pp, so by section 9 of the plan the conclusion is
**Inconclusive**: the point estimate says the leak changed nothing, and the data cannot rule out that it changed
a great deal in either direction. The substantive finding of this study is a different one and does not depend
on the A/B contrast: the published five-lncRNA risk score reproduces almost exactly on an independently rebuilt
matrix (c-index 0.704 against 0.707), while the selection procedure that is supposed to have produced it,
rerun from the paper's own description, produces neither those five lncRNAs nor their performance.
