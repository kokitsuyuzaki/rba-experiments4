# N0073 — dual-track transcriptomics of human folliculogenesis

GSE107746 pairs oocytes and granulosa cells from the same follicles across developmental stages. The paper
filters and TMM-normalises all 148 libraries, builds a WGCNA network per compartment, prioritises three
stage-informative modules in each by correlating their eigengenes with ordered stage, and then reports
repeated stratified 5-fold cross-validation of an Elastic Net multinomial classifier over five feature spaces.
The oocyte headline is a mean balanced accuracy of 0.914 from the three prioritised eigengenes; the granulosa
headline is 0.839 from the DE-derived gene panel. The paper is explicit that this is "an internal validation
layer for the developmental structure already established by PCA, differential expression, enrichment
analysis, WGCNA, and cross-layer integration, rather than as an external predictive benchmark" — which is a
fair description of a cross-validation run over features chosen from the same samples.

## Cohort and what could not be rebuilt

The cohort reproduces exactly: **148 libraries**, 77 oocyte (Primordial 17, Primary 25, Secondary 12, Antral
23) and 71 granulosa (Primordial 8, Primary 15, Secondary 6, Antral 24, Preovulatory 18).

Two things could not be rebuilt and are recorded rather than measured.

**The TMM step is untestable.** GEO deposits only a log2 FPKM table for this series, no counts. The edgeR
low-expression filter and the TMM normalisation the Methods describe cannot be refitted inside a fold, nor can
their all-sample version be reproduced. A top-4,000-by-variance filter stands in for the filter, identically
in every condition. The deposited log2 FPKM values are themselves a within-library transform and are left in
place everywhere (RAW_MISSING).

**cutreeDynamic has no Python implementation.** Average linkage on the topological overlap matrix collapses to
two giant modules at every cut from 2 to 300 clusters, so it cannot stand in. Ward linkage cut at 40 clusters
with a minimum module size, followed by the eigengene merge at the paper's merge height, gives **12 oocyte
modules** (251, 247, 236, 161, 140, 98, 86, 73, 55, 51, 50, 41 genes) and **10 granulosa modules**. The
substitution is identical in every condition. The resulting structure behaves as the paper's does: the
dominant oocyte eigengene correlates with ordered stage at |r| = 0.904, the dominant granulosa one at 0.876.

## A0: the oocyte headline reproduces, the ranking does not

Condition A is the paper's own order of operations — filter, modules and module choice on all samples, then
repeated stratified 5-fold CV — and the paper reports a fold mean, so the fold mean is what is compared.

Oocyte, mean balanced accuracy over 20 five-fold schemes:

| feature space | A (paper's order) | B (fold-confined) | published |
|---|---|---|---|
| selected eigengenes | **0.8829** | 0.8817 | **0.914** |
| all eigengenes | 0.8803 | 0.9138 | 0.808 |
| DE panel | 0.9001 | 0.8620 | 0.775 |

The headline reproduces: 0.8829 against 0.914 is a gap of 3.1 points. Pooled over folds rather than averaged
the figure is 0.8822, with accuracy 0.900 against the published 0.921 and macro F1 0.894 against 0.921 -- both
within the plan's 5-point band as well.

The **ranking does not**. The paper reports a 14-point spread with the compact eigengene space clearly first
(0.914 against 0.808 and 0.775). Measured under the paper's own order the three spaces rebuilt here span
2 points and the DE panel is nominally first. This is a reproduction failure of the ranking claim, not a
leakage result, and it is recorded as such: nothing was tuned to chase the published spread.

## A versus B, oocyte

A and B share the 77 libraries, the 20 seeds, the same stratified 5-fold splits, the same standardised Elastic
Net, and mean balanced accuracy over folds. Only the samples each fitted step saw differ.

| condition | fold-mean balanced accuracy |
|---|---|
| A | 0.8829 |
| B | 0.8817 |
| C_vargenes | 0.8812 |
| C_wgcna | 0.8684 |
| C_modsel | 0.8613 |
| K_vargenes | 0.8728 |
| K_wgcna | 0.8764 |
| K_modsel | 0.8841 |

**Delta = +0.45 points, 95 % CI −9.1 to +11.9.** The interval is 21.0 points wide and contains zero, which
trips the plan's Inconclusive clause before any later clause is reached, so **inconclusive** is the recorded
verdict. The reason is the cohort, not the pipeline: 77 libraries over four ordered stages means a fold holds
three or four samples of the smallest class, and one misclassification moves balanced accuracy by several
points. Every single-step condition lands within 2.2 points of A, so on the evidence available the leak is
small — the design simply cannot resolve it.

## A versus B, granulosa: the one large effect

The granulosa compartment's own published claim is that the DE-derived panel is the best space there, at
0.839. That arm's one fitted supervised step is the stage-contrast gene panel, and it behaves completely
differently from the eigengene machinery.

| condition | fold-mean balanced accuracy |
|---|---|
| A | **0.8838** |
| B | **0.7116** |
| C_vargenes | 0.8697 |
| C_depanel | 0.7245 |
| K_vargenes | 0.7245 |
| K_depanel | 0.8697 |

**Delta = +16.5 points**, 95 % CI −0.6 to +33.5. The DE panel carries 15.5 of those 16.5 points on its own;
the variance filter carries 1.3; the interaction is −0.3. And the ranking reverses: under A the DE panel is
the best granulosa space (0.8838 against all eigengenes 0.8370 and selected eigengenes 0.7999), while under B
**all eigengenes (0.8569) beat the DE panel (0.7116)** — the paper's chosen space falls to last.

That is precisely the Reversed clause's condition. It is not the recorded verdict, because Inconclusive is
applied before Reversed and this interval is 34.1 points wide and straddles zero on 71 libraries. The verdict
recorded is the rule's; the reading is in `conclusion_rule_note`. The substance is not ambiguous: a supervised
panel of 100 stage-contrast genes chosen from all 71 libraries is worth about sixteen points of balanced
accuracy, and without it the compartment's preferred representation is a different one.

## The modules are not the modules

The most striking measurement in this study involves no test set at all. Refitting the variance filter, the
network and the module choice inside each training fold and comparing the chosen modules' genes with the
all-sample ones:

| track | gene-level Jaccard, mean | minimum | mean |r| of the fold's top three eigengenes with stage |
|---|---|---|---|
| oocyte | **0.074** | 0.040 | 0.81 |
| granulosa | **0.065** | 0.040 | 0.76 |

A fold's three prioritised modules share about seven per cent of their genes with the paper's — and summarise
the same axis just as well. Classification is unaffected because the eigengenes are near-collinear whichever
genes carry them; the *gene lists* are almost entirely unstable. So turquoise, royalblue and blue in the
oocyte network, and turquoise, magenta and orangered4 in the granulosa network, are not module memberships a
fold-confined analysis would have named. Everything the paper builds on those memberships — hub-gene
prioritisation, cross-compartment overlap, the HSP90AA1 story — rests on one draw from a distribution whose
spread was never measured.

That is the lesson of this one: the predictive number survives, and the biological object does not. 正しい手順
を踏もう。

## Recorded restrictions

- RAW_MISSING: no counts are deposited, so the edgeR filter and TMM normalisation are untestable; a variance
  filter stands in, identically in every condition.
- Ward linkage at 40 clusters in place of `cutreeDynamic`, identically in every condition.
- The integrated panel and the selected-hub space are not rebuilt; they are compositions of the two spaces that
  are, and the ranking comparison uses the three rebuilt spaces only, which is stated wherever it is used.
- The repetition count is the plan's 20 for every condition in both tracks.
