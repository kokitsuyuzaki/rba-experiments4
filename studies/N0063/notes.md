# N0063 — iron-metabolism genes in paediatric asthma

Three GEO series are merged, quantile-normalised and batch-corrected; limma then finds the differentially
expressed genes, which are intersected with a 179-gene iron-metabolism list to give 15 IMRDEGs; SVM-RFE cuts
those to four; and a LASSO risk score on C19orf12, IREB2, XK and GDF15 is reported with an AUC of 0.69. Every
one of those steps was fitted on all 283 children before the 10-fold cross-validation that the paper reports.

## The cohort reproduces exactly; the DEG count does not

The merged cohort comes out at **283 samples, 155 asthmatic and 128 control**, matching the paper. Getting
there needed one inference the paper does not state. GSE40888 deposits 105 arrays, but the paper's Table 1
gives 22 asthmatic and 13 control children for it. Only the **35 unstimulated ("M (no stimulation)") arrays**
of the 105 give those counts, and they give them uniquely: 14 allergic-asthmatic plus 8 non-allergic-asthmatic
against 13 controls. That subset is used, and it is the first of the study's two assumptions.

The second is larger. The paper reports **775 up- and 771 down-regulated genes at BH < 0.05 with
|logFC| > 0**. A correctly merged, quantile-normalised, ComBat-corrected matrix of those 283 samples yields
**26**. The number does not depend on the choice of pipeline:

| matrix | genes at BH < 0.05 |
|---|---|
| raw merged | 0 |
| quantile only | 40 |
| ComBat on raw | 19 |
| quantile + ComBat (the paper's order) | 26 |
| GSE27011 alone | 95 |
| GSE40888 alone | 0 |
| GSE40732 alone | 0 |

limma and Welch agree to within a few genes throughout. 1,546 significant genes are not reachable from these
three series at that threshold; the most likely explanation is that the published count comes from an
uncorrected concatenation in which the series difference itself is the signal, but the paper gives no numbers
that would settle it, so this is recorded as a non-reproduction and not diagnosed.

Because the threshold rule yields only four iron-metabolism genes where the paper names fifteen, the primary
selection rule was changed to the **rank rule at the paper's own reported count**: the top 15 iron-metabolism
genes by limma p-value. That rule recovers **13 of the paper's 15 named IMRDEGs**, missing IREB2 and KLHL3 and
gaining ATP13A2 and WNK4. It is used in every condition, so it cannot favour either arm. This substitution is
the study's F3 assumption and is why the fidelity is F3 rather than F2.

## A0: the published AUC is a resubstitution figure, and it reproduces

Fig 8D's 0.69 is the ROC of the risk score computed on the whole combined dataset — the same samples that the
normalisation, the batch correction, the gene filter and SVM-RFE all saw. Reproducing it on its own terms:

| genes kept by SVM-RFE | resubstitution AUC | accuracy |
|---|---|---|
| 1 | 0.6303 | 0.6042 |
| 2 | 0.6537 | 0.6078 |
| 3 | 0.6831 | 0.6360 |
| **4** | **0.6858** | 0.6360 |
| 5 | 0.6959 | 0.6466 |
| 7 | 0.7055 | 0.6643 |
| 15 | ~0.71 | — |

At four genes the AUC is **0.6858** against the published **0.69**: a gap of 0.4 points, so **reproduced**. The
four genes chosen are ABAT, ATP13A2, C19orf12 and GDF15 against the paper's C19orf12, IREB2, XK and GDF15 —
two of four shared, the difference traceable to the two IMRDEGs the rank rule misses.

Two things in the paper are recorded separately from the leakage result, as the brief requires. The headline
0.69 is an apparent, resubstitution figure, not a cross-validated one; and the curve above shows that four
genes is not even its own maximum — accuracy and AUC both keep rising to seven. The paper's one cross-validated
number is the SVM 10-fold accuracy 0.6835 at four genes, and the sentence "the best accuracy being observed
for four genes (0.6835)" is what fixes the gene count, on the same cross-validation that is then reported as
the model's performance.

## A versus B

A and B share the 283 samples, the 20 seeds, the paper's own stratified 10-fold splits, the LASSO risk-score
estimator, the SVM-RFE gene-count grid with its 3-fold inner loop, and pooled out-of-fold AUROC. The only
difference is which samples the quantile reference, ComBat, the limma filter and SVM-RFE were fitted on.

| condition | AUROC | accuracy | balanced accuracy |
|---|---|---|---|
| A — everything on all 283 | **0.6178** | 0.6004 | 0.5999 |
| B — everything inside the fold | **0.5469** | 0.5364 | 0.5313 |
| C_quantile | 0.6178 | 0.6005 | 0.6001 |
| C_combat | 0.6197 | 0.5956 | 0.5930 |
| C_deg | 0.6292 | 0.6039 | 0.6011 |
| C_svmrfe | 0.5395 | 0.5304 | 0.5259 |
| C_tuning | 0.6178 | 0.6004 | 0.5999 |
| K_quantile | 0.5465 | 0.5364 | 0.5312 |
| K_combat | 0.5459 | 0.5367 | 0.5325 |
| K_deg | 0.5395 | 0.5330 | 0.5290 |
| K_svmrfe | 0.6267 | 0.6014 | 0.5989 |
| K_tuning | 0.5469 | 0.5364 | 0.5313 |

**Delta = +7.09 points, 95 % CI −0.6 to +15.2.** Over the 5-point threshold, so **attenuated**.

The decomposition is about as clean as this audit gets. Correcting the quantile step alone moves the AUROC by
0.0000; ComBat alone by −0.002; the limma/iron-list filter alone by −0.011 — all three *help* slightly or do
nothing. Correcting **SVM-RFE alone costs 7.82 points**, and its interval, 1.45 to 15.50, is the only
single-step interval that excludes zero. From the other side, SVM-RFE as the only leaking step gives 0.6267,
within 1 point of A, with K_svmrfe − B = 7.97 points, CI 0.08 to 17.32. The interaction term is +0.60 points,
so the single steps account for essentially all of the gap.

So the whole effect is the supervised gene selection, and nothing else. The two steps the paper's own limitation
section would point at — merging across platforms and batch-correcting — are worth nothing here. The tuning
step is worth exactly zero because the grid selected **one** gene in all 200 folds of all twelve conditions;
the tuned gene count is degenerate, which is itself worth saying, because the paper's whole case for "four
genes" rests on a curve that a fold-confined search does not reproduce.

## The label in the design matrix, as a bound

Two papers in this audit handed their batch correction the outcome labels, which is a much larger mechanism
than fitting on all samples, so it was run here as a bound even though the paper does not describe it: the
Methods name only `combat` from sva and give no design matrix. With the outcome in the design, the corrected
matrix differs from the batch-only one by at most 0.73 expression units, and a second A/B pair on the same
samples, folds and seeds gives **A 0.5963, B 0.5487, delta 4.76 points** — *smaller* than the batch-only delta
of 7.09, not larger. On this cohort, what the design matrix contains is not where the effect lives; which
samples SVM-RFE saw is.

## What the selection does across folds

With no test set involved at all, refitting the 15-gene iron-metabolism filter inside each training fold gives
a mean Jaccard of **0.61** against the all-sample set (minimum 0.36, median 15 genes — the count is fixed by
the rank rule, so only the membership moves). Two in five of the named genes change from fold to fold. The
paper's fifteen are one draw from that distribution, and the four that survive SVM-RFE are a draw from a
narrower one still.

## The honest reading

A0 reproduces, and the conclusion is attenuated by the plan's threshold. But the two numbers that matter most
are not in that sentence. The published 0.69 is a resubstitution figure that the paper presents as the model's
discrimination. And the corrected model's bootstrap interval is **0.502 to 0.593** — its floor is two
thousandths above chance. The plan's Reversed clause asks whether the corrected interval *includes* chance; it
does not, by one thousandth, so the recorded verdict is attenuated rather than reversed
(`studies/N0063/chance.json`). A 95 % interval whose lower bound is 0.502 in a 283-child cohort is not
evidence of "moderate diagnostic discrimination", whichever clause the arithmetic lands in.

正しい手順を踏もう。

## Recorded restrictions

- GSE40888's 35 unstimulated arrays, inferred from the paper's own counts (METHOD_UNDERSPECIFIED).
- The rank rule at 15 genes in place of the unreproducible BH threshold; identical in every condition.
- Search budget reduced from a scan of 1..15 to the grid 1, 2, 4, 8, 15 with a 3-fold inner loop, identically
  in every condition; the chosen count was 1 in every fold of every condition, so the reduction is inert.
- GPL16025 carries no gene-symbol column; its GenBank accessions were mapped through GPL6244's own
  GenBank-Accession field, giving 17,731 shared symbols, 166 of the 179 iron-metabolism genes and all 15 of
  the paper's named IMRDEGs.
