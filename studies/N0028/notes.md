# N0028 — what the reproduction shows

## The dataset and what reproduces
The combined discovery dataset is GSE56815 (40 low / 40 high bone mineral density) plus GSE56814 (31 low / 42
high), which parses to exactly the **153 samples, 71 cases and 82 controls** of Table 1 and of the Results text
("including 71 OP patients and 82 healthy control samples"). The two series sit on different platforms, GPL96
(22,283 probe sets) and GPL5175 (22,011 transcript clusters), so the merged matrix can only be built through gene
symbols. The paper never states how it collapsed probes or how many genes the merged matrix has, so this audit
maps with the current GEO platform annotations, keeps the highest-mean probe per symbol inside each series, and
intersects the two symbol spaces, which gives **10,997 genes**. That choice is an assumption and it is the main
reason the intermediate counts do not match:

| step | published | here |
|---|---|---|
| differentially expressed genes, combined dataset (P<0.05) | 822 | 1,497 |
| differentially expressed genes, GSE83148 (P<0.05, \|logFC\|>1) | 776 | 733 |
| intersection of the two lists | 43 | 91 |
| genes kept by LASSO at minimum binomial deviance | 18 | 31 |

Seventeen of the eighteen published HBV-related genes exist in the merged gene space, and the selection run on
all 153 samples recovers seven of them (AIM2, CDC42EP3, GNMT, GSN, NCKAP1L, RCAN2, SCD5). The cascade therefore
has the same shape but is roughly twice as permissive here; the published 822 differentially expressed genes out
of a merged matrix of this size is in fact *below* the 5 % that an unadjusted P<0.05 threshold would give by
chance, which suggests the paper's merged gene universe was considerably smaller than the one reconstructed here.

Despite that, the reported performance reproduces: the held-out fifth gives **AUROC 0.863** against the published
**0.83** for the internal validation set, a difference of 3.3 pp, which is `reproduced` by the rule in
`analysis_plan` section 7. There is no A0 condition — no code was released, so the authors' own 0.8:0.2 split
cannot be rerun — and the comparison is therefore against condition A.

## What the leak is
Every gene-selection step ran on the whole combined dataset and used every sample's label: "The R package 'limma'
was used to perform gene differential expression analysis on the combined datasets of GSE56815 and GSE56814",
then LASSO "to further select genes within both the combined dataset", then "the 'caret' package was utilized to
compare the effects of recursive feature elimination (RFE) between models such as Random Forest (RF), Support
Vector Machine (SVM), and Gradient Boosting Machine (GBM), to determine the final HRGs". Only after all of that
does the paper say "The combined dataset was divided into a training set and an internal validation set in an
0.8:0.2 ratio". Normalisation and batch-effect removal with sva/limma were likewise fitted on the merged matrix.
The 31 held-out samples thus helped choose the 18 genes on which they were later scored.

## What the correction costs
With the same 20 repeated 0.8:0.2 splits, the same model and the same search budget:

| condition | AUROC | accuracy | sensitivity | specificity |
|---|---|---|---|---|
| A — the paper's order | 0.863 | 0.771 | 0.646 | 0.874 |
| B — every step inside the training 80 % | 0.667 | 0.613 | 0.514 | 0.694 |
| C_qnorm — only quantile normalisation corrected | 0.863 | 0.771 | 0.646 | 0.874 |
| C_combat — only the batch correction corrected | 0.866 | 0.773 | 0.650 | 0.874 |
| C_select — only the gene selection corrected | 0.667 | 0.613 | 0.471 | 0.729 |
| K_qnorm — only quantile normalisation still outside | 0.666 | 0.613 | 0.518 | 0.691 |
| K_combat — only the batch correction still outside | 0.669 | 0.613 | 0.475 | 0.727 |
| K_select — only the gene selection still outside | 0.868 | 0.771 | 0.639 | 0.879 |

The whole effect is the supervised gene selection. Correcting it alone reproduces B to within 0.1 pp, and leaving
it alone outside the fold reproduces A to within 0.6 pp; the two unsupervised steps, quantile normalisation and
ComBat, move the AUROC by less than half a point in either direction. There is essentially no interaction.

Sample-level paired bootstrap, 1000 draws over the 20 repetitions:

| comparison | AUROC difference | 95 % interval |
|---|---|---|
| A − B | +19.56 pp | +3.57 to +41.25 |
| A − C_qnorm | −0.02 pp | −0.43 to +0.42 |
| A − C_combat | −0.36 pp | −8.19 to +10.42 |
| A − C_select | +19.52 pp | +3.51 to +43.70 |
| K_qnorm − B | −0.06 pp | −3.03 to +1.75 |
| K_combat − B | +0.21 pp | −11.97 to +11.43 |
| K_select − B | +20.13 pp | +3.80 to +42.74 |

The A−B interval excludes zero but is 38 pp wide: with 31 held-out samples per repetition, and 14 cases among
them, a single AUROC estimate is coarse. The interaction term, (A−B) − (A−C_qnorm) − (A−C_combat) − (A−C_select),
is +0.42 pp, so the three steps are effectively additive and the selection is all of it.

A second symptom of the same problem: the 31 genes chosen on all 153 samples are reproduced exactly by every
condition in which the selection stays outside the fold (Jaccard 1.0 for A and C_qnorm), while under condition B
the per-fold selections overlap that reference set at a Jaccard of only 0.39. The published 18-gene signature is
not a stable property of this cohort; it is a property of this cohort's particular 153 samples.

## Reading
The published internal-validation AUROC of 0.83 is reproducible, but it is a figure that the held-out samples
helped produce. An honest 0.8:0.2 evaluation of the same cascade on the same cohort gives an AUROC around 0.67 —
still above chance, but not the "good predictive ability" the paper claims, and below the 0.762 and 0.848 of the
two comparison models the Discussion contrasts it with. The external cohorts GSE7429 (0.74) and GSE7158 (0.70)
were never part of the combined dataset and are unaffected by this; they are the part of the paper's evidence
that does not depend on the order of operations, and they sit closer to the corrected figure than to 0.83.
