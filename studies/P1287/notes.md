# P1287 — what the reproduction shows

## The paper does report cross-validated performance
The suspicion that this paper reports no cross-validated predictive performance is not borne out.
Section 3.5 says "The leave-one-out cross validation was employed since we set CV = T", and Table 3
gives, for each of the twelve profiles of Table 1, the leave-one-out confusion matrix with the number of
PC loadings used, a Fisher exact p-value and an odds ratio. Accuracy follows exactly from those confusion
matrices, so the paper is eligible and `NO_CV_METRIC` does not apply. What Table 3 does **not** give is
any score, so AUROC has no published counterpart; accuracy is therefore the primary metric here.

## Reproduction of the published numbers
The primary dataset is the HCC mRNA profile GSE45114 (the abstract carries no performance value, so the
first task of the Results is used, and the first block of Table 3 is HCC mRNA). Its series matrix holds
23,232 probes and 49 samples — exactly the 269 selected + 22,963 non-selected probes and the 24 tumours +
25 controls of Table 1, the controls being the pericancerous tissues, the only non-tumour samples in the
series.

Standardising each sample over the probes, decomposing the matrix, taking the components whose sample
loadings separate the groups at t-test p < 0.05, and applying the chi-square rule with a
Benjamini-Hochberg cut of 0.01 selects **269 probes**, the number the paper reports. The separating
components are PC2, PC3 and PC4 (p = 5.0e-9, 7.4e-5, 2.0e-6; PC1 p = 0.95), so the chi-square has three
degrees of freedom.

Leave-one-out with linear discriminant analysis on the first L = 4 recomputed PC loadings and
prior = rep(1/2, 2) gives **46 of 49 correct** — 25 of 25 controls and 21 of 24 tumours — against the
published 45 of 49 (25 of 25 controls, 20 of 24 tumours). The error structure is identical, every error
being a tumour called control, and the two tables differ by one sample. 0.939 against the published
0.918 is a 2.0 pp difference, which the plan's rule calls **reproduced**. The remaining sample is not
chased: three settings the paper does not state (which components are candidates for Omega, the range of
the trial-and-error over L, and how the 136 missing values were handled) are each capable of moving one
sample, which is why the fidelity is recorded as F3.

## Moving the fitted steps inside the loop
| condition | correct of 49 | accuracy | AUROC | L chosen |
|---|---|---|---|---|
| A0 published: everything on 49 samples, L = 4 | 46 | 0.939 | 0.957 | 4 |
| A everything on 49 samples, L by the reported loop | 46 | 0.939 | 0.953 | 3 |
| B everything inside the fold, L by inner CV | 45 | 0.918 | 0.952 | 3, 4, 5, 7 |
| C_select only the probe selection inside the fold | 47 | 0.959 | 0.957 | 4 |
| C_feat only the second decomposition inside the fold | 47 | 0.959 | 0.957 | 4 |
| C_tuning only the choice of L inside the fold | 45 | 0.918 | 0.943 | 3, 4, 7, 8, 9 |
| K_select only the probe selection on all samples | 46 | 0.939 | 0.953 | 3, 4, 5, 8 |
| K_feat only the second decomposition on all samples | 44 | 0.898 | 0.948 | 3, 4, 7, 8, 9, 10 |
| K_tuning only the choice of L on the reporting CV | 47 | 0.959 | 0.957 | 4 |

A − B is **+2.0 pp of accuracy (one sample), paired bootstrap 95% CI [0.0, +6.1] pp**, and
+0.2 pp of AUROC, CI [−0.8, +1.2] pp. By the plan's 2 pp rule this sits exactly on the boundary: it is a
change at the 1 pp threshold, no change at the 5 pp threshold, and the interval contains zero. With 49
samples one misclassification is 2.0 pp, so nothing finer can be resolved here.

The per-step conditions say where the little that happens comes from, and it is not the part the method
is named after. Recomputing the probe selection inside each fold **raises** accuracy to 47 of 49
(A − C_select = −2.0 pp), and so does recomputing the second decomposition inside the fold. Only the
choice of L costs anything: moving it inside the fold drops accuracy to 45 of 49 (A − C_tuning = +2.0 pp),
and leaving only that choice on the reporting loop while everything else is corrected gives the best
result of all, 47 of 49. The paper's own L = 4 is one of several values that tie on the full data, and an
inner cross-validation on 48 samples picks L = 3, 4, 5 or 7 depending on the fold; the loss is the price
of that instability, not of the leak. The interaction term (A − B) − sum(A − C_i) is +4.1 pp, i.e. the
single-step effects do not add at all — unsurprising when every step changes accuracy by at most one
sample.

## Why the leak costs so little here
The probe list is barely fold-dependent: selection inside a fold picks 254 to 280 probes (median 268,
against 269 on all 49 samples) and such a fold-specific list shares a Jaccard index of 0.95 with the full
one, 0.92 with the other folds' lists. The components that carry the signal are also stable: PC2 of the
full matrix separates the groups at p = 5e-9, so dropping one of 49 samples does not change which
components the t test picks. When the selection and the embedding are that reproducible, fitting them on
49 rather than 48 samples adds nothing the classifier can use. The same was true of P1291, by the same
author and with the same family of method.

## What this does and does not settle
The audited quantity is the leave-one-out accuracy of Table 3 for one of the paper's twelve profiles.
The paper's actual subject — which miRNA-mRNA pairs are feasible — rests on the probe lists, not on the
classifier, and the probe lists themselves are selected with all the labels in hand (Omega comes from a
t test on all 49 labels). That those lists change by only a few probes when one sample is removed is
evidence about their stability, not about the pairs being real.

## What could not be done
- Only the primary profile (GSE45114) was analysed; the other eleven rows of Table 1 were not. Several of
  the accessions the paper prints disagree between Table 1 and Section 3.1: GSE19337 against GSE13937
  (ESCC miRNA), GSE84318 against GSE64318 (prostate miRNA), GSE28884 against GSE29173 (breast miRNA), and
  the fourth block of Table 3 is headed "Pancreatic cancer" although Table 1 and Section 3.1.4 have
  prostate cancer there. These are recorded, not resolved.
- No code was released, so there is no condition A0 in the F1 sense; A0 here is the published procedure
  reimplemented from the text, with the published L.
- The supplementary tables (the miRNA-mRNA pairs themselves) were not checked against the selection; the
  chi-square selection is what this audit reproduces, and it reproduces exactly.
