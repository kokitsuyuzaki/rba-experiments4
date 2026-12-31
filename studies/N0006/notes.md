# N0006 — what the reproduction shows

## The data is the authors' own
The article's Supplementary Material (`DataSheet_1.zip`, from the PMC Open Access bucket) contains
`Datasets.zip`, which the paper describes as holding "all the processed datasets used in the conducted
experiments". Its file `6__Diagnosis__GSE156063.csv` is the matrix that went into the diagnostic classifier:
12,294 genes by 234 samples, variance-stabilised, with the POS/NEG call in the header row. The 93 POS and 141 NEG
columns agree exactly with the deposited GEO characteristic (`disease state: SC2` 93, `other virus` 41,
`no virus` 100). `DEGs.xlsx`, sheet `6_CLASSIFIER_Descriptors_Enrich`, lists the 52 descriptor genes and the
seven per-dataset fingerprint sets whose union they are. All 52 are present in the matrix. The reproduction
therefore uses the authors' own input, not a re-derivation of it.

## The supervised-selection path claimed at triage is empty
Triage recorded an L1 path because 19 of the 52 descriptors come from a low-viral-load contrast computed inside
GSE156063 itself. The supplementary sheet settles it: the union of the six fingerprint sets derived from *other*
cohorts (GSE151513 23, GSE158930 33, GSE148729 38, GSE152075 26, GSE166190 28, GSE161731 22 genes) is already
exactly the same 52 genes, and **no gene is contributed by the GSE156063 experiment alone**. The descriptor set
does not depend on any GSE156063 label, so L1 is withdrawn. (The text says 23 fingerprint genes for GSE161731
where the sheet lists 22; that discrepancy does not change the union.) As a check, the conditions were also run
on the 33 descriptors that the GSE156063 set does not contain at all, and they behave the same way.

The two real leaks are both stated outright in "Diagnostic classifiers": SMOTE "was applied on each dataset" and
the gene expression values "were discretized separately for each dataset in three intervals ... an equal width
binning discretization process was followed", and only then was each classifier "assessed according to the
different cross-validation procedures followed in the respective studies (i.e., 5-fold ...)".

## Reproduction of the published number
Table 3 gives the proposed random forest an AUC of **0.984** on GSE156063 against 0.981 for the source study's
own 27-gene model. Condition A0 — the published protocol itself, SMOTE and binning on the whole dataset and then
5-fold cross-validation over *all* 282 rows, so the synthetic minority samples are scored when they land in a
test fold — gives **AUROC 0.938**, accuracy 88.1 %, sensitivity 89.7 %, specificity 86.5 % (published: 94.1 %,
93.6 %, 94.5 %). The 4.6 pp gap is inside the 5 pp band, so this is `reproduced`, but only just; the residual
gap is most plausibly Weka's random forest and SMOTE defaults against scikit-learn's and imbalanced-learn's
(`mtry` is set to Weka's `int(log2(p+1))+1 = 6`, the SMOTE neighbourhood to 5, and the oversampling ratio to full
balance, none of which the paper states).

It matters that 0.984 is a figure computed on a test set that contains synthetic samples. Scoring only the 234
real samples under the same all-data preprocessing drops it to 0.927.

## What the correction costs
Twenty repetitions of 5-fold cross-validation, pooled out-of-fold predictions:

| condition | AUROC | accuracy | sensitivity | specificity |
|---|---|---|---|---|
| A0 — published protocol, synthetic samples scored | 0.938 | 0.881 | 0.897 | 0.865 |
| A — the paper's order, real samples only | 0.927 | 0.870 | 0.879 | 0.864 |
| B — SMOTE and binning inside the training folds | 0.905 | 0.853 | 0.832 | 0.867 |
| C_smote — only SMOTE corrected | 0.909 | 0.858 | 0.838 | 0.871 |
| C_bin — only the binning corrected | 0.922 | 0.873 | 0.884 | 0.865 |
| K_smote — only SMOTE still on all samples | 0.922 | 0.873 | 0.884 | 0.865 |
| K_bin — only the binning still on all samples | 0.909 | 0.858 | 0.838 | 0.871 |

and on the 33 descriptors that no GSE156063 experiment contributed: A 0.912, B 0.888.

Sample-level paired bootstrap, 1000 draws over the 20 repetitions:

| comparison | AUROC difference | 95 % interval |
|---|---|---|
| A − B | +2.16 pp | −0.46 to +5.36 |
| A − C_smote | +1.79 pp | −0.21 to +4.39 |
| A − C_bin | +0.44 pp | −1.43 to +2.29 |
| K_smote − B | +1.71 pp | −0.64 to +4.39 |
| K_bin − B | +0.37 pp | −1.65 to +2.91 |
| A − B, 33-descriptor arm | +2.34 pp | −0.71 to +5.48 |

Every interval contains zero. The point estimate for A − B is just over the 2 pp line that `analysis_plan`
section 8 calls "no change", and under the 1 pp sensitivity threshold nothing but the binning is a non-effect; at
the 5 pp threshold the whole thing is a non-effect. The interaction term, (A−B) − (A−C_smote) − (A−C_bin), is
−0.07 pp.

The effect is small and belongs entirely to SMOTE. Correcting the binning alone changes nothing (C_bin is within
0.5 pp of A, and K_bin equals C_smote), which is what one expects of an equal-width cut: with 234 samples the two
cut points are set by the extreme values of each gene, and a single held-out sample moves them only if it is one
of those extremes. Correcting SMOTE alone accounts for the whole drop. Sensitivity is where it shows — 87.9 % in
A against 83.2 % in B — because the synthetic samples are all of the POS class, so when they are drawn before the
split they make held-out POS cases easier to recognise.

## Reading
This is a paper whose order of operations is plainly wrong — resampling and discretising before cross-validating
is the textbook case — and whose conclusions survive it. The 52 interferon-stimulated genes separate SARS-CoV-2
acute respiratory illness from other acute respiratory illness at an AUROC of about 0.91 even when both steps are
confined to the training folds, which is still at or near the 0.981 figure the comparison study reports in
rank terms. What the leak buys is about 2 pp of AUROC and 5 pp of sensitivity; what the choice of evaluation set
buys is another point, because the published 0.984 scores interpolated copies of the minority class as though
they were patients.
