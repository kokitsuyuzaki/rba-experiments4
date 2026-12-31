# N0061 — what the reproduction shows

## The labels had to be rebuilt, and they check out against the paper
The Genomic Data Commons now records `primary_diagnosis` as "Acute lymphocytic leukemia" for all 378 cases of
TARGET-ALL-P2, so the subtype cannot be read from the repository field the paper's code used. The labels were
reassembled from the open TARGET ALL clinical supplements: 245 cases carry `T Cell ALL` in the Phase II
validation supplement, 103 carry `B-Precursor` in the Phase II discovery supplement, and the remaining 30 are
B-precursor by elimination, giving **245 T-ALL and 133 B-ALL**. The cross-tabulation of subtype against year
of diagnosis reproduces **Table 1 of the paper in all eight years exactly** (2004: 10/0, 2005: 39/0, 2006:
33/0, 2007: 20/40, 2008: 18/29, 2009: 12/81, 2010: 1/73, 2011: 0/22, T-ALL/B-ALL), and at file level the 387
files give the paper's "245 T-ALL and 142 B-ALL" with all nine duplicated cases B-ALL. That table also shows
why the batch correction matters: **year of diagnosis and subtype are almost collinear** — every case before
2007 is T-ALL and almost every case after 2009 is B-ALL.

## The reimplementation agrees with the authors' own R code
`TCGAanalyze_Preprocessing(cor.cut = 0.6)` flags **no outlier** (mean Spearman correlation 0.686 to 0.872), so
all 378 samples are kept, as in the paper. The Python reimplementation of `TCGAanalyze_Normalization(method =
"gcContent")` was checked against a run of the three TCGAbiolinks function bodies in R on the same matrix:
both give **60,513 x 378 normalised counts and 45,313 genes after the 25th-percentile filter**, and
**99.998% of the 22.9 million normalised values are bit-identical**, the rest differing by at most 1 count at a
rounding tie. The paper reports **42,271** genes at this point; the 3,042-gene difference is therefore not in
the normalisation but in the gene list that enters it, and could not be traced further — the paper does not say
which GDC release or gene annotation it started from.

## The leak is the subtype in ComBat's design, not the all-sample fit
The Methods name only the batch factor, but the released script
`TARGET_batch/TARGET_ALL_P2_bmp_batch_functions.R` passes `design.matrix = model.matrix(~subtype_group)` to
`TCGAbatch_Correction_updated`, which hands it to `sva::ComBat` as `mod`. The subtype label of all 378 samples,
including the 96 test samples, is therefore a covariate of the batch-effect fit whose residuals are the elastic
net's input. Evidence level **E3** for that path: the text is silent, the code settles it.

| condition | what is fitted on all 378 samples | prediction error on the 96-sample test set |
|---|---|---|
| P (published) | — | **0%** |
| A0 = A | normalisation, filter, ComBat with `~subtype` | **0.00%** (0 errors in every one of the 10 runs) |
| B | nothing; ComBat's design drops the subtype | **15.83%** (SD 2.59; 11 to 19 of 96) |
| C_normalize | filter, ComBat with `~subtype` | 0.00% |
| C_filter | normalisation, ComBat with `~subtype` | 0.00% |
| C_combat | normalisation, filter | 15.00% |
| K_normalize | normalisation only | 14.69% |
| K_filter | filter only | 15.10% |
| K_combat | ComBat with `~subtype` only | **0.00%** |
| E_combat_unsup | normalisation, filter, ComBat with `~1` | 19.48% |
| D (baseline) | nothing at all — voom log-CPM of the raw counts | **0.31%** |

**Reproduction.** A0 gives 0% against the published 0%, a difference of 0 pp, so the claim is *reproduced* by
the plan's rule.

**A versus B.** Accuracy falls by **0.158 (95% paired bootstrap 0.083 to 0.250)**, i.e. the prediction error
rises from 0% to 15.8%, a difference of **+15.8 pp [8.3, 25.0]** in the paper's own metric with the plan's sign
convention for errors. The conclusion is *Reversed*: the headline claim is that the classifier makes no errors
at all, and without the leak it makes 11 to 19 errors in every run.

**What each step contributes.** Moving the normalisation inside the fold costs nothing (C_normalize 0%) and
neither does the gene filter (C_filter 0%); leaking either one alone recovers nothing (K_normalize 14.7%,
K_filter 15.1%). Leaking ComBat alone recovers the perfect score completely (K_combat 0%). The whole effect is
ComBat, and `E_combat_unsup` localises it further: with ComBat still fitted on all 378 samples but with the
subtype dropped from its design the error is **19.5%**, *worse* than fitting ComBat inside the fold. So it is
not the all-sample fit that buys the perfect score — it is the subtype label in the design. The elastic net
also selects more genes once the leak is gone (median 73 against 46.5), the signature of a harder problem.

## The task itself is nearly trivial, which is the real context for 0%
Condition D — the elastic net on plain voom log counts per million of the raw counts, with no normalisation, no
filter and no batch correction — misclassifies **0.31%** of test samples (3 of 960 across the 10 runs). B-cell
and T-cell lineage is a textbook transcriptomic distinction, and a bare baseline already gets it right 99.7% of
the time. The honest pipeline (B) is far *worse* than that baseline because of what the batch correction does:
year of diagnosis is confounded with subtype (see Table 1 above), so removing the year effect with a design
that does not protect the subtype removes much of the subtype signal with it. The published 0% is thus best
read as the conjunction of an easy problem and a correction that was handed the answer; a correctly conducted
batch correction here is harmful, and no batch correction at all is better than either.

## Limitations
- Fidelity **F2**: the preprocessing is a Python reimplementation, validated value-by-value against the
  authors' own R functions as described above; the estimator is R's own `cv.glmnet` called per condition and
  seed, with the released settings (`family = "binomial"`, `type.measure = "class"`, `nfolds = 5`,
  `alpha = 0.5`, `s = lambda.min`).
- The paper's own test split is a random stratified quarter, so A0 and A are the same run under two names;
  the exact sample assignment of the published 10 runs is not recorded anywhere and could not be recovered.
- The 42,271 against 45,313 gene-count difference is unexplained (see above) and is a property of the input
  gene list, not of any step under test.
- The 31-gene intersected marker set was not compared against the paper's list; that claim concerns gene
  identity rather than the reported prediction error, which is what this audit measures.
- Within-lane GC normalisation is per-sample and the between-lane "upper" step enters only through a single
  global constant that voom's per-sample counts-per-million cancels, so `normalize` here is effectively the
  quantile normalisation; this is recorded so that its null contribution is not over-read.
