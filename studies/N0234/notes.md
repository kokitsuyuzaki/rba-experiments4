# N0234 — what the reproduction shows

## The dataset and what reproduces

The paper builds an eight-gene basement-membrane prognostic signature for clear-cell renal cell carcinoma from
TCGA-KIRC. The deposited input is the UCSC Xena GDC matrix, 60,660 × 610. One 01A or 01B aliquot per patient
with a positive survival time gives **529 tumours with 173 deaths** against the paper's 539, and the
solid-tissue-normal panel comes out at **exactly the paper's 72**.

The gene list had to be sourced elsewhere, and that is the study's one substantive obstacle. The paper's own
Supplementary Material S4, with 224 basement-membrane genes, is not served: the PMC record marks its
supplementary files `restricted-by pmc`, Frontiers' API returns 404 for them, EuropePMC's supplementary endpoint
returns 500, and the supplementary archive of the cited source (Jayadev et al. 2022) is likewise not served. The
bmBASE resource that the cited source built publishes **222 genes in two categories — 160 basement-membrane
components and 62 cell-surface interactors — and the paper's own description of its categories matches bmBASE's
word for word**. Those 222 are used; which two genes the paper added cannot be determined, and the gap is
recorded as `RAW_MISSING`. All 222 are present in the expression matrix, and so are all eight genes of the
published signature, so every count in the cascade is checkable. Fidelity **F3** (log2(CPM + 1) also stands in
for the paper's log2(FPKM), the TPM matrix having been refused with HTTP 429; both are per-sample transforms).

The cascade reproduces its first step closely and then drifts:

| step | published | here |
|---|---|---|
| basement-membrane genes | 224 | 222 |
| differentially expressed, \|log2FC\| > 2 and P < 0.05, tumour vs normal | 33 | **32** |
| univariate Cox, P < 0.05 | 13 | 16 |
| retained by LASSO | 13 | 10 |
| in the final multivariable model | 8 | 5 |

Five of the eight published signature genes — COL4A4, COL4A5, CSPG4, FREM1, ITGB6 — are among the 32. The other
three miss the |log2FC| > 2 cut under log2(CPM + 1): ADAMTS14 at 1.30, THBS4 at 0.53, MMP17 at 0.52. The
shortfall at the last two steps follows from the paper not naming the rule by which "multivariate Cox regression
to reduce the excessive fitting" takes 13 genes to 8; a Wald P < 0.05 filter is assumed.

Condition **A0** runs the paper's order on its own three evaluation sets — both screens on all 529 cases, then a
random 1:1 split, the LASSO penalty by 10-fold cross-validation and the multivariable Cox fit in the training
half, then the training, test and full-set time-dependent AUCs separately, over 20 repetitions:

| five-year time-dependent AUC | published | A0 |
|---|---|---|
| **full set (the abstract's 0.731)** | **0.731** | **0.682 (SD 0.021)** |
| test half | 0.700 | 0.660 (SD 0.033) |
| training half | 0.766 | 0.703 (SD 0.037) |
| full set, 1 year | 0.747 | 0.692 |
| full set, 3 years | 0.706 | 0.677 |

The abstract's 0.731 is the full-set five-year figure; the gap is **4.9 pp**, inside the plan's 5 pp threshold
but only just. This is a **borderline `reproduced`**: at the plan's stricter sensitivity threshold it would be
`partial`, and the training-half figure is 6.3 pp away. Given that three of the eight signature genes are
missing from the reconstruction, agreement to within five points on the headline number is about as close as
the published description supports.

## What the leak is

Classification **L1 + L2, i.e. L7**. The two paths differ in how firmly the text establishes them, so the
evidence level is **E2** overall:

**L2 is certain (E1).** The Results state it in one sentence:

> "By comparing the expression of 224 BMRGs from 539 tumor and 72 normal tissues in the TCGA dataset, we
> identified 33 differentially expressed BMRGs with |log2 (fold change) | > 2 and p < 0.05 (Figure 2)."

All 539 tumours, which is every patient who will later be in the test half, decide which genes are eligible. The
step reads no survival outcome, so it is the unsupervised path — and the 72 normals are not the problem: they
are not rows of the evaluated matrix, carry no outcome and are never scored, so the same normal panel can be
reused inside every fold without carrying a held-out patient's outcome. That is checked explicitly in
`tests/test_N0234.py`.

**L1 is the natural reading but not stated outright (E2).** The Methods put the split sentence first —

> "The entire TCGA dataset was randomly assigned to a test set or a training set with a ratio of 1:1 ... The
> training set was utilized to construct a basement membrane model, and the entire set and testing set were used
> to validate the model."

— and then describe the screen as

> "Based on the clinical data of KIRC cases in the TCGA, univariate Cox analysis was used to screen genes
> related to survival from BMRGs (p < 0.05)."

"KIRC cases in the TCGA" reads as all of them, and the Results report the screen's output as a property of the
whole dataset before any set is named: *"Thirty-three BMRGs were analyzed by univariate Cox regression, and we
found 13 BMRGs that were highly associated with OS."* What is unambiguously inside the training half is the
coefficient fitting. Because the design separates the two steps (C_de corrects only the screen against normals,
C_ucox only the Cox screen), the attribution below does not depend on settling the ambiguity.

One aliquot per patient is kept, so there is no group defect to disentangle from this one.

## What the correction costs

20 repeated 1:1 splits, the same patients, folds, seeds, penalty rule and metric in every condition, 265
held-out patients scored per repetition.

| condition | 5-year AUC | C-index | 1-year AUC | 3-year AUC | genes after the Cox screen (median) |
|---|---|---|---|---|---|
| A — the paper's order | **0.660** | 0.631 | 0.665 | 0.648 | 16 (always) |
| B — both screens inside the training half | **0.643** | 0.613 | 0.640 | 0.625 | 14 (6–17) |
| C_de — only the screen against normals corrected | 0.656 | 0.628 | 0.662 | 0.643 | 17 (16–18) |
| C_ucox — only the Cox screen corrected | 0.644 | 0.612 | 0.641 | 0.624 | 13 (6–15) |
| K_de — only the screen against normals still outside | 0.644 | 0.612 | 0.641 | 0.624 | 13 (6–15) |
| K_ucox — only the Cox screen still outside | 0.656 | 0.628 | 0.662 | 0.643 | 17 (16–18) |

With two fitted steps, C_de and K_ucox are the same condition and C_ucox and K_de are the same condition; both
forms are listed because the plan's table asks for both, and their agreement is a consistency check.

Patient-level paired bootstrap, 1000 draws across the 20 repetitions:

| comparison | 5-year AUC difference | 95 % interval |
|---|---|---|
| A − B | **+1.73 pp** | −4.89 to +12.11 |
| A − C_de (screen against normals corrected) | +0.43 pp | −1.84 to +5.47 |
| A − C_ucox (Cox screen corrected) | +1.58 pp | −6.64 to +12.11 |
| K_de − B | +0.15 pp | −3.27 to +4.69 |
| K_ucox − B | +1.30 pp | −5.20 to +10.99 |

and on the concordance index A − B is +1.77 pp (−2.26 to +10.10), at 1 year +2.45 pp and at 3 years +2.23 pp.

The split between the two steps follows exactly what the leak classes predict, and the stability of the two
selections explains why:

* the **differential-expression step is nearly immune**. Its per-fold gene sets overlap the all-case set at a
  **Jaccard of 0.938**, with a median of 33 genes per fold against 32 on all cases — the paper's own number, as
  it happens. It compares a mean against a fixed external panel of 72 normals, which half the tumours estimate
  almost as well as all of them. Correcting it moves A by 0.43 pp.
* the **univariate Cox screen is not**. Its per-fold sets overlap the all-case 16 at a **Jaccard of 0.655**,
  with a median of 14 genes. It reads the survival outcome, 173 deaths spread over 529 patients, and half of
  them identify a visibly different set. Correcting it moves A by 1.58 pp, which is essentially the whole
  A − B difference; the interaction term is −0.28 pp.

## Reading

Applying `analysis_plan` §9 in order: A0 reproduced, so clause 1 does not fire; the interval of Delta spans
17.0 pp, inside the plan's 20 pp, so clause 2 does not fire; no ranking or chance-level claim is at issue; Delta
is +1.73 pp, below the 5 pp threshold, and the margin over the 0.5 of no discrimination falls from 16.0 pp to
14.3 pp, which is not halved. The verdict is **Maintained** — and here, unlike in a verdict reached by
elimination, the point estimate is also inside the plan's 2 pp no-change band, so this is a genuine null.

The useful result is the decomposition rather than the total. This paper runs two screens on all its patients,
and they behave completely differently: the one that compares tumours with an external panel of normals costs
almost nothing when corrected, because it estimates a quantity half the cohort already pins down, while the one
that reads the survival outcome costs the entire measured effect and reproduces only two thirds of its own gene
set from fold to fold. A reader who wanted one rule from this study would take that one — a screen against a
fixed reference group tolerates being fitted outside the fold far better than a screen against the outcome does
— and would note that the eight-gene signature itself is the less stable object: this reconstruction recovers
five of its eight genes, and the per-fold models here carry a median of three or four genes, not eight.

What the published 0.731 does not survive is narrower scrutiny of a different kind. It is a full-set figure: the
paper reports 0.700 on its test half and leads with the number computed on all 529 patients, including the
training half the model was fitted on. The leak costs 1.7 pp; reporting the full set rather than the held-out
half costs another 3.1 pp of the same quantity in this reproduction (0.682 against 0.660). Both are corrections
in the same direction, and the second is the larger.
