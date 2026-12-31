# N0431 — an unsupervised-only leak, measured on its own

## Why this paper is worth the compute

Almost every study in this audit has several fitted steps crossing the evaluation split at once, and the
measured effect is their sum. This one has exactly two, and **neither of them looks at a label**:

> "Expression data for each set of patients under consideration were normalised in GeneSpringGX
> independently using the RMA algorithm as well as to the median expression value of each gene across all
> samples."

RMA's quantile normalisation and median-polish summarisation are fitted across every array of the analysis
set; the per-gene median centring is then taken over every sample of that set; and the leave-one-out
prediction scores those same samples. The feature space is fixed in advance by an external publication
(Jacobsen *et al.* 2005), and the shrinkage threshold is pinned at zero —

> "In order to use all the probes under consideration in this prediction method, a fixed threshold of 0 for
> the shrinkage factor was used."

— so nothing is selected, nothing is tuned, and the classifier itself is refitted honestly inside each fold.
What is left is **L2 alone, at evidence level E1**: the whole of the measured difference between A and B is
the unsupervised preprocessing, and the number this study returns is the cleanest answer the audit can give
to the question "how much is preprocessing-only leakage worth?"

## What was reconstructed and what could not be

GSE10971 holds exactly the 37 CEL files of Tone *et al.* 2008, and the GEO sample characteristics carry
tissue (FTE/HGSC), cycle stage (luteal/follicular) and BRCA status, so three of the paper's four analysis
sets rebuild exactly:

| dataset | the paper's classes | n | published (PR-A list) |
|---|---|---|---|
| A | non-malignant FTE vs HGSC | 24 + 13 | 24/24 and 12/13 → **36/37 = 0.973** |
| B | FTEn vs FTEb (BRCA status) | 12 + 12 | 6/12 and 7/12 → **13/24 = 0.542** |
| C | luteal vs follicular | 12 + 12 | 9/12 and 11/12 → **20/24 = 0.833** |
| D | FTEb(S) vs other luteal | 4 + 8 | 3/4 and 7/8 — **not reconstructed** |

Dataset D turns on the FTEb(S) subgroup, which is defined by where samples fell in the paper's own
clustering, not by anything in the deposit, so it is left out (`LABEL_MISSING`).

**The gene lists are the one real substitution.** The PR-A (94 probe sets) and PR-B (118 probe sets) lists
live in Supplementary Tables 2 and 3, and those are not served anywhere: PMC's record for this article has
no `<supplementary-material>` element at all, Europe PMC's supplementary endpoint returns 404, and both
`journals.bioscientifica.com` and `erc.bioscientifica.com` refuse every automated request with HTTP 403,
including the PDF that Unpaywall lists. The gene list of the cited source, Jacobsen *et al.* 2005, is not
retrievable either. Rather than guess at 94 probe sets, the audit applies the paper's **own** stated rule —
"use all the probes under consideration" at threshold 0 — to the whole array: all 54,675 probe sets.

This is a substitution and it is named as one. It makes the published per-class counts **not** a like-for-like
target, so the reproduction verdict below is reported against a feature set the paper did not use. What it
does **not** affect is the A − B comparison, which is the point of the study: A and B see exactly the same
54,675 columns, the same 37 samples, the same folds and the same classifier, and differ only in which rows
the normalisation was fitted on.

## The second fitted step is an identity map, and that is provable

PAM's discriminant for class *k* is Σ_j (x_j − c_kj)² / (s_j + s₀)² − 2 log π_k. Subtracting a per-gene
constant m_j from every row shifts x_j and every class centroid c_kj by the same m_j, leaves the pooled
within-class standard deviations s_j untouched, and therefore leaves every discriminant, every shrunken
centroid and every prediction exactly where it was. **Whichever rows the medians are taken over.**

So the median-centring path cannot contribute to the delta at all — not approximately, by algebra. The run
checks this empirically as well (`identical_predictions`: A vs C_centre, B vs K_centre) and
`tests/test_N0431.py::test_median_centring_cannot_move_a_pam_prediction` checks it over three different
fitting-row sets. A step that the Methods present as part of the normalisation, and that a reader would
reasonably list as a leak, is worth precisely zero here because of what it is combined with. That is worth
saying plainly: **the leak classes a paper's text supports are not the same thing as the leak paths that can
move its number**, and only the second kind shows up in a delta.

## One fidelity point and one deviation

The RMA reimplementation (quantile reference and probe affinities frozen on the fitting arrays, then applied
to the held-out one) agrees with `affy::rma()` run on all 37 arrays to a mean absolute difference of
**0.0039 log2 units** (max 0.137, Pearson 0.999997, 72 of 54,675 probe sets with any difference above 0.05).
The residual is median polish's early stop, which affy freezes per probe set at `|1 − old/new| < 0.01`; the
reimplementation copies that rule.

The deviation is the fold scheme. The paper writes:

> "Model building and prediction was done using a leave-one-out cross-validation, with the number of cross
> validation folds equal to the smallest number of samples in one of the classes under consideration."

That describes `pamr.cv`'s default — `nfold = min(table(y))`, i.e. 13 folds on dataset A and 12 on B and C —
which is *k*-fold, not leave-one-out, whatever the sentence calls it. This audit runs true leave-one-out,
the finer and deterministic reading of the same sentence, and records the discrepancy here rather than
silently picking one. It is a conservative choice: smaller held-out sets give the leaking arm less to gain.

## The result

**Every condition gives identical predictions, on all three datasets.** Not approximately: `run.py`'s
`identical_predictions` check confirms A and B emit the same label for every one of the 85 samples, and so
do A against C_centre and B against K_centre.

| dataset | published (PR-A list) | A = A0 | B | Delta A − B | verdict |
|---|---|---|---|---|---|
| **A** non-malignant FTE vs HGSC | 36/37 = 0.973 | **1.0000** | **1.0000** | **0.000 [0.000, 0.000]** | reproduced |
| C luteal vs follicular | 20/24 = 0.833 | 0.8750 | 0.8750 | 0.000 [0.000, 0.000] | reproduced |
| B FTEn vs FTEb (BRCA) | 13/24 = 0.542 | 0.2917 | 0.2917 | 0.000 [0.000, 0.000] | not_reproduced |

Two of three reproduce on a *substituted* feature set, which is more than the substitution had any right to
deliver. Dataset B does not, and the direction is the informative part: 0.2917 is **below** chance, where the
paper reports 0.5417, which is **at** chance. Both numbers say the same thing — BRCA mutation status is not
predictable from these genes — and that is the paper's own claim for dataset B. Since correcting a leak can
only lower an accuracy or leave it alone, no leak could ever have manufactured a negative result; the audit
therefore supports this particular claim more strongly than the paper's own number does. The 25 pp gap
belongs to the 54,675-probe-set substitution, whose effect is largest exactly where there is no signal to
drown it.

## A zero delta is only worth something if the arms really differed

They did. Three things establish it, and the third is the one that was missing until it was measured:

1. `tests/test_N0431.py::test_each_stage_is_fitted_on_exactly_the_rows_its_condition_allows` checks each
   fitted parameter against the same quantity recomputed over the rows the condition names, rather than
   against a perturbation — a per-gene median over 37 arrays survives one array being replaced whenever the
   replacement stays on the same side of the middle, so "the fit did not move" is no evidence that the fit
   was restricted.
2. The six conditions ran as six separate sets through the same machinery that produces non-zero deltas
   elsewhere in this audit — 25 pp in N0419, 3.4 pp in N0350.
3. **`fold_shift.json`**: refitting RMA on the 36 training arrays and carrying the held-out one in by the
   frozen-affinity extension moves that array's expression values by a mean of **0.032 log2 units** (max
   0.70), with a median of **1,757 of 54,675 probe sets moving more than 0.1 log2**, and moves the PAM
   centroids by up to **0.39**. Every number the classifier sees changes. No prediction does.

That is the whole finding, and it is a mechanism rather than a coincidence. Quantile normalisation and median
polish over 36 arrays give very nearly what they give over 37; PAM at shrinkage threshold 0 over 54,675 probe
sets decides on distances orders of magnitude larger than a third of a log2 unit; and the median centring is
an identity map by algebra. The leak is real, is correctly classified L2 at E1, and is worth nothing.

## Conclusion: Maintained

By the plan's rule applied in its order, on the primary task: A0 reproduced at 2.7 pp, the Delta interval 0 pp
wide, both arms far above the 0.6486 majority-class rate, Delta 0.0 pp. Maintained.

Here Maintained is a real result, not a shrug. This is the audit's cleanest unsupervised-only case — two
label-free preprocessing steps, a fixed external feature space, nothing selected, nothing tuned, the
classifier already honest inside the fold — and moving the normalisation into the fold changes not one
prediction out of 85.

The conclusion that should be drawn is narrow, and the narrowness is the point. A paper whose *only* leak is
an all-sample normalisation of this kind is not thereby wrong. It does not follow that the normalisation was
acceptable practice, and it does not transfer to a normalisation that uses the labels, to a screen, or to
tuning: in this same slice of four papers, N0419's all-sample J5 screen is worth 16.7 pp by itself and
N0350's selection among 196 models 3.3 pp. 「変化がなかった」は手順を省いてよい理由にはならない。ここで分かったのは、
正しい手順を踏んでも同じ答えが出たという事実だけで、踏まなくてよいということではない。
