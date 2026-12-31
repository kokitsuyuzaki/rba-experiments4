## Figure 1

Figure 1 | The audit. (a) The two orders of operations compared for every paper. In A, each step that learns
from data is fitted once on all samples and the cross-validation is wrapped around the model alone, as the paper
describes; in B the same steps are fitted inside the training part of each outer fold and applied unchanged to
the held-out samples. Everything else is shared: the samples, the folds, the seeds, the algorithm, the
hyperparameter grid, the search budget and the metric. (b) The number of papers surviving each stage of
selection, on a logarithmic scale. (c) Leakage paths recorded in the ledger; a paper with several paths
contributes to each. (d) The research fields of the papers rebuilt so far.

---

## Figure 2

Figure 2 | What correcting the leakage does. (a) Each paper's primary comparison, with the value under the
published order of operations on the horizontal axis and the value when every fitted step is confined to the
training folds on the vertical axis; the dashed line is equality, and the colour gives the metric family. (b)
The difference A − B, separately for each metric family; the vertical tick is the median. Positive means the
corrected run performed worse. (c) The same papers as segments running from the leaky value to the corrected
value, coloured by direction. (d) The share of papers that dropped, held or improved, at the pre-specified
unchanged band of two percentage points and at the one- and five-point sensitivity analyses.

---

## Figure 3

Figure 3 | Which step the difference comes from. (a) The contribution of each leaking step on its own, taken
from the conditions that leave one step as published and correct the rest; points are coloured by metric family
and the median is taken within a family, never across families. (b) The same effects grouped by what the step
is allowed to see: the labels, or only the inputs. (c) Median contribution by step and downstream model; cells
without a paper are left blank rather than drawn as zero. (d) The number of papers behind each cell of (c).

---

## Figure 4

Figure 4 | What the size of the difference travels with. The difference A − B against (a) the number of
samples, (b) the number of features per sample, (c) the fraction of features the selection step keeps, and (d)
the number of leakage paths the paper contains. A rank correlation is shown only where at least ten papers
contribute; otherwise the panel states the count, and a panel with no paper reporting the quantity is empty.

---

## Figure 5

Figure 5 | Whether the comparisons survive. (a) The rank of each method under the published order against its
rank when corrected, for the papers that put several methods on the same data and metric; points are jittered.
(b) The margin between the best method and the runner-up before and after correction, with papers whose winner
changes drawn in red. (c) The share of method pairs whose order swaps, and the share of papers whose best
method changes. (d) The verdict on each paper's own stated conclusion, by criteria fixed before the results
were seen, over the papers whose two arms are scored on the same samples. The five categories are:
**Maintained**, the paper's stated conclusion survives the correction; **Attenuated**, it survives but the
advantage it rests on is at least halved or falls by five points or more; **Reversed**, it does not survive —
a comparator overtakes the proposed method, or the published arm was above chance and the corrected arm's
interval is not; **Inconclusive**, the comparison cannot settle it, because the reproduction of the published
analysis failed or the interval is wider than twenty points and contains zero; **Not assessable**, the paper's
claim is not a prediction measurement these conditions can score. The categories are applied in that order,
and each paper's verdict names the clause it was reached by. A verdict of Maintained is a verdict on predictive
performance, not on the paper's biological findings as a whole.

---

## Figure 6

Figure 6 | Representative papers in full. Each panel shows one paper's whole ladder of conditions for its
primary comparison: the published order, the conditions that correct exactly one step (C), the conditions
that leave exactly one step leaking (K), and the fully corrected analysis. The first panels are chosen by the kind of leaking
step and not by how far the number moved; the last two are the largest and the smallest change observed.
Papers are named by the identifier this audit assigns them; Supplementary Table S4 gives the digital object
identifier, title and journal of each.
