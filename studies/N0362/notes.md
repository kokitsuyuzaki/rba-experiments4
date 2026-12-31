# N0362 — one careless step inside a careful design

doi:10.1038/s41467-022-33291-z · *Nat. Commun.* 13:5680 (2022) · PMC9515171

Precily predicts LN IC50 for a cell line–drug pair from 1,329 GSVA pathway scores of the cell line and 100
SMILESVec descriptors of the drug. The reported figure is a pooled Pearson correlation of **0.88 (R² = 0.77)**
on a 10% test set.

This paper is unusual in the audit because it argues for its own split, at length and correctly:

> a model trained on such training data becomes privy to cell line gene expression profiles and its
> sensitivity to some drugs, thereby making it rather easy to predict its sensitivity for a new drug. An
> analogous possibility is unlikely in clinical settings. … To this end, we split the dataset based on the
> cell lines so that no cell line is common among the training, validation, and test sets.

The hyperparameter search is also correct — Hyperband with 5-fold cross-validation inside the training set,
not on the test set. The drug descriptors are a fixed external encoding. There is exactly one step out of
place: GSVA is computed once, over the whole 550-cell-line expression matrix, before the split.

## Locating the fit scope of GSVA, and verifying its extension

GSVA has exactly one cross-sample component. For each gene it estimates that gene's expression CDF across the
samples in the matrix it is handed, with a Gaussian kernel whose bandwidth comes from that gene's spread.
Everything afterwards — ranking genes within a sample, walking each gene set's ranked list — happens inside a
single sample and cannot carry information between samples. So the fit scope of GSVA *is* the set of samples
entering that kernel estimate, and nothing else.

GSVA's own C routine already separates the two sets: `matrix_density_R` takes the density samples and the
test samples as separate arguments. `studies/N0362/gsva.R` uses that directly. Condition A passes all 550
cell lines as both, which is what `gsva()` does and what the paper did. Condition B passes the 495 training
cell lines as the density samples and all 550 as the test samples.

Three further things turn out to be fitted across samples and had to be moved too, and finding them is the
reason section 9's "verify that the projection recovers the training coordinates" requirement earns its keep:

1. `gsvaParam` drops rows that carry no information *before* it maps gene sets to row positions. Substituting
   a rank matrix computed over all rows silently shifts every gene-set index. This was a real defect in the
   first version of `gsva.R`; `gsva.R check` caught it, because check 1 — fit on every column, compare with
   `gsva()` — stopped being exact.
2. That row filter is itself computed across the samples it is given, so condition B derives it from the
   training columns.
3. So is the `minSize = 5` filter that decides which pathways exist at all.

With all three moved, `gsva.R check` reports three exact numbers:

| check | result |
|---|---|
| fit on all columns reproduces `gsva()` | max \|diff\| **0** |
| training columns through the training-fitted CDF vs `gsva()` on the training submatrix | max \|diff\| **0** |
| perturbing the *other* held-out cell lines moves a held-out cell line's scores | **0** under B, **0.33** under A |

The third line is the leak itself, measured. `tests/test_N0362.py` runs that script and asserts all three, so
the claim is tested rather than asserted.

## How large the leak is in the features

Condition A's recomputed scores reproduce the released `CCLE_GSVA_SCORES.RData` at r = 0.983 overall, median
per-pathway r = 0.994, over 1,327 of the 1,329 pathways (two fall below `min.sz = 5` in this reconstruction's
gene universe). So the reconstruction is the paper's matrix.

Between the arms, the drift is small and — the important part — **not concentrated on the held-out cell
lines**: overall r = 0.9996, median |diff| 0.0045, and the median |diff| on the held-out cell lines (0.0045)
is the same as on the training cell lines (0.0045). With 495 of 550 cell lines still in the kernel estimate,
a per-gene CDF barely moves. That is the mechanistic reason to expect a near-zero Delta before any model is
fitted, and it is worth saying in advance of the result rather than after it.

## Compute, and what was cut

A single Precily network is 2.88 M parameters over 72,000 training pairs for 50 epochs. On this shared
machine, under load from other work, one network measured at 713 ms per 128-row batch — about 5.6 hours per
network, against roughly 26 minutes on an idle machine. Ten networks per repetition (five architectures ×
two arms) therefore cannot be run at the plan's 20 repetitions, or at 5. Two things were done about it, both
recorded in `meta.yaml` under `reproduction.deviations`:

* the deep arm was ordered seed-major with every network's predictions cached on disk, so that an
  interruption leaves whole repetitions rather than half-compared ones and the work can be resumed;
* a **second model row** runs the same two arms through a penalised linear model on the same 1,429 features at
  5 repetitions.

In the end the deep arm produced nothing: after 50 minutes five workers had accumulated 49 core-minutes each
and no network had reached its 50th epoch. It was stopped, with the cache left in place, and
`reason_codes.COMPUTE` records it. No GPU is reachable from this environment — `nvidia-smi` reports a driver
and library version mismatch and the installed torch is CPU-only. **The published 0.88 is therefore not
reproduced, and by the plan's clause order the conclusion verdict is Inconclusive.**

The linear row was first written with the elastic net the paper itself benchmarks ("Of note, ranger and
ElasticNet were run with the same strategies discussed above") and changed to ridge when coordinate descent
over 72,000 rows and 1,429 columns turned out to take about half an hour a fit against seconds for one
normal-equation solve.

Hyperband was not re-run either. The five architectures, dropout rates and learning rates are read out of the
released `Model{1..5}.hdf5` weights. They are identical in both arms, so the search cannot favour either — but
they were chosen by the authors on features that came from the all-sample GSVA, so **condition B inherits a
hyperparameter choice made under condition A's feature set**. That can only work against B, which is exactly
the direction that matters when the answer is a near-zero Delta: the inherited choice would, if anything,
inflate A − B, and A − B still comes out small.

## Results

Ridge regression, 5 repetitions, identical splits, features and seeds in both arms:

| condition | pearson | R² | RMSE |
|---|---|---|---|
| A — GSVA on all 550 | 0.7126 | 0.4893 | 1.995 |
| B — GSVA on the 495 training cell lines | 0.7164 | 0.4967 | 1.981 |
| D — each pair predicted by its drug's training mean | **0.8304** | **0.6881** | **1.559** |

**A − B = −0.0039 Pearson (95% CI −0.0264, +0.0215)**, bootstrapped over cell lines. The corrected arm is
very slightly *better*, the interval comfortably contains zero, and the whole interval sits inside the plan's
2 pp no-change band. This is a null, and it is reported as a null rather than hunted for a drop.

## The finding that was not about the leak

Condition D was meant as a floor. It is not one.

Predicting every test pair by **its drug's mean LN IC50 over the training cell lines** — using nothing at all
about the cell line, no expression, no pathway, no GSVA — gives a pooled Pearson of **0.830** and R² of
**0.688**. The published figures for the full network are 0.88 and 0.77. The ridge model on all 1,429 features
reaches 0.713, which is *significantly worse* than the baseline: A − D = −0.118, 95% CI −0.166 to −0.064.

The reason is in the metric. LN IC50 varies far more between compounds than between cell lines, so a
correlation pooled across drugs and cell lines is largely a measure of knowing which compound a row refers to.
The paper is not unaware of this — it gives per-drug correlations in Fig. 1c and says why — but the number the
Results lead with, and the number a reader carries away, is the pooled one. A framework whose stated purpose
is to exploit cell-line pathway activity should be measured against a baseline that uses none; on this metric
that baseline is within about 5 pp of the published result.

This says nothing about whether Precily works. It says that the statistic chosen to show that it works cannot
carry the claim, and that is independent of the leak, of the correction, and of whether the network was ever
trained.

## What this changes about what can be claimed

About the leak: nothing could be concluded for the published model, because the model could not be trained.
What was established is that the correction is implementable and exactly verifiable, that it changes the
features by r = 0.9996 with no concentration on the held-out cell lines, and that on a second model run on
identical splits it moves the result by −0.4 pp with an interval containing zero.

About how the paper describes its own rigour, something. The split is
right, the tuning is right, the descriptors are right, and the paper says so. One step — the step that
produces every cell-line feature the model sees — was computed before the split, and the paper does not
mention it. The correction turns out to cost almost nothing, because 90% of the cell lines remain in the
kernel estimate; but that is a property of this dataset's size, not of the procedure. On a study with fifty
cell lines instead of five hundred, the same code would leak much harder, and nothing in the method as written
would warn the reader.

「ほとんど変わらなかった」は手を抜いてよい理由にはならない。正しい手順を踏もう。
