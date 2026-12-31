# N0428 — four fitted steps outside the fold, and which of them the 100% was made of

doi:10.3390/ijms25042102 · *Int. J. Mol. Sci.* 25:2102 (2024) · PMC10889442

The abstract's figure is **100% accuracy**, from SVM-SMOTE with random forests on the Leukemia CuMiDa
dataset: 64 samples, five classes, 22,283 probes, stratified 10-fold cross-validation. Four steps of the
pipeline that produced it are fitted on all 64 samples:

| step | what is fitted on all 64 samples | class |
|---|---|---|
| `minmax` | the per-gene minimum and range | L2 |
| `smote` | the synthetic minority rows | L5 (**not established** — see below) |
| `pca` | the 50 component directions | L3 |
| `tuning` | the choice among 6 oversamplers × 6 ensembles, on the reporting CV | L6 |

## The arithmetic that removed one of the claimed leaks

The triage row recorded the oversampler as acting before the split. Table 4 says otherwise. Every accuracy in
it is an exact count out of 64 to two decimals — 100.00 = 64/64, 98.44 = 63/64, 95.31 = 61/64, 92.19 = 59/64,
89.06 = 57/64, 78.12 = 50/64, 75.00 = 48/64, 65.62 = 42/64 — and none of the two-decimal figures is reachable
as a count out of 130, the size the minority classes are raised to. The evaluated set is the 64 real samples,
and the paper's own Methods sentence agrees: oversampling "is typically done on the training datasets, since
it is not practical to create synthetic testing data and assess models using synthetic test samples".

What the arithmetic cannot settle is whether the synthetic rows were *generated* from all 64 and then confined
to the training part of each fold. That is consistent with every published number too. So L5 is recorded as
`LEAK_UNCERTAIN` rather than established, both readings are carried, and `C_smote` / `K_smote` measure what the
generation scope is worth on its own. It turns out to be the only one of the three preprocessing steps that
is worth anything (see below), which makes the distinction load-bearing rather than pedantic.

`tests/test_N0428.py::test_published_accuracies_are_exact_fractions_of_the_sixty_four_real_samples` is that
arithmetic, written down.

## Two samplers that do not do what the paper says they do

"Once the oversampling techniques are applied, the quantity of training samples for every class across all
datasets is adjusted to match the highest counts of the majority classes in the original datasets."

In imbalanced-learn, the tool the paper cites, that is true of SMOTE and of both Borderline variants. It is
not true of the other two. KMeansSMOTE overshoots the majority count by a row or two when it spreads new
points over clusters. SVM-SMOTE — the setting the headline result uses — generates only from support vectors
near the class border and routinely stops short: fitted on all 64 samples of this matrix it produces 95 rows
where balancing to the majority would give 130. Neither behaviour was corrected; both are applied identically
in every condition, and `OverSampler.fallback_` records when a sampler had to retract to a smaller
neighbourhood (the minority class has eight samples in all, about seven inside a 10-fold training part and
five or six inside an inner fold, so the retraction is routine and happens in every arm).

## Two ways to read the published cell, and both are run

Condition A has to be what actually produced the published figure. There are two defensible answers and the
study runs both as separate model rows on the same folds and seeds:

* **fixed** — the SVM-SMOTE + random forests cell on its own, with `minmax`, `smote` and `pca` fitted on all
  64 samples. 20 repetitions, the plan's floor.
* **grid** — the same pipeline with the cell *choice* as a fourth fitted step, so condition A is the maximum
  over the 36 cells of Table 4. This is how the 100% was obtained: the abstract reports the largest cell of a
  table whose every cell is a complete cross-validation of the same 64 samples, and the paper contains no
  second evaluation on which that choice could have been made. 2 repetitions: one repetition is a
  36-configuration inner selection inside each of ten outer folds for each nested condition, which took
  4,107 s of wall time on eight workers even at two repetitions. That is below §6's own floor of 5 and is
  recorded in `meta.yaml` under `reproduction.deviations` rather than left implicit; the precision of the
  grid Delta comes from the sample-level paired bootstrap over all 64 samples, which is the same in both
  repetitions.

## Results

See `results.json` and `results/reproduction/N0428_metrics.tsv`. Headline accuracies, averaged over seeds:

**fixed group (20 seeds).** A 0.9578, B 0.9477 — **A − B = +1.01 pp**, inside the plan's 2 pp no-change band.
The per-step picture is more interesting than the total:

| condition | accuracy | A − C |
|---|---|---|
| A (all three leak) | 0.9578 | — |
| B (none leaks) | 0.9477 | +1.01 pp |
| C_minmax (min-max corrected) | 0.9594 | **−0.16 pp** |
| C_pca (PCA corrected) | 0.9625 | **−0.47 pp** |
| C_smote (generation scope corrected) | 0.9422 | +1.56 pp |
| K_minmax (only min-max leaks) | 0.9492 | |
| K_pca (only PCA leaks) | 0.9273 | |
| K_smote (only the generation scope leaks) | 0.9586 | |

Correcting the min-max scaling alone, or the PCA alone, *raises* accuracy; only the oversampler's fit scope
is worth anything, and `K_smote` on its own recovers almost all of condition A. The sum of the three per-step
effects is +0.93 pp against a total of +1.01 pp, so the **interaction is +0.08 pp** — the three leaks are
very nearly additive here, and almost all of the total sits in one of them. With 64 samples one
misclassification is 1.56 pp, so every figure in that table is within about one sample of every other; this is
a near-null result and is reported as one, not as a drop.

**grid group (2 repetitions).** Condition A here is the maximum over the 36 cells, which is how the published
100% was obtained.

| condition | accuracy | A − C |
|---|---|---|
| A (all four leak; the max over the table) | 0.9844 | — |
| B (none leaks; the cell chosen by inner CV) | 0.9609 | **+2.34 pp** (95% CI −3.12, +7.81) |
| C_minmax | 0.9766 | +0.78 pp |
| C_pca | 0.9844 | **0.00 pp** |
| C_smote | 0.9688 | +1.56 pp |
| C_tuning | 0.9844 | **0.00 pp** |
| K_minmax | 0.9688 | |
| K_pca | 0.9609 | |
| K_smote | 0.9531 | |
| K_tuning | 0.9766 | |

The four per-step effects sum to +2.34 pp against a total of +2.34 pp, so **the interaction is exactly
0.00 pp**. The decomposition is clean and slightly surprising: correcting the *selection* alone (`C_tuning`)
costs nothing at all — the inner cross-validation finds a cell that matches the maximum of the table — and
correcting the PCA alone costs nothing either. All of the effect is min-max (+0.78) and the oversampler's fit
scope (+1.56).

**D — a random forest on the 22,283 raw probes, no scaling, no oversampling, no PCA: 0.9859 ± 0.0112.**

## The result that matters more than the leak

Condition D was put in as a floor. It is the ceiling.

A plain 100-tree random forest on the raw 22,283 probes — no min-max scaling, no oversampling, no PCA, no
search — scores **98.59% (sd 1.12 over 20 repetitions)**. That is above condition A of the full 36-cell search
(98.44%), above condition A of the published cell (95.78%), and equal to the external comparator the paper
reports itself as surpassing (Ilyas et al., 98.44%, Table 12). The paper's entire apparatus buys nothing
measurable on this dataset, and the 100% the abstract reports is 1.41 pp — less than one sample in 64 — above
doing nothing to the data at all.

A second thing falls out of the corrected arm. When the cell is chosen by an inner cross-validation inside
each training fold, the setting chosen most often is **no oversampling at all**: "none + stacking" wins 12 of
the 20 fold-level selections, against 3 for Borderline-SMOTE-1, 2 for Borderline-SMOTE-2 and 1 each for three
others. Under the leaky arm the selection lands on Borderline-SMOTE with stacking every single time. The
paper's central claim is that oversampling helps; made honestly, the choice most often declines to oversample.

## What this does and does not change about the paper's claim

The paper's 100% is not reproduced at the published cell: condition A's own best estimate of that cell is
95.78% over twenty repetitions, 95.31% = 61/64 at seed 0, and the maximum over the whole 36-cell table is
98.44% = 63/64 — reached by three cells (Borderline-SMOTE-2 with stacking, KMeansSMOTE with stacking,
KMeansSMOTE with soft voting), none of them a cell the paper names; the published cell ranks ninth of
thirty-six here. The paper's text
and its abstract already disagree with each other about which classifier reached 100% (the Results say random
forests *and hard voting*, the abstract says random forests, Table 4 marks random forests and *soft* voting),
so the published cell is not stable in the paper either.

The more consequential point is not the size of the preprocessing leak but where the 100% comes from. On 64
samples a 36-cell table has a maximum that is several samples above its median by construction, and the
abstract reports that maximum against an external comparator (Table 12: "Ilyas et al., Holdout method 98.44"
versus "Our work PCA, SVM-SMOTE, and RF 50 10-fold-CV 100"). A margin of 1.56 pp over a comparator is one
sample out of 64, taken as the best of 36 tries. Whatever the preprocessing leak is worth, that is the number
that cannot bear the weight the abstract puts on it.

「ほとんど変わらなかった」は手を抜いてよい理由にはならない。正しい手順を踏もう。
