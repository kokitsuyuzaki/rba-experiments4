# Supplementary Methods

## S1. The conditions in full

Every audited paper is run under the same set of conditions, named identically across studies so that the
aggregated tables can be built without per-paper special cases.

| Condition | What it is |
|---|---|
| P | the value printed in the paper; copied, never recomputed |
| A0 | the authors' analysis reproduced as closely as their code, environment and split allow, including evaluation on synthetic samples where they did so |
| A | the authors' order of operations, on the outer folds, seeds and evaluation samples shared with B |
| B | every step that learns from data fitted inside the training part of each outer fold |
| C_\<step\> | exactly one step is **corrected**; every other leaking step is left as published ("C" for corrected) |
| K_\<step\> | exactly one step is **left leaking**; every other step is corrected ("K" for kept) |
| D | a simple baseline, added where the paper's claim rests on a comparison |

A and B are generated from one specification of the pipeline, so that they cannot drift apart: the evaluation
engine takes a list of stages and a set of stage names declared leaky, fits a leaky stage on all rows of the
fold and every other stage on the training rows alone, and is otherwise identical. The difference reported
throughout is A minus B for a metric where larger is better and B minus A for an error, so that a positive
value always means the corrected run performed worse. P minus B is never reported as the effect of the
correction, because it also contains everything that failed to reproduce.

Where the paper chooses a feature count, a rank, a model or a hyperparameter using the cross-validation it
reports, B makes that choice by an inner cross-validation inside each outer training set. Where the paper
fixed those quantities in advance, no inner loop is added: adding one would change the method, not correct it.

Resampling is handled explicitly because a synthetic row has no single provenance. In B, synthetic rows are
generated only from training rows and only training rows are evaluated; in A, synthetic rows are generated
before the split and divided among the folds like any other row, which is what the published procedure does.
Both conditions are scored on the real samples alone, so that A and B evaluate the same objects.

## S2. The automated checks

Eight properties are asserted by the test suite on every run, on small synthetic datasets where the correct
answer is known, and the per-study tests repeat the ones that can be checked on real output.

1. **Fold disjointness and completeness.** Training and evaluation indices of each fold are disjoint, and
   every sample is evaluated exactly once across the folds.
2. **No evaluation data in B's fitting.** Each stage in B is handed only training rows; the fitted state is a
   function of those rows alone.
3. **B is invariant to held-out labels.** Permuting the labels of the held-out samples leaves every fitted
   object and every prediction in B unchanged.
4. **B is invariant to held-out inputs.** Replacing the held-out inputs after fitting changes the predictions
   for those samples only, never the fitted state.
5. **The inner loop refits.** The number of fits recorded under an inner cross-validation equals folds times
   grid points plus one final fit, so a cached or skipped refit would be caught.
6. **Synthetic rows do not cross.** Every synthetic row in B descends only from training rows.
7. **A and B evaluate the same real samples.** The sample identifiers scored under the two conditions are
   identical, which is also the precondition of the paired bootstrap.
8. **Seeds reproduce.** Two runs with the same seed give identical predictions; runs with different seeds
   differ, so a silently fixed seed would be caught.

Two further checks are specific to this audit. Setting every stage leaky must reproduce preprocessing the
whole matrix once, which ties A to the naive implementation it stands for; and each decomposition's
out-of-sample extension must return the training samples' own coordinates when applied to the training rows.

## S3. The simulation

The simulation is a control on the machinery, not a source of estimates about the literature. Data are drawn
with a known amount of signal, a pipeline is run in the leaky and the corrected order, and the difference is
compared with what theory requires.

The positive control draws features and labels independently, so that no classifier can do better than chance
out of sample, and selects features by a two-sample test on all samples before the split. The corrected run
must sit at chance and the leaky run must not. The negative control is the same design with the selection
inside the fold, where both runs must sit at chance.

Around a base setting of one hundred samples, one thousand features, twenty informative features, balanced
classes, uncorrelated noise and ten features kept, each factor is varied one at a time: the number of samples,
the number of features, the strength of the signal, the class balance, the correlation between features and
the number of features kept. Ten pipelines are compared — no preprocessing, selection by a two-sample test,
selection by importance, standardisation, min-max scaling, imputation, principal components, non-negative
factorisation, synthetic over-sampling and random over-sampling. The full factorial grid is not run; the
one-at-a-time design answers the question the simulation is for, and the real reanalyses carry the argument.

Settings in which a training fold would hold fewer than five minority samples are skipped rather than forced,
and recorded as skipped, because a synthetic over-sampler has no neighbours to interpolate between there.

## S4. What is not treated as leakage

A step that uses nothing beyond the sample it transforms is not a path, however early it appears in the
Methods: scaling each sample to its own mean and variance, logarithms and other fixed functions, references
estimated outside the dataset entirely, projections used only to draw a figure, exploratory analyses whose
output does not enter the model, selection carried out inside a training set, a genuinely independent external
test set, and analyses that are explicitly transductive. The order in which the Methods section lists steps is
not by itself evidence of the order in which they ran.
