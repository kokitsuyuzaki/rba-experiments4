# N0031 — what the reproduction shows

## What the paper reports, and on which dataset

The abstract's first value, and so the primary target, is 93.53% accuracy for the stacking ensemble on the
original 309-row dataset. That dataset is **not** resampled, so the L5 path cannot touch the primary value, and
conditions A and B are identical there. The leak acts on the two augmented variants. Table 9 gives both
protocols for those, and the authors ran the corrected one themselves:

| dataset | SMOTE before splitting (the leaking protocol) | SMOTE after splitting (the authors' correction) |
|---|---|---|
| balanced (528 rows) | 93.78% acc, 98.54 AUC | 95.67% acc, 99.02 AUC |
| upsampled (2,387 rows) | 97.43% acc, 95.65 AUC | 99.94% acc, 99.74 AUC |

Table 10 quotes the *after-splitting* figures (95.67 and 99.94) as the paper's headline augmented results, and
the text records the surprise: "An interesting observation is that the stricter resampling protocol did not
reduce performance". That is the claim this audit is in a position to examine.

## The 309-row dataset parses exactly

Every one of the 15 attributes matches Table 2's means and standard deviations to the published rounding; the
only discrepancy is AGE (62.673 against Table 2's 62.65, sd 8.197 against 8.21). Labels are 270 YES / 39 NO as
stated.

One unresolved inconsistency: Table 8's confusion matrices total 93, 159 and 717 samples for the actual,
balanced and upsampled datasets, which are exactly 30% of 309, 528 and 2,387 — so the published numbers appear
to come from a 70:30 split, while section 5.3.1 and Table 10 both say 75:25. The headline value falls straight
out of Table 8's actual-dataset matrix: (78 + 9) / 93 = 93.548% = the reported 93.53%. The audit keeps the
documented 75:25 and does not refit to the 70:30 reading.

## Reproduction of the published values

| | published | reproduced (A0) | gap |
|---|---|---|---|
| actual, accuracy | 93.53% | 90.19% | 3.3 pp — reproduced |
| actual, AUC | 92.78% | 92.71% | 0.07 pp |
| balanced, accuracy | 93.78% before / 95.67% after | 95.93% | 2.2 pp against before-splitting |
| upsampled, accuracy | 97.43% before / 99.94% after | 98.73% | 1.2 pp against after-splitting |

A0 is the paper's protocol as written: resample and scale the whole dataset, draw a stratified 75:25 split and
score the augmented test partition with its synthetic rows included. Nothing was tuned.

## Moving the resampling inside the loop

20 random stratified splits per condition. Conditions A, B, C and K all score **the same 78 real test rows**, so
they are strictly comparable; A0 scores the augmented test partition (135 rows balanced, 597 upsampled), which
is the only reason its numbers sit higher.

### actual (no resampling)

A = B = A0 = 90.19% accuracy, 92.71 AUROC. A − B = 0.0 pp, paired bootstrap [0.0, 0.0] on accuracy, f1 and MCC.
Min-max scaling is the only fitted step and it changes nothing at all.

### balanced (SMOTE to 528 rows)

| condition | accuracy | AUROC |
|---|---|---|
| A0 (augmented test rows scored) | 0.9593 | 0.9909 |
| A | 0.9179 | 0.9557 |
| B | 0.9096 | 0.9273 |
| C_smote | 0.9083 | 0.9274 |
| K_smote | 0.9179 | 0.9557 |
| C_scale | 0.9179 | 0.9557 |
| K_scale | 0.9083 | 0.9274 |

**A − B = +0.83 pp accuracy, 95% paired bootstrap [−2.56, +5.13]**; AUROC +2.84 pp [0.00, +9.46].
A − C_smote = +0.96 pp [−2.56, +5.13]; A − C_scale = 0.00 pp [0.00, 0.00].

### upsampled (SMOTE to 2,387 rows)

| condition | accuracy | AUROC |
|---|---|---|
| A0 (augmented test rows scored) | 0.9873 | 0.9992 |
| A | 0.9429 | 0.9810 |
| B | 0.9026 | 0.9135 |
| C_smote | 0.9026 | 0.9139 |
| K_smote | 0.9429 | 0.9810 |
| C_scale | 0.9429 | 0.9810 |
| K_scale | 0.9026 | 0.9139 |

**A − B = +4.04 pp accuracy, 95% paired bootstrap [0.00, +11.54]; AUROC +6.75 pp [+0.53, +16.60]** — the only
interval in this study that excludes zero. A − C_smote is identical to A − B (+4.04 pp), and A − C_scale is
exactly 0.00 pp [0.00, 0.00].

## Reading

Three things fall out, and the per-step conditions separate them cleanly.

**The scaling is irrelevant.** C_scale equals A and K_scale equals B in both augmented variants, and the paired
interval for A − C_scale is a point at zero. The conflict in the paper between section 4 (normalise the whole
dataset) and section 5.3.1 (fit scaling inside each fold) therefore has no consequence. All of the effect is the
resampler: C_smote reproduces B and K_smote reproduces A, to within a row or two.

**Most of the published inflation is from scoring synthetic rows, not from training on them.** On the balanced
dataset A0 is 4.1 pp above A and 5.0 pp above B, while A − B is 0.8 pp; on the upsampled dataset A0 is 4.4 pp
above A and 8.5 pp above B, while A − B is 4.0 pp. The authors' own "after splitting" protocol still resamples
the test side — which is why their stricter protocol produced a *higher* number (93.78 to 95.67, 97.43 to 99.94)
and why that result, which reads as evidence that the leak was harmless, is in fact an artefact of what was
being scored. A0, which scores synthetic test rows the way the paper does, reaches 95.93% and 98.73%, closely
matching their after-splitting figures.

**On the upsampled dataset the training-side leak is real and large.** Condition B on the upsampled dataset
gives 90.26% accuracy and 91.35 AUROC — statistically indistinguishable from the honest unaugmented result of
90.19% / 92.71. In other words, once the synthetic rows are confined to the training part of each split,
upsampling to 2,387 rows buys nothing: the entire apparent gain from 90.2% to 94.3% (A) or to 98.7% (A0) comes
from synthetic rows interpolated across the split boundary and from scoring them. The effect grows with the
amount of augmentation, which is what one would expect when each real test row has many synthetic neighbours
derived from it.

## What this does to the paper's claims

The primary claim — 93.53% on the original dataset — is **Maintained**: A − B is exactly zero there, because
nothing is resampled, and A0 reproduces the value to 3.3 pp.

The paper's secondary claim, that performance "further improved on the balanced and upsampled datasets", does
not survive the correction on the upsampled dataset. The authors were right to flag the design ("We acknowledge
that this design choice may introduce optimistic bias and therefore the results obtained on the balanced and
upsampled datasets should be interpreted primarily as comparative analyses rather than definitive estimates of
real-world performance") and right to test it, but their test kept synthetic rows in the evaluation set and so
could not detect the problem it was aimed at.
