# N0011 — what the reproduction shows

## The published numbers reproduce exactly
The authors released their code (`MLProteomicsCellCompoFeatureSelection`, `Code3_basic_ML.py`) and the input it
reads (`mmc1.xlsx`, Table S1), so condition A0 is the authors' own pipeline, on the authors' own data, with the
authors' own split and seed. It reproduces every number in Table 2 that the audit touches:

| | published | A0 |
|---|---|---|
| proteins passing the random-forest importance threshold | 1075 | 1075 |
| accuracy, entire dataset (no selection) | 0.50 | 0.50 |
| accuracy, after random-forest feature selection | 0.56 | 0.5625 |
| best hyperparameters | `n_estimators 100, max_depth None, min_samples_split 2, min_samples_leaf 1` | identical |

The 53 samples and twelve conditions also reproduce: the spreadsheet holds 7145 proteins over 56 columns, of
which three are annotation; de-duplicating on `Uniprot_ID` as the released code does leaves 7124; the condition
labels come from stripping the replicate suffix, giving twelve groups with 3 to 7 replicates each. This is an F1
reproduction.

## What the leak is, and what it is not
Two steps are fitted before `train_test_split`. `SelectFromModel(RandomForestClassifier(n_estimators=100,
random_state=42))` is fitted on all 53 samples and all 53 labels (L1), and `StandardScaler().fit_transform` is
applied to the whole matrix (L2). Only afterwards does the released code call
`train_test_split(X, y, test_size=0.3, random_state=42)`.

Triage additionally recorded an L6 path, on the reading that the reported accuracy was the best score of the
108-point grid search. The released code refutes it: `grid_search.fit(X_train, y_train)` confines the search to
the training 70 %, and the reported 0.56 is `accuracy_score(y_test, best.predict(X_test))`, not the search's
internal score, which is 0.4915. L6 is withdrawn and the withdrawal is recorded in `meta.yaml` under
`leakage.not_leakage`.

Note also that `train_test_split` without `stratify` is exactly `ShuffleSplit(1, test_size=0.3,
random_state=42)`, so condition A at seed 42 *is* the authors' split; A0 and the A repetition at that seed differ
only in that A0 fixes the seed of every estimator to 42 as the released code does.

## What the correction costs
One repetition is a 108-point grid search over about a thousand proteins in each of six conditions and takes well
over ten minutes, so the repetition count is 5 rather than 20 (`analysis_plan` section 6), and the secondary
"entire dataset" arm likewise.

| condition | accuracy | balanced accuracy | macro F1 | proteins selected |
|---|---|---|---|---|
| A0 — authors' code, split and seed | 0.5625 | 0.700 | 0.590 | 1075 |
| A — the paper's order, 5 repetitions | 0.5125 | 0.577 | 0.481 | 1056 |
| B — both steps inside the training 70 % | 0.4875 | 0.566 | 0.455 | 954 |
| C_scale — only the scaling corrected | 0.5250 | 0.595 | 0.498 | 1056 |
| C_select — only the selection corrected | 0.5000 | 0.576 | 0.463 | 954 |
| K_scale — only the scaling still outside | 0.5000 | 0.576 | 0.463 | 954 |
| K_select — only the selection still outside | 0.5250 | 0.595 | 0.498 | 1056 |

Delta (A − B) is +2.5 pp of accuracy, with a sample-level paired bootstrap 95 % interval of **−25.0 to +31.3 pp**.
The interval is 56 pp wide and contains zero, which by `analysis_plan` section 9 makes the result
**inconclusive**, and the reason is structural rather than incidental: each repetition holds out sixteen samples
drawn from twelve classes, so one sample is 6.25 pp of accuracy and the whole observed difference is 0.4 samples.
No experiment on this dataset at this split ratio can resolve a difference of the size the leak produces. The
per-step conditions point, as far as anything points here, at the selection (C_select −1.25 pp from A, K_select
+3.75 pp from B, while the two scaling conditions move in the opposite direction by the same single sample).

## The finding that does not depend on the noise
The paper's claim is that feature selection enhances accuracy by 6 pp over the entire dataset. The entire-dataset
arm gives 0.50 under A0 (published: 0.50), and 0.45 under both A and B over five repetitions, so the +6.25 pp
enhancement of A0 reproduces, holds at +6.25 pp under A and falls to +3.75 pp under B — all of it inside the same
one-sample noise.

What is unambiguous is that **the selected protein set is not reproducible at all**. Condition A refits the same
selector on the same 53 samples with the same labels, changing only the forest's random seed, and the resulting
~1056 proteins overlap the published 1075 at a Jaccard of **0.144**. Two independent random subsets of 1000 of
the 7124 proteins would overlap at a Jaccard of about 0.075, so the published list is barely more reproducible
than chance, and moving the selection inside the fold (B, Jaccard 0.123) changes almost nothing about that. The
threshold is the mean importance of a forest grown on 53 samples and 7124 features, where no protein can earn a
stable importance; the paper does not publish the list, and Table S1 carries no importance scores, so the set
cannot be compared against the original beyond what the rerun shows.

## Reading
This is a reproducible paper: the code runs, the data is there, and every number the audit can check comes out
right to the digit. The leakage is real and plainly visible in the code, and it is also the least of this
analysis's problems. Twelve classes, 53 samples and a 70:30 split give an evaluation in which a single sample is
worth 6 pp, which is the entire size of the effect the paper reports; and the feature set that effect is
attributed to changes almost completely when the forest is grown again with a different seed. Correcting the
order of operations does not repair that, and this audit should not be read as saying the corrected figure
(0.4875) is any more trustworthy than the published one.
