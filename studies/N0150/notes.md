# N0150 — what the reproduction shows

## The dataset and what reproduces

The deposited file is the Kaggle "COVID-19 Symptoms and Presence" table: **5,434 rows × 21 columns**, every
cell "Yes" or "No", target `COVID-19` with **4,383 Yes and 1,051 No** — a 4.17:1 imbalance, the paper's
"4:1 class imbalance". It is the input *to* every fitted step, so nothing in this audit had to be inferred
around an already-filtered matrix.

Two checkable properties identify the file as the right one before a model is fitted:

| quantity | published | here |
|---|---|---|
| columns removed by the 80 % variance threshold | "wearing masks and sanitization from the market", 18 features left | exactly those two, 18 left |
| correlations of predictors with the target (Table 3) | 18 values | 17 reproduced to three decimals |

The one disagreement is *Visited Public Exposed Places*, 0.120 here against the paper's 0.112. And the selection
step as the paper describes it — keep the positively correlated attributes, readmit the negatively correlated
ones that the WHO lists as symptoms — returns **exactly the sixteen features the paper names** in Section 2.2.

The published performance then reproduces to the digit. Condition **A0** runs the paper's own order on its own
evaluation sets: the variance threshold, the Pearson screen and SMOTE on all 5,434 rows, the SMOTE-expanded
8,766 rows split 70:30 into **6,136 training and 2,630 testing** (a stratified split is what reproduces those
two counts exactly), GridSearchCV over the Section 2.4 random-forest grid with 10-fold cross-validation inside
the training part, then both the training and the testing figures.

| quantity | published | A0 |
|---|---|---|
| grid-search best accuracy, random forest (Table 7) | 98.75 % | 98.76 % |
| best configuration (Table 7, row 1) | gini, depth 20, leaf 5, bootstrap False | gini, depth 20, leaf 5, bootstrap False |
| training accuracy (Table 12) | 98.84 % | **98.843 %** |
| training confusion matrix (Table 14) | [[3068, 0], [71, 2997]] | **[[3068, 0], [71, 2997]]** |
| testing accuracy (Table 16) | 98.75 % | **98.745 %** |
| testing confusion matrix (Table 18) | [[1315, 0], [33, 1282]] | **[[1315, 0], [33, 1282]]** |

Verdict `reproduced` by `analysis_plan` §7, with a gap of 0.06 pp. Fidelity **F2**: original data,
re-implemented from the text, and the only setting that had to be read rather than copied — the 80 % variance
threshold as scikit-learn's `VarianceThreshold(.8*(1-.8))` — removes precisely the two columns the paper names.

Three bookkeeping points about the published figures, none of which changes the verdict:

* the abstract's **98.84 %** is the figure on the *training* dataset. The test dataset gives 98.75 %. By
  `analysis_plan` §5 the abstract's value is the primary one, so the primary published number of this paper is
  a resubstitution accuracy;
* the abstract says "98.79 % specificity" where Table 12 says 97.69 % — a transposition;
* the column the paper labels **AUC** is not a ROC area. It equals (sensitivity + specificity)/2 to the digit in
  both Table 12 (98.845) and Table 16 (98.745), i.e. balanced accuracy. The reproduced model's true ROC area on
  the paper's own test split is 0.9983. The paper's "sensitivity" is likewise the recall of the *negative*
  class, as its own confusion matrices show.

## What the leak is

Classification **L1 + L2 + L5, i.e. L7**; evidence **E1**. The order is stated twice and settled by arithmetic.
Section 2 lists the ten phases — "feature selection, data balancing, data splitting, modeling" — and Section 2.3
carries it out:

> "In preprocessing the dataset, we used data balancing ... we make use of a data balancing technique named
> 'Synthetic Minority Oversampling Technique' (SMOTE) ... to perform oversampling in the minority dataset."

> "By applying the train_test_split function, 6136 samples were included in the training dataset, and the
> remaining 2630 samples were taken to be used as the testing dataset".

6,136 + 2,630 = 8,766 = 2 × 4,383, the majority-class count, so SMOTE ran on the whole file and the split came
afterwards (**L5**). The screen that chose the features is also computed on the whole file:

> "PCC was applied to measure the correlation of the attributes to the target variable, which is the COVID-19
> attribute ... By doing this, we can have intuition on what features must be retained in training the model"

which uses every sample's label (**L1**), and the variance threshold is likewise fitted on all rows (**L2**).
What crosses from the held-out rows to the fitted steps is: their labels, through the sign of the correlation;
and their feature values, through the minority-class neighbours SMOTE interpolates between. The hyperparameter
search is *not* a leak — GridSearchCV runs inside the training part after the split — and the WHO symptom list
is a fixed external reference.

## What the correction costs

Nothing measurable. 20 repeated stratified 70:30 splits of the 5,434 real rows, the same samples, folds, seeds,
model (the published random-forest configuration) and metric in every condition, 1,631 real rows scored per
repetition:

| condition | accuracy | AUROC | balanced accuracy | features kept |
|---|---|---|---|---|
| A — the paper's order | 0.98047 | 0.99833 | 0.98790 | 16 (always) |
| B — all three steps inside the training 70 % | 0.98069 | 0.99807 | 0.98755 | 16–17 (median 17) |
| C_vthresh — only the variance threshold corrected | 0.98047 | 0.99833 | 0.98790 | 16 |
| C_select — only the Pearson screen corrected | 0.98069 | 0.99834 | 0.98803 | 16–17 |
| C_smote — only SMOTE corrected | 0.98056 | 0.99808 | 0.98747 | 16 |
| K_vthresh — only the variance threshold still outside | 0.98069 | 0.99807 | 0.98755 | 16–17 |
| K_select — only the Pearson screen still outside | 0.98056 | 0.99808 | 0.98747 | 16 |
| K_smote — only SMOTE still outside | 0.98069 | 0.99834 | 0.98803 | 16–17 |

Sample-level paired bootstrap, 1000 draws across the 20 repetitions:

| comparison | difference | 95 % interval |
|---|---|---|
| A − B, accuracy | **−0.02 pp** | −0.31 to +0.31 |
| A − B, AUROC | +0.03 pp | −0.04 to +0.10 |
| A − B, balanced accuracy | +0.03 pp | −0.19 to +0.97 |
| A − C_vthresh, accuracy | 0.00 pp | 0.00 to 0.00 |
| A − C_select, accuracy | −0.02 pp | −0.31 to +0.18 |
| A − C_smote, accuracy | −0.01 pp | −0.25 to +0.25 |

The interaction term is +0.01 pp. `C_vthresh` is identical to A to every digit, which is what it has to be: the
two columns the threshold removes are constant in the whole file and therefore constant in any subset of it, so
that stage cannot behave differently inside a fold. The selection is almost as stable: the 16 features chosen on
all 5,434 rows are reproduced at a **Jaccard of 0.968** by selections fitted inside the training 70 % (which
usually keep 17 — *Gastrointestinal*, at a correlation of −0.003, flips sign between subsets).

Because fixing the hyperparameters rather than re-searching them in every repetition is the one place this audit
economised, the comparison was repeated with the paper's full search: the 300-configuration grid of Section 2.4
with 10-fold `GridSearchCV` inside each outer training set, identical in A and B, three repetitions rather than
twenty (`analysis_plan` §6). A and B then give **identical accuracy** (0.97834 in both) and an AUROC difference
of +0.025 pp. The conclusion does not depend on the shortcut.

## Reading

The verdict is **Maintained**: A0 reproduced, and Delta is −0.02 pp in accuracy, far inside the plan's 2 pp
no-change band and inside its 1 pp sensitivity band.

The reason the three fitted steps are inert is worth stating, because it matters more to this paper than the
leak does. The 5,434 rows contain only **466 distinct records and 453 distinct predictor patterns**: with twenty
binary predictors, of which two are constant, the table can hold at most 2^18 patterns and it holds 453, so each
row appears on average about twelve times. A held-out row is therefore almost always an exact duplicate of a
training row, and a random forest that has memorised 453 patterns scores 98 % whatever one does with SMOTE or
with the correlation screen. The synthetic minority samples that cross the split carry information the model
already had.

That is a defect of the evaluation, not of the order of operations, and `analysis_plan` §13 asks for it to be
recorded separately from the preprocessing leak, which is what `meta.yaml` does. Its consequence is that the
98.84 % cannot be read as out-of-sample accuracy at all: it is a resubstitution figure on a SMOTE-expanded copy
of a table whose rows repeat, and even the 98.75 % test figure is scored on rows the model has very largely
already seen. The honest statement this audit can make is narrow and should be read as such — the published
number is exactly reproducible and is not an artefact of fitting SMOTE or the feature screen before the split —
and the authors' broader claim, that the presence of COVID-19 can be predicted from these twenty self-reported
items "without using laboratory tests", rests on a 453-pattern table rather than on 5,434 independent people.
