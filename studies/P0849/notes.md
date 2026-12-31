# P0849 — what the reproduction shows

## The paper's order, and why it is a leak

The framework is "SMOTE-ENN then Gradient Boosting". Its own Materials and methods section sets out the order
explicitly: "The class balancing process is applied to all five datasets ... **after preprocessing and before
model training**. The steps include: Separating features (X) and labels (y); Applying SMOTE-ENN (or SMOTE
fallback); Verifying the new class distribution; **Splitting the balanced dataset into training and testing
sets (80/20 split)**". The limitations paragraph says the same in the authors' own words: "Class balancing
using the SMOTE-ENN technique was applied to the entire dataset before the train–test split. This may have
introduced potential information leakage between the training and testing sets, as synthetic samples could
overlap across partitions." Evidence level E1 on the text alone; no code was released.

Three distinct things happen because of that order, and they matter very differently:

1. **Synthetic rows are scored.** Each synthetic minority row is an interpolation between two real records; a
   fifth of them land in the test part and are counted as test samples.
2. **ENN prunes the test part.** ENN deletes records whose neighbours disagree with them — exactly the records
   a classifier gets wrong. It is applied to the whole balanced table, so the held-out part loses its hard
   cases before anything is scored. For PIMA 578 rows survive of the 1000 the SMOTE step produced, and only
   395 of the 768 real records are among them; the test part holds 116 rows of which 79 are real records.
3. **The fitted steps see the held-out rows.** The SMOTE interpolation and, for PIMA and Diabetes 2019, the
   column means that replace the implausible zero measurements are computed over all records.

Only (3) is the quantity the plan's A-versus-B contrast measures. (1) and (2) change *what is evaluated*, and
they are measured here by the separate conditions A0 (the authors' own evaluation set) and A0_real_only (the
same fitted model, scored on just the real records of the same test part).

## Reproduction of the published numbers (condition A0)

| dataset | metric | published | A0, random_state 42 | A0, mean of 21 splits | verdict |
|---|---|---|---|---|---|
| PIMA Indians | F1 | 0.9744 | 0.9844 | 0.9591 | reproduced (1.5 pp) |
| PIMA Indians | accuracy | 0.9725 | 0.9828 | 0.9534 | reproduced (1.9 pp) |
| PIMA Indians | ROC-AUC | 0.9986 | 0.9934 | 0.9881 | reproduced (1.1 pp) |
| Diabetes 2019 | F1 | 0.9864 | 0.9579 | 0.9815 | reproduced (0.5 pp) |
| Diabetes 2019 | accuracy | 0.9881 | 0.9572 | 0.9814 | reproduced (0.7 pp) |
| Diabetes 2019 | ROC-AUC | 0.9998 | 0.9952 | 0.9975 | reproduced (0.2 pp) |
| Diabetes Prediction | F1 | 0.9902 | 0.9786 | 0.9779 | reproduced (1.2 pp) |
| Diabetes Prediction | accuracy | 0.9903 | 0.9777 | 0.9769 | reproduced (1.3 pp) |
| Diabetes Prediction | ROC-AUC | 0.9990 | 0.9981 | 0.9979 | reproduced (0.1 pp) |

(The verdict column uses the plan's rule, |published − A0| over the 21-split mean, 5 pp for "reproduced".)

The pipeline reproduces because it is short and fully described apart from the model's hyperparameters, which
the paper does not print. Three readings had to be chosen, and `results.json` lists all eight combinations of
them for each table (field `a0_sweep`): the reading used for the figures above is ENN editing both classes
(`sampling_strategy="all"`, which is imblearn's own default inside `SMOTEENN` and what the paper's text says:
"ENN ... removes samples (from both classes)") and the column mean taken over the valid values. The paper's
stated rule for SMOTE's neighbour count, `max(1, min(2, min_class_count - 1))`, gives k = 2 everywhere and is
the one used. Note, as provenance only, that the counts implied by the published PIMA row (precision 0.9661 =
57/59, recall 0.9828 = 57/58, accuracy 0.9725 = 106/109) require a balanced table of 543 rows and a test part
of 109; k = 2 gives 578 and 116 while imblearn's default k = 5 gives exactly 543 and 109. Nothing was changed
to chase that: the stated rule is kept, and the k = 5 variant sits in `a0_sweep` for the reader. The one
reading that really matters is the ENN one: all four variants with ENN editing both classes give a PIMA F1
between 0.9375 and 0.9844, and all four with imblearn's bare default (majority class only) give 0.822 to 0.868,
nowhere near the published 0.9744.

## What the correction changes

Conditions A and B evaluate the real records of the same stratified 80/20 split, same seeds and same model:
20 repetitions on PIMA and Diabetes 2019, 5 on the 100,000-row Diabetes Prediction Dataset. The A0 column is
the mean over 21 splits of the authors' own evaluation, repeated here for scale.

| dataset | metric | A0 | A | B | A − B (95% paired bootstrap) |
|---|---|---|---|---|---|
| PIMA | F1 | 0.959 | 0.692 | 0.677 | +0.015 [−0.051, +0.082] |
| PIMA | accuracy | 0.953 | 0.740 | 0.730 | +0.010 [−0.052, +0.071] |
| PIMA | ROC-AUC | 0.988 | 0.827 | 0.817 | +0.010 [−0.027, +0.056] |
| Diabetes 2019 | F1 | 0.982 | 0.839 | 0.821 | +0.018 [−0.018, +0.077] |
| Diabetes 2019 | accuracy | 0.981 | 0.898 | 0.889 | +0.009 [−0.016, +0.042] |
| Diabetes 2019 | ROC-AUC | 0.998 | 0.947 | 0.934 | +0.013 [−0.014, +0.057] |
| Diabetes Prediction | F1 | 0.978 | 0.696 | 0.711 | **−0.015 [−0.027, −0.002]** |
| Diabetes Prediction | accuracy | 0.977 | 0.938 | 0.943 | −0.005 [−0.008, −0.002] |
| Diabetes Prediction | ROC-AUC | 0.998 | 0.976 | 0.976 | +0.000 [−0.001, +0.001] |

So moving the fitted steps inside the fold costs **one to two points of F1** on the two small tables, with an
interval that contains zero, and on the large one it **gains** 1.5 points of F1 with an interval that excludes
zero: fitting SMOTE on the training part only is slightly better there, not worse. By the plan's rule
(|Delta| < 2 pp) all three are "no change" in accuracy and ROC-AUC, and F1 is borderline in both directions.
The improvement is reported here exactly as a drop would be: on a table of 100,000 rows the training part is
large enough that nothing is lost by refitting the resampler inside it, while the leaky arm has to discard the
synthetic rows that fall in the test part and so trains on slightly fewer of them.

The per-step conditions place that small amount almost entirely on the resampling step.
(The Diabetes Prediction Dataset has no missing entry, so it has only one fitted step and therefore only A
and B.) On Diabetes 2019, where only one column (BMI) is imputed, C_balance equals B to four decimals
(0.821) and C_impute equals A (0.839): refitting the single column mean inside the fold changes literally
nothing, and the whole gap is SMOTE. On PIMA, where five columns are imputed, C_balance is 0.676 and C_impute
0.683 against A at 0.692 and B at 0.677, so the resampling carries most of it and the column means a little.
C_balance equals K_impute and C_impute equals K_balance by construction (there are exactly two steps), and the
recorded numbers confirm it, so there is no interaction to report.

**The honest headline is not A − B.** It is A0 − A: in F1, 0.959 → 0.692 on PIMA, 0.982 → 0.839 on
Diabetes 2019 and 0.978 → 0.696 on the Diabetes Prediction Dataset — about 27, 14 and 28 points. Splitting
that further, A0_real_only — the same model, the same test part, but only the real records scored — gives
0.921, 0.960 and 0.831, so roughly 4 points of PIMA's inflation come from scoring synthetic rows and the
remaining ~23 from ENN having removed the hard real records from the test part before it was scored, while on
the Diabetes Prediction Dataset the synthetic rows account for about 15 points and the pruning for 13. On that
table ENN deletes 9,459 of the 100,000 real records, and the test part it produces holds 34,466 rows of which
only 18,096 are real.

The paper's headline figures therefore are not estimates of performance on new patients: they are estimates of
performance on a pre-cleaned, partly synthetic population. The same gradient boosting model, honestly
evaluated on the real PIMA records, reaches an F1 of about 0.68 and a ROC-AUC of about 0.82 — which is in the
range the paper itself reports for its *unbalanced* baselines (Table 15, Gradient Boosting on PIMA before
balancing: F1 0.6667, ROC-AUC 0.8000).

## Claims

The paper's claim is a performance level ("mean F1=0.9860 ... positioning this framework as a clinically
deployable solution"), together with a ranking claim that SMOTE-ENN beats SMOTE alone, ENN alone and no
balancing (Tables 23, 24). Under the plan's section 9 the verdict on the performance-level claim is
**Attenuated** at best when the evaluation set is corrected (A0 → A is far beyond the 5 pp threshold) and
**Maintained** for the fit-scope contrast alone (A − B under 2 pp). The ablation claim was not re-run: its
four configurations were all evaluated on their own balanced tables, so the comparison in Table 23 is between
four differently pre-cleaned test sets and is not a comparison of predictive performance at all.

## What could not be done

- The two merged tables, RMD and CMD, are 2 of the paper's 5 datasets and are not reconstructed
  (`METHOD_UNDERSPECIFIED`): the merge is described as both horizontal and vertical, the stated feature counts
  after encoding (24 and 9) cannot be derived from three tables that share only four columns, and the
  configuration of the KNN-then-Iterative imputation is not given. The three source tables, the ones with a
  public accession, are all audited.
- The Diabetes Prediction Dataset is run with 5 repetitions instead of 20 (`COMPUTE`, 100,000 rows).
- The 5-fold cross-validation of Table 22 is a second evaluation of the same balanced tables; it was not
  reproduced separately, because it shares the leak of the 80/20 split exactly and adds no new information
  about the order of operations.
- The model's hyperparameters are not reported anywhere, so scikit-learn defaults are used (fidelity F3).
- The paper's data availability points at Kaggle, which needs an account. Each table was taken instead from a
  public mirror and checked against the record counts, class counts and column names of its Table 2; PIMA was
  additionally cross-checked between two independent mirrors, which are bit-identical. One row of
  Diabetes 2019 is unaccounted for: 952 rows minus the one with an unusable target leaves 951, while the paper
  reports 950 (266 positive, 684 negative) and we see 266 positive, 685 negative.
