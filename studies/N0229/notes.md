# N0229 — one filter over all 9,075 tumours, in a pipeline that is otherwise careful

## The step, and the step the paper does not mention

The triage flagged one sentence:

> "We subset the gene expression matrix to the 8,000 most variably expressed genes by median absolute
> deviation (MAD)" (STAR METHODS > METHOD DETAILS > Training machine learning classifiers)

and the sentence that follows it two paragraphs later:

> "We then randomly held out 10% of the samples (n = 476) ... The training set consisted of the
> remaining 90% (n = 4,283), which included 3,374 Ras wild-type tumors and 909 tumors with non-silent
> somatic Ras variants."

Reading the released `scripts/pancancer_classifier.py` turns one leaking step into two:

```python
med_dev = pd.DataFrame(mad(x_df), index=x_df.columns)
mad_genes = med_dev.sort_values(by=0, ascending=False).iloc[0:num_features_kept].index.tolist()
x_df = x_df.loc[:, mad_genes]

fitted_scaler = StandardScaler().fit(x_df)
x_df_update = pd.DataFrame(fitted_scaler.transform(x_df), columns=x_df.columns)
...
x_train, x_test, y_train, y_test = train_test_split(x_df, y_df, test_size=0.1, random_state=0, ...)
```

The **standardisation** is fitted on the same full matrix, three lines before the split, and the paper
never mentions it. Evidence for the MAD filter is E1 for the step and E3 for its scope — the text says
the filter ran on the 9,075-sample freeze, the code shows it running on the 4,759 samples that survive
the disease and hypermutator filters; both are leaks relative to the split, and both are recorded. The
scaler is code-only, so **E3**. There is one more thing the code shows that the text does not: the 33
cancer-type dummies and the log10 mutation-burden column are merged in *after* the scaler, so the
covariates are never standardised. That is reproduced here rather than corrected.

Leak classes: **L2** (both paths). Evidence levels **E1/E3** and **E3**.

## The reproduction is exact up to the estimator

The three raw inputs match the authors' own `scripts/initialize/md5sums.txt` byte for byte:

| file | md5 |
|---|---|
| `pancan_normalized_rnaseq.tsv` (as `EBPlusPlusAdjustPANCAN_...geneExp.tsv`) | `02e72c33071307ff6570621480d3c90b` |
| `mc3.v0.2.8.PUBLIC.maf.gz` | `639ad8f8386e98dacc22e439188aa8fa` |
| `pancan_GISTIC_threshold.tsv` | `6d983890c5693a556621142eead3d3bb` |

and the rebuilt cohort matches the authors' own per-sample record,
`classifiers/RAS/classifier_decisions.tsv`, exactly:

* 9,074 freeze samples, of which **4,759 are included** and **377 are hypermutators** — identical sets;
* the Ras label (non-silent MC3 mutation in KRAS, HRAS or NRAS, or a GISTIC deep gain of one of them)
  agrees on **4,759 of 4,759 samples**, 1,011 positives;
* `train_test_split(test_size=0.1, random_state=0, stratify=disease+status)` on that cohort returns
  **4,283 training and 476 test samples, 909 positive and 3,374 negative in training** — the paper's
  own four numbers;
* scoring the authors' *stored* decision values on that split returns training AUROC **0.8992** and
  test AUROC **0.8385**, against the 0.8994 and 0.8412 of their summary file. The split is theirs.

What does not reproduce is the fitted model. With the same 8,034 features, the same 7 × 7 grid and the
same winner (alpha = 0.1, l1_ratio = 0.15), A0 gives

| | A0 here | `classifier_summary.txt` | paper |
|---|---|---|---|
| cross-validation AUROC | **0.8526** | 0.8433 | "above 84%" |
| testing AUROC | **0.7848** | 0.8412 | "above 84%" |
| cross-validation AUPR | 0.6455 | 0.6340 | "above 63%" |
| testing AUPR | 0.6051 | 0.7096 | "above 63%" |

The cross-validation figures reproduce to 0.9 pp and 1.2 pp; the single 476-sample holdout is 5.6 pp
low. Since the inputs, the labels and the split are demonstrably identical, the gap is the estimator:
`SGDClassifier(loss='log', max_iter=5, tol=None)` stops after five epochs, far from convergence, and
the five epochs of scikit-learn 1.9 are not the five epochs of the 2017 release the authors ran. I
take the cross-validation AUROC as the primary comparison, where the verdict is **reproduced**
(|0.8526 − 0.8433| = 0.9 pp); the holdout AUROC alone would be **partial** (5.6 pp). No attempt was
made to close that gap, and none should be: the hyperparameters are the authors'.

## What the leaks are worth

Five repetitions of 5-fold cross-validation stratified by cancer type and Ras status (reduced from 20
by plan §6: one repetition of the four condition sets is over ten minutes of a 4,759 × 20,500 matrix
on this machine). Pooled out-of-fold AUROC:

| condition | AUROC | AUPRC | accuracy |
|---|---|---|---|
| A — MAD filter and scaler on all samples | 0.8601 | 0.6695 | 0.7994 |
| B — both fitted inside the training fold | 0.8593 | 0.6659 | 0.7997 |
| C_mad — only the MAD filter corrected (= K_scale) | 0.8590 | 0.6661 | 0.7987 |
| C_scale — only the scaler corrected (= K_mad) | 0.8594 | 0.6653 | 0.7995 |
| D — 33 cancer-type dummies and mutation burden only | 0.6683 | 0.3655 | 0.6755 |

* **A − B = +0.0008 AUROC, 95% paired bootstrap [−0.0013, +0.0032]**; in AUPRC +0.0037
  [−0.0030, +0.0120]. By plan §8 (|Delta| < 2 pp, and below the 1 pp sensitivity threshold too) this
  is **no change**.
* **A − C_mad = +0.0012 [−0.0018, +0.0035]** and **A − C_scale = +0.0007 [−0.0019, +0.0039]**: each
  step on its own accounts for about a tenth of a percentage point, in the direction of the leak.
* **Interaction = (A − B) − [(A − C_mad) + (A − C_scale)] = −0.0011**, which is the same size as each
  main effect and the same size as the noise: the two steps are not additive in any measurable way,
  simply because neither does anything.

Note that the aliasing is exact here: the condition in which only the MAD filter leaks is both
`K_mad` and `C_scale`, so those two rows are one run under two names, as the plan intends.

## Why nothing moves

Two reasons, and the first is measurable. The MAD ranking is a property of the expression matrix, not
of the labels: the top 8,000 genes by MAD over all 9,074 freeze samples and over the 4,759 modelled
samples overlap with a **Jaccard index of 0.93**, and a training fold of 3,800 samples drawn from the
same cohort reproduces it almost as well. Dropping or adding a few hundred of the twenty thousand
genes at the margin changes a 0.1-regularised elastic net very little — the fitted classifier puts
nonzero weight on only 195 of them.

The second is that neither step is supervised. A per-gene MAD and a per-gene mean and standard
deviation are label-free, so the information that crosses the split is the *marginal distribution of
the features*, not anything about Ras status. That is the weakest kind of L2 leak, and on a cohort of
nearly five thousand samples the held-out tenth barely shifts those marginals.

This is the paper the audit needs as a negative control: the leak is real, named in the text, visible
in the code, and worth less than a tenth of a percentage point. By plan §9 the verdict on the claim
(AUROC above 84% in cross-validation) is **Maintained**.

## Not done, and small deviations

* The paper's hypermutator rule reads "greater than five standard deviations above the mean"; the code
  is `mut_burden['log10_mut'] < 5 * mut_burden['log10_mut'].std()`, with no mean added. The code's
  version is used, because it is the one that yields the authors' own 377 removed samples.
* `pancan_rnaseq_freeze.tsv.gz`, `pancan_mutation_freeze.tsv.gz` and the two
  `copy_number_*_status.tsv.gz` files in the repository are git-LFS pointers, not data, so
  `studies/N0229/prepare.py` rebuilds them from the raw files with the repository's own scripts as the
  specification. `data/sample_freeze.tsv` and `data/mutation_burden_freeze.tsv` are real files and are
  used directly.
* The alternative-gene evaluation (NF1, and the cell-line and TP53 analyses) is out of scope; the
  audited target is the Ras classifier of Figure 1.
* The authors' `common_samples = list(set(y_df.index) & set(rnaseq_full_df.index))` would be
  hash-order dependent, but the order is immediately overwritten by a merge against
  `mutation_burden_freeze.tsv`, which is sorted by barcode; the final row order is therefore
  deterministic and is the one used here. Worth knowing before anyone tries to reproduce that split.
