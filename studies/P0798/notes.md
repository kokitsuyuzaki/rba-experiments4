# P0798 — what the reproduction shows

PARP1pred (doi:10.17179/excli2022-5602) builds random-forest classifiers of PARP-1 inhibition on 2,018
compounds curated from ChEMBL 29 and reports, for the combination it recommends — the PubChem fingerprint,
random forest, random over-sampling — Matthews correlation coefficients of 1 on the training set, **0.96 in
cross-validation** and 0.74 on the external set.

## What is fitted on all samples
Two steps run before any split, and the released notebook
(`2022-01-26-PARP1-TL-Deposit on Gitub.ipynb`, code cell 112, function `model_building`) shows both in six
consecutive lines:

```python
X2 = remove_low_variance(X, threshold=0.01)                       # all 2018 compounds
X_train, X_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)
ros = RandomOverSampler(sampling_strategy="not majority")
X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)     # duplicates the 242 inactive compounds
X_train = X_train_ros ; y_train = y_train_ros
cv = cross_validate(model_cv, X_train, y_train, cv=5, scoring=cv_scoring)
```

The variance filter sees every compound, internal and external (**L2**); the paper says so itself —
*"Prior to data splitting, we reduced the dimensionality of the data by selecting the fingerprint that
rendered SD < 0.1"*. And the five cross-validation folds are cut out of the **already duplicated** training
matrix (**L5**), so a validation compound's own copies sit in the training part of the same fold, and the
duplicated rows are themselves scored. The Methods section states the order plainly: *"The internal dataset
was further divided into balanced and imbalanced datasets and used as the training dataset, which was
subjected to five-fold cross-validation."* Evidence level **E1**: text and code agree.

The choice of PubChem × random forest × over-sampling out of 12 × 12 × 3 combinations was made by reading
heat maps of `MCC_cv` **and** `MCC_test` (**L6**), which is recorded but not separately corrected here.

## Reproduction of the published numbers
Recomputing the released pipeline verbatim on the deposited post-filter matrix (condition **A0**; the released
`RandomOverSampler` has no seed, so it is repeated with `random_state` 0–9):

| | published | A0 (mean of 10) | A0 range |
|---|---|---|---|
| features after the variance filter | 409 | **409** | — |
| MCC, training set | 0.999271 | **0.999271** | exact |
| MCC, 5-fold cross-validation | 0.963413 | **0.96487** | 0.96222 – 0.96716 |
| MCC, external 404 compounds | 0.744226 | 0.77585 | 0.74423 – 0.79449 |

The cross-validation value differs from the published one by 0.0015, so the primary target is **reproduced**
(fidelity **F1**: the authors' own feature matrix, their own 80/20 split — `prepare_check.json` confirms the
deposited `X_train`, `X_test` and `y_train` are reproduced cell for cell — and their own model settings). The
published external MCC is exactly the minimum of the ten over-sampler seeds.

Two things in the text do not match the deposited code and are recorded rather than reconciled: the Methods
section credits the Kennard-Stone algorithm for the 80/20 split and reports 1380/234 internal and 340/64
external compounds, whereas the code calls `train_test_split(random_state=42)` and gives 1372/242 and 348/56 —
and those are the numbers the deposited files and the deposited MCC values correspond to. The Data-filtering
paragraph also says *"variables with SD values of less than 0.1 were selected for further analysis"*, the
opposite of what the surrounding sentences and the code do.

## Moving the fitted steps inside the loop
Conditions A, B and the per-step C/K runs score the same 1,614 real internal compounds with the same
`StratifiedKFold(5, shuffle=True)` folds over 20 seeds, the same `RandomForestClassifier(random_state=42)`
and no hyperparameter search — only the fit scope of the two steps changes. Pooled out-of-fold MCC:

| condition | MCC | accuracy | sensitivity | specificity | AUROC |
|---|---|---|---|---|---|
| A  — both steps on all samples | **0.8957** | 0.9700 | 0.9658 | 0.9940 | 0.9967 |
| C_var — variance filter in-fold | 0.8942 | 0.9695 | 0.9652 | 0.9942 | 0.9965 |
| C_over — over-sampler in-fold | 0.7089 | 0.9295 | 0.9712 | 0.6930 | 0.9370 |
| B  — both steps in-fold | **0.7060** | 0.9289 | 0.9712 | 0.6888 | 0.9362 |

**A − B = 0.190 MCC, 95% paired bootstrap interval [0.141, 0.243]** (sample-level, 1,000 resamples, averaged
over the 20 seeds). Accuracy falls by 4.1 pp [2.9, 5.5] and AUROC by 6.0 pp [4.2, 8.1].

The whole of it is the over-sampling. Correcting only that step lands on B (C_over − B = +0.003 MCC,
[−0.025, +0.036]), while correcting only the variance filter leaves A untouched (C_var − B = +0.188,
[0.141, 0.242]). The interaction term (A−B) − Σ(A−C_i) is 0.001. The variance filter is a near-no-op
because it is unsupervised and the fingerprint columns' marginal frequencies hardly move with the rows: it
keeps 402 of the 409 bits in every fold when fitted on all samples and 387–405 (median 400) when fitted
inside the fold.

Where the leak acts is visible in one column of the table: specificity, the ability to recognise an inactive
compound, drops from 0.994 to 0.689. There are only 242 inactive compounds in the internal set against 1,372
active ones; duplicating them 5.7-fold before the split means a forest can recognise a held-out inactive
compound because it has memorised a copy of it. With the duplication done inside the fold the same model gets
roughly three in ten inactive compounds wrong.

It is worth noting what B is close to: 0.706 against the authors' own external-set MCC of 0.744. The honest
cross-validation estimate is about what their held-out 404 compounds already showed, and the gap the paper
reports between cross-validation (0.96) and external test (0.74) — which it attributes to chemical space —
is almost entirely the leak.

## Sensitivity run on the recomputed fingerprints
The matrix that goes *into* the variance filter is not deposited (only its output is), so the C/K conditions
for that step on the primary matrix can drop a globally-surviving bit inside a fold but cannot recover a bit
that fails globally and would pass in a fold. Recomputing the 881-bit PaDEL PubChem fingerprint from the
deposited SMILES covers the whole step, and gives the same answer: A = 0.9012, B = 0.7274,
**A − B = 0.174 [0.124, 0.230]**, with C_over − B = +0.001 and C_var − B = +0.173. About 3.4 bits per fold
are the ones only this run can see, against 4.6 that the primary run already handles.

That recomputation is reported as a sensitivity run and not as the reproduction, because it does not
reproduce the deposited fingerprint values: PaDEL-Descriptor as shipped in padelpy 0.1.17 under OpenJDK 25,
with `-removesalt -standardizenitro` and with and without `-detectaromaticity` and `-standardizetautomers`,
agrees with the deposited matrix on only 77.7% of cells (392 versus 409 bits above the variance threshold).
The disagreement starts at `PubchemFP0`, the "at least four hydrogens" bit, which the deposited matrix clears
for 176 compounds whose SMILES plainly contain more than four hydrogens. Whatever its cause — the authors ran
an older PaDEL under an older Java — it is a difference in the fingerprints, not in the leakage, and both
matrices lead to the same conclusion.

## Verdict
A0 reproduces the published cross-validation MCC to 0.0015, and A − B = 0.19 MCC exceeds the 0.05 threshold
of the analysis plan, so the conclusion is **Attenuated**. The abstract's claim — *"PubChem with an
over-sampling approach yielded the best performance, with a Matthews correlation coefficient > 0.7"* —
survives, but only just: with the over-sampling done inside the folds the cross-validated MCC is 0.706 on the
authors' own features and 0.727 on the recomputed ones, not the 0.96 the Results section reports. Nothing
here bears on the paper's feature-importance analysis, which reads a model fitted on the whole internal set
and is unaffected by how the folds were cut.

## Files
- data: `/data/rba4/raw/P0798/` (GitHub zips, `downloads.tsv`), `/data/rba4/processed/P0798/`
- released code: `/data/rba4/src/P0798/`
- metrics: `results/reproduction/P0798_metrics.tsv`; predictions:
  `results/predictions/P0798.tsv.gz` (deposited features) and `results/predictions/P0798_recomputed.tsv.gz`
- `studies/P0798/results.json` (all conditions, intervals, feature counts), `prepare_check.json` (data checks)
