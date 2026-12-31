# P1365 — what the reproduction shows

PKSmart (doi:10.1186/s13321-025-01066-5) predicts five human intravenous PK parameters from Morgan
fingerprints, Mordred descriptors and nine *predicted* animal PK values, and reports for the volume of
distribution at steady state a median R² of 0.53 over a 5-times-repeated nested fivefold cross-validation.
That is the number audited here (analysis_plan.md section 5: the first task with a value in the abstract).

## What is fitted on all samples
Three steps, two of them unsupervised preprocessing and one a representation learned from a second dataset.

**The standardisation (L2).** Cell 22 of
`03_Predict_human_data_with_artificial_animal_data_mfp_mrd.ipynb` scales every row of the endpoint's dataset
and then splits it:

```python
scaler = StandardScaler() ; X = scaler.fit_transform(X)
for i in range(42, 47):
    outercv = KFold(n_splits=5, random_state=i, shuffle=True)
```

The paper says the same thing in as many words: *"All features were standardized by removing the mean and
scaling to unit variance before splitting the data."*

**The feature selection (L2).** Cell 11 of `01_Predict_human_data_Morgan_Mordred.ipynb` runs the variance
threshold and the pairwise-correlation pruning once, on all 1,283 human compounds, and writes the surviving
504 column names to `features_mfp_mordred_columns_human.txt`, which every later notebook reads.

**The animal features (L3).** `predict_animal` (cell 12) loads nine Random Forests, each fitted on all 371
animal compounds, and applies them to all 1,283 human compounds; the median imputer it uses is also fitted on
all 1,283 rows at once. Three hundred of the 1,283 human compounds are themselves in the 371-compound animal
training set, so for those compounds the "predicted" animal PK is close to a measurement they carry: fitting
the released models back onto their own training compounds gives R² = 0.91 for rat VDss, 0.87 rat CL,
**1.00 rat fu**, 0.87 dog VDss and 0.93 monkey VDss (`prepare_check.json`). The paper itself notes that
measured monkey VDss explains R² = 0.74 of human VDss on those compounds, so nearly a quarter of the dataset
carries an almost-measured version of its own strongest predictor.

**The final hyperparameters (L6).** The released model's settings are those of whichever of the 25 outer test
folds had the lowest GMFE.

Evidence level **E1**: each of the first three is stated in the paper and visible in the released notebooks.

## Reproduction of the published numbers
Condition **A0** keeps the authors' own released column list and their released animal predictions, scales on
all rows, and runs their own nested scheme (outer `KFold(5, shuffle=True, random_state=i)`, inner
`KFold(4, …)`, their 108-configuration `RandomForestRegressor` grid). Median over the test folds, against
Table 2:

| | published | A0 |
|---|---|---|
| median R² | 0.53 | **0.5317** |
| median RMSE | 0.43 | 0.4399 |
| median GMFE | 2.13 | **2.1322** |
| median % within 2-fold | 58 | 57.6 |

All four land on the published values, so the target is **reproduced**. Fidelity is **F2**, not F1: the
feature matrix is recomputed here (Mordred 2.1.0 via mordredcommunity, 2048-bit Morgan radius 2 via RDKit)
rather than taken from the authors' pickles, and the selection is a reimplementation of their pandas code —
it agrees with their released list on 502 of 504 names (Jaccard 0.965), the differences being interchangeable
ring-count descriptors. The nine animal columns in A0 are the authors' own released predictions.

Three of the paper's five repeats were run (15 of its 25 test folds). One condition at one repeat is 2,165
Random Forest fits of the 108-configuration grid; the five conditions together cost 8.3 CPU-hours as
measured, and five repeats would not fit the runtime budget. This is a recorded deviation from
analysis_plan.md section 6.

## Moving the fitted steps inside the loop
A, B and the per-step conditions use identical outer folds, seeds, grid and model; only the fit scope changes.
With exactly two leaking stages, C_select is the same set as K_scale and C_scale the same as K_select, so the
K conditions are not run separately.

| condition | selection | scaling | pooled OOF R² | median fold R² | RMSE |
|---|---|---|---|---|---|
| A0 | authors' list | all rows | 0.5288 | 0.5317 | 0.4392 |
| A  | all rows | all rows | 0.5298 | 0.5213 | 0.4388 |
| C_select | in-fold | all rows | 0.5299 | 0.5315 | 0.4387 |
| C_scale | all rows | in-fold | 0.5311 | 0.5279 | 0.4382 |
| B  | in-fold | in-fold | 0.5289 | 0.5284 | 0.4392 |
| B_noanimal | in-fold | in-fold | 0.5163 | 0.5240 | 0.4450 |

(B_noanimal is the same leak-free pipeline with the nine animal columns removed; it belongs to the next
section, not to this comparison.)

**A − B = +0.0009 R², 95% paired bootstrap interval [−0.0087, +0.0101]** (sample-level, 1,000 resamples,
averaged over the three repeats). In RMSE the advantage is +0.0004 [−0.0041, +0.0047] and in Pearson r
+0.0008 [−0.0065, +0.0081]. Every per-step condition is the same: C_select − B = +0.0009 [−0.0062, +0.0068],
C_scale − B = +0.0021 [−0.0052, +0.0097], A0 − B = −0.0001 [−0.0100, +0.0082].

So on the primary metric **|Delta| = 0.0009, far below the 0.02 "no change" threshold and below the 0.01
sensitivity threshold too**: the standardisation and the unsupervised selection, although both genuinely
fitted on every compound including the held-out ones, are worth nothing here. The reason is visible in the
intermediate numbers. A `StandardScaler` on 1,249 rows barely moves when 250 of them are removed, and Random
Forests are invariant to monotone per-feature rescaling anyway, so the scaling step cannot change a forest's
predictions except through the correlation pruning that precedes it. The selection is unsupervised and
stable: fitted on all rows it keeps 513 columns in every fold (350 Mordred, 154 Morgan, 9 animal, which
happens to equal the authors' 504 + 9); fitted inside the fold it keeps 506 to 521 (median 514). A handful of
descriptors near the variance or correlation boundary move in and out, and the forest does not notice.

The hyperparameters chosen are also insensitive: in every condition the inner search goes to the deep,
unbootstrapped corner of the grid (`max_depth=15`, `bootstrap=False`, `max_features='sqrt'` in all 15 folds of
every condition), varying only in `n_estimators` and `min_samples_split`.

## The third path, which the conditions above do not correct
The animal features are a different matter, and the audit can bound them but not correct them. Refitting the
nine animal Random Forests, with their own grids, inside each of the 15 human folds is out of the runtime
budget, so condition B keeps the authors' released animal predictions exactly as condition A does. Two
observations bracket what that leaves out.

First, splitting condition B's own out-of-fold predictions by whether the compound is one of the 299 that the
animal models were trained on: **R² = 0.6119 on those 299 against 0.5050 on the other 950** (RMSE 0.381
against 0.456). Those compounds are predicted distinctly better than the rest of the dataset.

Second, dropping the nine animal columns altogether (condition **B_noanimal**, the same leak-free pipeline on
Mordred and Morgan alone, same folds, seeds and grid) separates the two explanations, because being
well-studied compounds survives the removal and carrying your own animal measurement does not:

| pooled out-of-fold R² | the 299 in the animal training set | the other 950 |
|---|---|---|
| B — with the nine animal columns | 0.6119 | 0.5050 |
| B_noanimal — without them | 0.5647 | 0.5021 |
| what the animal columns add | **+0.0472** | **+0.0029** |

The nine columns are worth sixteen times more on the compounds the animal models were trained on than on the
rest of the dataset. Over the whole 1,249 they are worth B − B_noanimal = **+0.0126 R², [+0.0031, +0.0218]**
(paired bootstrap), and 24% of the data times the +0.047 they gain accounts for almost all of it. Part of the
residual +0.0029 on the other 950 is what an honest animal model would deliver; the rest of the +0.0126 is a
compound being told its own measurement by way of a model that memorised it.

Two caveats keep this a bracket rather than a correction. The 299 are better predicted anyway — 0.565 against
0.502 without any animal feature at all — because they are the well-characterised drugs; the figures above
measure the *gain*, which is the part that can be attributed to the columns. And B_noanimal is not the
comparison the paper makes: the paper contrasts all three feature blocks against Morgan fingerprints alone,
whereas B_noanimal keeps Mordred and Morgan, so it isolates the animal columns rather than reproducing
Table 2's feature-block comparison.

## Verdict
A0 reproduces the published median R² of 0.53 to within 0.002, and the leakage the paper's own text
advertises — standardisation before splitting, plus the one-off unsupervised feature selection — changes the
result by 0.0009 R² with an interval that spans zero. On the primary metric the conclusion is therefore
**Maintained**: these two paths are real leakage, correctly classified, and empirically inert in this dataset.
That is a useful negative: it says that in a 1,249-sample tabular regression with a tree ensemble, L2 leakage
through centring, scaling and unsupervised filtering is not what inflates performance.

The paper's distinctive claim — that adding predicted animal PK is what lifts the human models — rests on the
third path, which is classified L3 here and bracketed rather than corrected, for the compute reason recorded
in `meta.yaml`. The bracket is informative on its own: the nine animal columns earn +0.047 R² on the 299
compounds the animal models were trained on and +0.003 on the other 950, so what the feature block mostly
does, on this dataset, is hand a quarter of the compounds their own measurement back. A reader should treat
the claim as **Inconclusive** until the animal models are refitted per fold, which is the experiment this
audit could not afford.

Nothing in this audit contradicts the external-test figures the abstract reports (R² 0.39 for VDss, 0.46 for
CL); those come from 315 held-out compounds and are not affected by how the internal folds were cut — though
the same animal-feature question applies to any of those 315 that the animal models saw, which is not checked
here.

## Files
- data: `/data/rba4/raw/P1365/` (GitHub CSVs and the Zenodo artefacts, `downloads.tsv`),
  `/data/rba4/processed/P1365/`
- released code: `/data/rba4/src/P1365/`; released artefacts: `/data/rba4/raw/P1365/zenodo/`
- metrics: `results/reproduction/P1365_metrics.tsv`; predictions: `results/predictions/P1365.tsv.gz`
- `studies/P1365/results.json` (all conditions, per-fold medians, intervals, hyperparameter counts, the
  animal-overlap split), `prepare_check.json` (feature-matrix and animal-model checks)
- per-job checkpoints: `/data/rba4/tmp/P1365_runs/`
