# S002 — the text and the released code disagree about ComBat, and the leak runs the other way

doi:10.1016/j.nicl.2021.102765, *NeuroImage: Clinical* 31:102765. Leak class **L2**, evidence level **E1** from
the paper's own words. The attribution question — which ComBat scope produced the published numbers — is
recorded as **not established** and held. Conditions A and B were nonetheless run, because the input matrices
are public and both candidate scopes are well defined.

## The data are public, and they are the matrices that go into ComBat

The authors' analysis repository, [brent-munsell/enigma_roi](https://github.com/brent-munsell/enigma_roi),
commit `e97e10b`, contains the ENIGMA-Epilepsy ROI tables themselves: `all.csv` (structural, 152 FreeSurfer
measures), `FA.csv` and `RD.csv` (diffusion, 41 JHU-atlas measures each), each row a pseudonymous subject code
plus site, age, sex, handedness and diagnosis. No login, no access request. Three checks establish that these
are the right matrices:

* They are **unharmonised**. The median per-feature one-way ANOVA F for site in `all.csv` is **8.41** raw and
  **0.49** after ComBat (`fidelity.json`), so site effects are still in them.
* The released row filter (`enigma_data.parse`: drop the listed columns, then drop any row with a null or
  non-positive feature) reproduces four of the paper's six headline counts **exactly** — 187 TLE-HS-L and 149
  TLE-HS-R structural, 1069 FA controls, 976 RD controls. Two it does not: the paper's 631 structural controls
  against 706 here, and its 268 diffusion TLE-HS-R against 280. Recorded, not reconciled.
* `rba4.steps.ComBat` and the authors' own `neurocombat_sklearn.CombatModel`, fitted on the same cohort with
  the same batch and covariates, agree to **5.3e-7 of a standard deviation**.

## What the text says

Three times, in plain words. Section 2.4: "Prior to pipeline construction (Section 2.6), multi-site ROI, age,
and sex differences were minimized using the ComBat technique." Section 2.7 then takes "an M × N
ComBat-harmonized and imbalance corrected ROI data matrix" and splits *that* 80/20. And the Limitations
paragraph inside section 4.6 volunteers the consequence:

> "First, because ComBat is applied to the entire data set, and then split into a train, validation, and test
> dataset, a bias is likely introduced into the classification pipeline. More specifically, because the
> harmonization parameters learned by ComBat included the test data, the test data is not completely unseen
> which may slightly enhance classification performance."

The same section is explicit that the *other* fitted steps are inside the split — "test data were not used to
learn the ROI variable scaling parameters or the optimal group classification model parameters" — which is why
condition A here fits ComBat on everyone and the min-max scaler inside the fold. Section 2.6.1 does read
literally as though the scaler too were fitted on everyone ("the minimum value across all participants was
computed"); that reading is measured separately as `K_scale` and `K_both` rather than folded into A.

## What the released code does

The opposite. `run_enigma.ipynb` builds

```python
pipeline = Pipeline([('scaler', column_trans), ('neurocombat', neurocombat_model), ('classifier', cls_model)])
grid     = GridSearchCV(estimator=pipeline, param_grid=cls_model.get_grid_dict(), cv=kfold, ...)
grid_result = grid.fit(ttv_dict['X_train'], ttv_dict['Y_train'])
```

and, in the cell that produces the reported cross-validation, the same pipeline inside `cross_validate`. ComBat
is a *step of the estimator*, so scikit-learn refits it on each training fold. `NeuroCombatModel` exists only to
make that possible: it carries a row index as the last column of `X` and looks the site and covariates up from
it (`i = X[:,-1].astype(int); self.sites_new = self.sites.iloc[i]`), which is exactly the machinery you need to
fit ComBat on a subset of rows inside a pipeline, and which nothing in the text hints at.

## Why the attribution cannot be settled

The two accounts cannot both describe the published runs, and the released snapshot is not the version behind
them in at least four checkable respects:

| | paper | released code |
|---|---|---|
| ComBat fit scope | whole data set, before the split | inside the cross-validated pipeline |
| split | 80/20 (§2.7) | `train_validation_percent=0.75` |
| C grid | 0.1 to 2.0 in 0.05 steps, 39 values (§2.6.3) | 9 literal values in `SVCModel.py` |
| step order | ComBat (§2.4) → scaling (§2.6.1) → classifier | scaler → ComBat → classifier |
| 1000 repetitions (§2.7) | every reported mean ± SD | no driver anywhere in the repository |

Dates settle the rest of it. The repository has one branch and one commit, pushed 2020-11-19, no forks and no
releases; the article was received 2021-01-27, revised 2021-07-15 and accepted 2021-07-17. The released code is
a snapshot from two months before submission and eight before the accepted revision, and no later state was ever
released. On top of that, `NeuroCombatModel.transform` indexes `Covars_train` with the test set's own 0-based
index column (`enigma_data.py` gives `X_train` and `X_test` independent indices from 0, and there is no
`Covars_test`), so every test participant would be harmonised against a *training* participant's site, sex and
age — a pipeline that could not have produced correct test-set metrics under either scope.

So: the published text states that ComBat was fitted on every participant; the only released snapshot would not
have done that; and nothing was released from the period in which the published numbers were made. The
attribution is **held** (`LEAK_UNCERTAIN`, `leakage.attribution.held: true`). The measured levels do not break
the tie either — see below.

## The measured effect, and its direction

Structural ROIs, all TLE-HS versus healthy controls, linear support vector classifier, 20 repetitions of the
paper's own 80/20 split with the C grid searched inside the 80%. The majority class is sub-sampled once per
repetition before the split, so every condition of a repetition scores the same participants.

<!-- RESULTS_TABLE -->

Three things stand out.

**The correction makes the number go up, not down.** Delta = A − B is **negative**. Fitting ComBat inside the
fold *raises* accuracy. This is the first paper in this audit where the leak is conservative with respect to the
paper's own headline value, and the authors predicted it: the same Limitations paragraph that confesses the leak
argues that whole-cohort ComBat *mitigated* a different problem, and ends "relatively lower classification
accuracy (i.e. 50 to 70%) could be an indicator of site bias removal."

**The reason is that site predicts diagnosis.** `site_confound.py` measures this with no imaging data at all: a
rule that assigns each site its majority training label, scored out of fold on the same splits, reaches
**72.4 ± 4.1% accuracy** on the primary task. Three of the 16 sites contribute only one class to the balanced
cohort, and the patient fraction per site runs from 0.0 to 0.917. The published 75% is barely above what the
scanner alone delivers. ComBat's job is to remove precisely that nuisance, so the more thoroughly it is removed
the lower the accuracy — and the ordering of the conditions is monotone in how thoroughly it is removed:
no harmonisation (D) > ComBat fitted in the fold (B) > ComBat fitted on everyone (A).

**The min-max scaler contributes nothing.** `K_scale` tracks B and `K_both` tracks A to within a few tenths of
a point, so the ambiguity in section 2.6.1 is immaterial; the whole effect is ComBat's.

## Reproduction verdict and what it does not prove

Condition A sits furthest from the published 0.75 and condition D closest. It is tempting to read that as
evidence about which version produced the published numbers, and it is not strong enough to: the
reimplementation differs from the published runs in the C grid (9 values, not 39), in the number of repetitions
(20, not 1000), in refitting the chosen C on the whole 80% where section 2.7 step 3 keeps the best of the ten
fold-pipelines, and possibly in the cohort (the paper's 631 controls are not reproduced). Any of those can move
the level by a few points. What the comparison does establish is the *sign and size of the Delta*, which is
estimated within a single consistent implementation and is the quantity this project is after.

## Secondary tasks and the cohort filter

Two of the paper's other comparisons were run: structural lateralisation (TLE-HS-L versus TLE-HS-R, published
SVM 83 ± 3.6%) and the first diffusion comparison (FA, TLE-HS versus HC, published SVM 76 ± 5.4%). Both need the
released cohort filter of `enigma_data.partition` — keep only label-by-site groups with more than nine members,
a rule the paper does not mention — because without it the lateralisation cohort contains sites of a single
participant and, in some repetitions, sites that miss the training split entirely, and parametric ComBat then
has nothing to estimate. The primary task is reported both without the filter (the paper's own 336 + 336) and
with it, so that the filter's effect can be read off directly.

A related note for the coordinator: `rba4.steps.ComBat` divides by zero and returns NaN for a batch holding a
single row, because the within-batch variance estimate is then the constant 1 for every feature and its variance
across features is zero, so the empirical-Bayes prior parameters `a = (2 s2 + m^2)/s2` and `c = (m s2 + m^3)/s2`
blow up. `ComBatSite.fit` in this study's `pipeline.py` falls back to the unshrunk `gamma = ` batch mean,
`delta = 1` for such a batch, which is the limit the iteration converges to as the prior variance goes to zero.
The shared library was left untouched.
