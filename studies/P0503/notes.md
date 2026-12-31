# P0503 — Identifying influential environmental drivers of Alzheimer's disease at the county level

doi:10.1177/25424823261449503 · PMC13662355 · code https://github.com/martinsria7/Alzheimers-Environment-Analysis

## What the paper does

3142 US counties. The outcome is the county-level estimated prevalence of diagnosed Alzheimer's disease
among Medicare beneficiaries aged 65+ (mean 11.14 %, range 5.6–18.4 %), taken from a supplementary table of
an earlier prevalence paper. The predictors are the 139 county-level indicators of the EPA's Environmental
Quality Index 2006–2010, in the EPA's own transformed form; one of them (percent voting Democrat in 2008) is
dropped as political, leaving 138. An XGBoost regressor is tuned by `RandomizedSearchCV`, then an XGBoost
importance-ranked recursive elimination drops the weakest 10 % of the remaining features repeatedly until 15
are left, and the model is cross-validated on those 15 by five-fold `KFold(shuffle=True, random_state=42)`.
Reported: **RMSE 0.89 ± 0.04, R² 0.62 ± 0.03**, and a SHAP ranking of the 15 survivors, which is the paper's
substantive output.

## The leak

Two steps are fitted on all 3142 counties before the five-fold cross-validation that is reported, and the
paper reports the cross-validated error of the result.

From the Methods, verbatim:

> Hyperparameters were optimized using randomized search with five-fold cross-validation over 40 candidate
> configurations.

> Feature selection used a recursive, importance-guided elimination procedure in which the XGBoost model was
> repeatedly fit and the least important 10 % of remaining features were dropped at each iteration until 15
> features remained.

and the notebook does exactly that, in that order, on the whole matrix
(`/data/rba4/src/P0503/repo/AD_XAI_02152026.ipynb`):

```python
cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(..., n_iter=40, cv=cv5, ...)
search.fit(X, y)                                     # cell 5 — all 3142 rows
selected_15 = rfe_xgb(best_model, X, y, target_n=15, drop_frac=0.10)   # cell 6 — all 3142 rows
rmse_scores = -cross_val_score(best_model, X[selected_15], y,
                               scoring="neg_root_mean_squared_error", cv=cv5, n_jobs=-1)  # cell 7
```

So the feature set whose error is reported was chosen with the held-out counties' outcomes in hand (L1), and
the hyperparameters were chosen on the same five folds that are then reported (L6). Classes **L1, L6, L7**,
evidence level **E1**: the text states the order, the released notebook confirms it, and the paper itself
concedes the consequence —

> Because feature selection was performed on the full dataset rather than nested within each cross-validation
> training fold, the subsequent five-fold cross-validation evaluated model performance conditional on a
> preselected feature set and may therefore yield optimistic performance estimates.

The imputation step (`X.fillna(X.median())`, cell 5) is also fitted on all rows and would be an L2 leak, but
the EPA file it reads has no missing values at all — the EQI readme says so ("There are no missing values")
and `prepare.py` asserts it (0 missing cells, 0 non-finite cells in 3141 × 138). The median imputer is
therefore the identity map and its contribution to the gap is exactly zero *by construction*, not by
measurement. No `C_impute`/`K_impute` condition was run, because it would be arithmetically identical to A.

## Data

Both inputs are public with no login and no application.

* EPA EQI 2006–2010 (`PCA_Input_Variables.csv`, 3143 × 143 — 4 identifier columns and the 139 indicators;
  the data dictionary splits those 139 into 43 air, 51 water, 18 land, 15 built, 12 sociodemographic).
* The county AD prevalence table, `alz13081-sup-0004-table2.csv` (3142 rows, 50 states), which the publisher
  serves only behind a 403 to this host; it was retrieved through the Internet Archive snapshot of the
  article page. `downloads.tsv` records the real URL, size and sha256.

The merge is by county and state name, with a hand-checked crosswalk for ten renamed or re-split areas
(Doña Ana, Hoonah-Angoon, two La Salle/LaSalle, Petersburg, Prince of Wales-Hyder, Shannon→Oglala Lakota,
Wade Hampton→Kusilvak, and Valdez-Cordova mapped to the population-weighted mean of its two successor areas).
**n = 3141**, one short of the paper's 3142: the EPA file carries both Bedford city VA and the District of
Columbia, and the AD table has an estimate for neither. The outcome reproduces to the published summary
(mean 11.149, min 5.60, max 18.40).

## Reproduction

`run.py a0` re-runs the released order exactly: the same 40-candidate `RandomizedSearchCV(random_state=42)`
over the notebook's own grid, the same `rfe_xgb` schedule, the same `cv5`.

* The search chose **the published hyperparameter vector exactly** — all nine values (n_estimators 700,
  max_depth 5, learning_rate 0.03, subsample 0.7, colsample_bytree 0.9, min_child_weight 3, gamma 0,
  reg_alpha 0.1, reg_lambda 3).
* The elimination kept 15 features, **12 of which are the paper's 15** (chloride, calcium, sulfate and
  nitrate precipitation; median household value, families in poverty, income inequality; open land,
  walkability, farms per acre, coal mines, benzo[a]pyrene). It kept civic and recreational establishment
  rates and unemployment where the paper kept PCBs, cyanide and dinoseb.
* **A0: RMSE 0.785 ± 0.049, R² 0.704 ± 0.022** (mean ± sd over the five folds, as the paper reports them)
  against the published 0.89 ± 0.04 and 0.62 ± 0.03.

The RMSE is 11.8 % *better* than published, so the verdict is **partial**, and the direction is the wrong one
for a leak story: the gap cannot be explained by my having removed the leak, because A0 keeps it. It is not
explained by the one missing county, and it is not the pre-elimination number either (condition D below, all
138 features, is better still, 0.749). Both figures imply the same outcome variance (0.89/√0.38 = 1.444,
0.785/√0.296 = 1.443), so it is not a different outcome column. I could not account for it and did not try
to tune towards it. The notebook in the repository was last touched after submission, so the released code
may not be the code that produced the published table.

## Conditions

Five-fold `KFold(shuffle=True)`, published hyperparameters, **twenty repetitions** with the folds shared
between conditions, uncertainty from a sample-level paired bootstrap (1000 draws) over the out-of-fold
predictions.

| condition | what is fitted where | RMSE | R² |
|---|---|---|---|
| A  | elimination on all 3141 counties, as released | 0.7887 | 0.7032 |
| B  | elimination inside each training fold | 0.7946 | 0.6987 |
| D  | no elimination at all — all 138 predictors | 0.7511 | 0.7308 |

**Delta = B − A = +0.0058 RMSE (95 % CI −0.0059 to +0.0250)**, and in R², A − B = +0.0044
(95 % CI −0.0046 to +0.0192): removing the leak costs 0.7 % of the error, and both intervals cover zero. By the plan's threshold this is **no change**, and the verdict on the paper's
performance claim is **Maintained** — with the caveat that the level it is maintained at is not the published
level.

The reason the leak is harmless here is visible in D: the elimination does not help. Fitting on all 138
predictors is *better* than fitting on any 15 of them, leaked or not, by 5 % of the RMSE. A selection step
that removes signal cannot leak much of it either, and with n = 3141 and 5 folds each training set is 80 %
of the data, so the all-data ranking and the in-fold ranking are nearly the same ranking.

The L6 path — the search reused on the very folds that are reported — is measured in its own group, because
it needs an inner cross-validation and so cannot share the main group's model column. The search budget is cut
from 40 candidates to 12 with a 3-fold inner split, identically on both sides of the contrast (recorded in
`docs/amendments.md`), and the selection stays leaked in both so that only the tuning moves:

| condition | what is fitted where | RMSE | R² |
|---|---|---|---|
| A_tune    | 12-candidate search on all counties, on the reporting folds | 0.8027 | 0.6926 |
| C_tuning  | the same search nested inside each training fold | 0.8046 | 0.6911 |

**Delta = C_tuning − A_tune = +0.0019 RMSE (95 % CI −0.0068 to +0.0129)** — 0.2 % of the error, interval
covering zero. Choosing hyperparameters on the reporting folds buys nothing measurable here, which is what one
would expect of a 40-candidate search over a coarse grid on 3141 rows: the candidates differ from each other
by far less than the fold noise. The two groups are not on a common scale (different search budgets, hence
different model columns), so no interaction term between the L1 and L6 paths is computed; the plan's
Σ(A − C_i) decomposition is reported per group instead. Nor does the group appear in the shared
ablation table, which pairs each C_ condition against an A *and* a B of the same group: a B here would nest
the search in every outer fold *and* run the elimination inside every inner fit — 12 candidates × 3 inner ×
5 outer × about 10 fits, roughly ten times the cost of C_tuning — and calling C_tuning "B" to make the row
appear would misstate it, because the selection still leaks on both sides of that contrast.

## Spatial dependence, recorded separately

Counties are not exchangeable: neighbours share climate, industry, demography and the same state Medicare
administration, so a random county split puts near-duplicates on both sides of every fold. Replacing
`KFold` with `GroupKFold` on state, holding out whole states, is not a leak condition — it is a different
and harder question — so it is reported apart from the A/B contrast:

| condition | folds | RMSE | R² |
|---|---|---|---|
| A_state | whole states held out, elimination on all counties | 0.9448 | 0.5740 |
| B_state | whole states held out, elimination inside the fold | 1.0067 | 0.5164 |

Two things change at once. The spatial split costs far more than the leak does — 0.789 → 0.945 RMSE, a fifth
of the error, and R² 0.70 → 0.57 — so most of the apparent accuracy of the published model is the accuracy of
guessing a county from its neighbours. And once the folds are spatially honest the leak stops being free:
**Delta = B_state − A_state = +0.0618 RMSE (95 % CI +0.0374 to +0.0868)**, and in R²,
A_state − B_state = +0.0577 (95 % CI +0.0339 to +0.0830) — 6.5 % of the error, an interval clear of zero,
and ten times the effect under random folds. Leakage through feature selection is cheap when the
training set nearly contains the test set and expensive when it does not.

## What actually moves: the driver ranking

The paper's claim is not really 0.89; it is the identity and order of the 15 drivers. That is the part the
leak protects. Measuring how often each feature survives when the elimination is run honestly inside each
training fold (25 fold-level selections per condition):

* mean Jaccard between selections: **0.903** fitted on all rows, **0.796** inside random folds (100 fold-level
  selections), **0.582** inside state-held-out folds (25).
* Seven of the paper's drivers are in **every one** of the 100 random-fold selections (chloride, nitrate,
  median household value, families in poverty, open land, farms per acre, civic establishment rate), with
  sulfate at 98/100 — the socio-economic and precipitation-chemistry core is solid. The tail is not: walkability
  93/100, benzo[a]pyrene 92/100, calcium 89/100, income inequality 87/100, coal mines **78/100**, and herbicide
  application — which is *not* among the paper's 15 — enters **56/100**, with unemployment at 32/100 and
  potassium precipitation at 26/100. Under state-held-out folds the tail collapses further: calcium 14/25,
  coal mines 15/25, benzo[a]pyrene 16/25, while herbicide reaches 11/25 and dinoseb 10/25.

So the published list of fifteen is a list that happens to be stable at this sample size for its
socio-economic core, and unstable at its tail — and the tail is where the paper's novel environmental claims
sit. The performance number survives the leak repair; some of the named drivers do not.

## Deviations

Recorded in `docs/amendments.md`: the main A/B/D group ran the full twenty repetitions, but the tuning and
spatial groups ran five (a single B repetition takes well over ten minutes on this heavily shared machine,
which the plan's §10 allows as grounds to reduce to five); a 12-candidate search with 3-fold inner cross-validation in place of the paper's 40 candidates for
the L6 group, applied identically to both sides of that contrast; and no fully nested
selection-plus-tuning condition, reason code `COMPUTE`.

## Files

* `prepare.py` → `/data/rba4/processed/P0503/county.pkl` (3141 × 138 plus the outcome)
* `pipeline.py` — the published hyperparameters, the notebook's search space, `Median`, `RFEXGB`
* `run.py {a0|main|tuning|spatial|resave|report}` → `results_*.json`, `results/reproduction/P0503_metrics.tsv`,
  `results/predictions/P0503.tsv.gz`
* `tests/test_P0503.py` — nine tests pinning `RFEXGB` to the notebook's drop schedule and showing that the
  in-fold version ignores held-out rows while the leaky one does not
