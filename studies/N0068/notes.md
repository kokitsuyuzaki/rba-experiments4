# N0068 — SMOTE before the split, declared leak-free in print

Advancing cardiovascular disease diagnosis with an interpretable and responsible AI framework.
*Scientific Reports* 2026; doi:10.1038/s41598-026-35451-3; PMC13183878.

## What the paper does

918 patients from the four UCI heart-disease sites (Cleveland, Hungary, Switzerland, Long Beach VA),
eleven features, binary outcome (508 positive / 410 negative). The headline model is a *causal-guided
ensemble voting classifier* (CGEVC): the six features with the largest average treatment effect on the
outcome are kept, and a soft-voting ensemble is fitted on them. Reported accuracy 89%.

## Leak classification

**L5 (resampling), evidence level E1** — asserted in the paper's own words and visible in the released
notebook.

> "The oversampling procedure was applied once on the combined dataset, after which clinical features
> were removed to create separate clinical and non-clinical subsets."
> — Methodology, Modeling on multi-regional data

> "Given that generalization has already been established, the use of SMOTE does not raise ethical
> concerns regarding data leakage."
> — Methodology, Modeling on multi-regional data

The code evidence is kept separate from the text evidence in `meta.yaml` (`leakage.code_evidence`). In
`01_modeling1.ipynb`, cell 37 runs `SMOTE(random_state=42).fit_resample(X, y)` on the whole combined
table and cell 41 then runs `train_test_split(X, y, test_size=0.2, stratify=y, random_state=123)` on the
*resampled* table. Synthetic minority rows are interpolated between neighbours drawn from all 918
patients, so rows built from a test patient end up in the training part, and rows built from a training
patient end up in the test part.

Two further paths were found while verifying the triage and are recorded in `meta.yaml`:

* **L5_ctgan** — the table the published CGEVC was actually fitted on is not the 1016-row SMOTE table but
  `combined_statslogExcluded_SMOTE_GenderBalancedWithCTGAN.csv`, in which a CTGAN synthesiser fitted to
  the whole SMOTE-expanded table generated 526 further rows to equalise sex within each outcome
  (`03_ctgan_gender_balance.ipynb`, cells 10/17/20: `.sample(84)`, `.sample(118)`, `.sample(324)`).
  Of its 1542 rows only 918 are real patients, so about 40% of the 309-row test set is synthetic. The
  paper declares this leak-free too. **Not assessable**: the notebook sets no seed for
  `CTGANSynthesizer` and `sdv` is not installed in this environment, so the path cannot be recomputed.
  Conditions A and B therefore cover the SMOTE path only and are a *lower bound* on the resampling leak.
* **L1** — every average treatment effect is estimated on the whole table including the outcome of every
  row, so the six features of the CGEVC were chosen with the labels of the patients the model is then
  scored on. Measured here as the `ate` stage.

Not leakage: the ensemble's hyperparameters are library defaults throughout, and no tuning is reported.

## Reproduction

The repository holds only a README; the analysis is a chain of nine public Colab notebooks and a public
Drive folder. All nine notebooks and all five CSVs were downloaded (`downloads.tsv`), and the notebooks
carry their stored outputs, so the authors' own printed numbers can be read directly.

| | accuracy | precision | n test |
|---|---|---|---|
| published (abstract) | 0.89 | — | — |
| authors' stored notebook output (08, cell 23) | 0.8867 | 0.886 | 309 |
| **A0** — their table, their split, rerun here | **0.8835** | 0.8854 | 309 |
| A0_s — the same on the 1016-row SMOTE table | 0.8873 | 0.8835 | 204 |

**reproduced** (|0.8835 − 0.89| = 0.65 pp ≤ 5 pp), fidelity **F1**: the authors' own data and their own
code path, transcribed from the notebooks rather than executed as notebooks.

The causal step reproduces exactly. On the authors' own 1542-row table every one of the eleven printed
ATE values is recovered to 9.2e-15 and every confounder set matches; the six features selected are
`['exang','slope','fbs','cp','sex','oldpeak']`, theirs exactly.

Two corrections to the paper's description, both verified in the notebooks:

* The CGEVC is a **five**-model soft-voting ensemble (XGBoost, LightGBM, Random Forest, logistic
  regression, k-nearest neighbours), not the three the text emphasises.
* The paper states a selection rule of |ATE| ≥ 0.1, but the authors' own ATE for `oldpeak` is 0.0926 and
  they kept it. Their realised rule is *the six largest |ATE|*; that is the rule used here, because it
  reproduces their feature set exactly and can be re-applied inside a fold. Recorded as an assumption.

`imblearn` preserves the dtypes of a DataFrame it is handed, which truncates the synthetic values of the
authors' int64 columns — their released SMOTE table is whole-numbered in every column but `oldpeak`.
`pipeline.IntSmote` reproduces that, which is needed as well as faithful: the causal step fits a
classifier to the discrete columns and will not accept interpolated values.

## Conditions

20 stratified 80/20 repeats of the 918 real patients (plan §6: holdout, 20 repeats; one repeat is far
under 10 minutes). Only real patients are ever scored; synthetic rows that fall in the test part are
discarded, as `rba4.core.transform_fold` requires.

| condition | accuracy | AUROC | MCC |
|---|---|---|---|
| A — SMOTE and the ATE selection on all 918 rows, then the split | 0.8549 | 0.9178 | 0.7062 |
| B — both inside the training part | 0.8524 | 0.9168 | 0.7017 |
| C_smote — SMOTE corrected, ATE still on all rows | 0.8524 | 0.9168 | 0.7017 |
| C_ate — ATE corrected, SMOTE still on all rows | 0.8549 | 0.9178 | 0.7062 |
| K_smote — B with SMOTE leaking | 0.8549 | 0.9178 | 0.7062 |
| K_ate — B with the ATE selection leaking | 0.8524 | 0.9168 | 0.7017 |
| D — logistic regression on all eleven features, in-fold | 0.8492 | 0.9105 | 0.6954 |

**Δ (A − B) in the paper's own metric: +0.0024 accuracy, 95% paired-bootstrap CI (−0.0163, +0.0272).**
AUROC +0.0010 (−0.0067, +0.0117). Per seed the difference is +0.0024 ± 0.0060, positive in 11 of 20
repeats, zero in 5 and negative in 4. Interaction term exactly 0.

Per-step attribution is unusually clean because `C_smote == K_ate == B` and `C_ate == K_smote == A` to
the last digit:

* the **L5 SMOTE path carries the whole difference** — all 0.24 pp of it;
* the **L1 causal-selection path contributes exactly nothing**. The six selected features are identical
  in every fold of every condition (`feature_frequency` is 1.0 for `sex, cp, fbs, exang, oldpeak, slope`
  and 0.0 for the other five, in all six conditions), so selecting on the whole cohort and selecting
  inside the fold give the same model. The ATE ordering on these eleven features is simply stable at
  n = 734.

## Conclusion

**Maintained** (plan §9): |Δ| = 0.24 pp is below the 2 pp "no change" threshold and well below the 5 pp
attenuation threshold, the CI is 4.3 pp wide and comfortably inside the 20 pp inconclusiveness bound, and
A0 reproduces the published value. The ladder's second attenuation clause is close but does not fire:
against the baseline D (0.8492) condition A's margin is 0.57 pp and condition B's is 0.33 pp, which is
57% of it rather than at most half — though at this size the comparison is noise either way. Whole-dataset SMOTE on 918 rows with an 11-feature tabular model does
not measurably inflate this result — the paper's assertion that its resampling "does not raise ethical
concerns regarding data leakage" happens to be harmless *here*, though the reasoning offered for it
("generalization has already been established") does not support it.

Two things worth separating from that verdict:

1. **A0 − A = 2.9 pp.** The published 0.89 is measured on a test set about 40% of which is synthetic. Run
   on the same pipeline but scoring real patients only, the accuracy is 0.855. The optimism in the
   headline number comes from *what is scored*, not from the order of operations — and that part is the
   CTGAN path, which could not be recomputed.
2. **B − D = 0.3 pp.** A plain logistic regression on all eleven features, fitted honestly in the fold,
   reaches 0.849 against the corrected CGEVC's 0.852. The causal selection and the five-model ensemble
   buy about a third of a percentage point on this dataset.

## Compute

Each of the 160 condition×seed jobs runs in a few seconds; the whole condition set took 745 s on three
workers. `N_JOBS = 3` rather than 6 because three other studies were holding workers on a machine at load
~180; all tree models are pinned to `n_jobs=1` and the BLAS thread limits are set in the environment.

## Paths

```
studies/N0068/prepare.py     the four released tables -> /data/rba4/processed/N0068/{real,smote,ctgan}.pkl
studies/N0068/pipeline.py    CausalATE, IntSmote, cgevc()
studies/N0068/run.py         A0, A0_s, A, B, C_*, K_*, D
studies/N0068/results.json
studies/N0068/downloads.tsv  5 CSVs + 9 Colab notebooks, with sizes and sha256
tests/test_N0068.py          contract of IntSmote and CausalATE, and of the leaky/corrected switch
results/reproduction/N0068_metrics.tsv
results/predictions/N0068.tsv.gz
/data/rba4/raw/N0068/        the untouched downloads (notebooks under notebooks/)
```
