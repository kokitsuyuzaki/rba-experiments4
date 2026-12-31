# N0100 — what the reproduction shows

## A0: the authors' own output reproduces the published clock
The deposit releases both the table that goes *into* the decomposition
(`df_reformat_10_20240306.csv`, 2.58 GB, time spent in each of the 100 syllables per 10-minute bin per animal
per day) and the 45 age factors that come *out* of it (`df_tca_model_45_20240306.csv`), so the published claim
can be checked directly against the authors' own numbers. Keeping the fish-days that are complete (all 144
bins) and present in the released factor table gives **17,747 fish-days from 119 male ad libitum animals**, ages
22 to 392 days. Leave-one-fish-out over all 119 animals with `RandomForestRegressor()` at default parameters
on those released factors gives

* **Pearson R = 0.945** (published: 0.94),
* a median absolute error of 11.06 days over all fish-days, and **13.8 days** when the error is medianed within
  each age first, which is what "a median absolute error (MAE) of only 12 days across ages" describes.

The claim is therefore **reproduced** (difference 0.005 in R, well inside 5 pp).

## How a held-out animal enters the decomposition
The age-factor mode is the sample mode: one free row per fish-day, with nothing tying one animal's rows to
another's. The time-of-day (144) and syllable (100) factors are the shared structure. **An animal that was not
in the decomposition is placed by holding those two factors fixed at their fitted values and solving only its
own 45 loadings**, min over w >= 0 of ||vec(X_day) - (A_time (x) B_syllable) w||, a non-negative least-squares
problem in 45 unknowns against the 14,400-row Khatri-Rao product. The authors' decomposition is non-negative,
so the solution is taken under the non-negativity constraint: `rba4.steps.CP` extends a decomposition with
`np.linalg.lstsq`, whose negative loadings would lie outside the model's own parameter space.
`_hals_loadings` is the HALS coordinate-descent update `tensortools.ncp_hals` applies to this factor with the
other two held fixed; it agrees with `scipy.optimize.nnls` to 7e-3 in the loadings and 2e-6 in relative
residual. Fitted rows are re-solved the same way, so the only difference between a training row and a held-out
row is whether it was in the fit. `tests/test_N0100.py` asserts the non-negativity, the per-row independence,
and that the extension never does worse than the fit's own loadings on a fitted row.

## Result

| condition | scaling fitted on | decomposition fitted on | Pearson R | median abs. error (days) |
|---|---|---|---|---|
| P (published) | — | — | **0.94** | **12** |
| A0, all 119 animals | the authors' own released factors | | **0.945** | 11.06 (13.8 across ages) |
| A0, the 10 paired animals | the authors' own released factors | | 0.951 | 9.29 |
| A | all animals, all days | all animals, all days | **0.9273** | 10.38 |
| B | the fold's 118 animals | the fold's 118 animals | **0.9456** | 10.84 |
| C_scale = K_tca | the fold's 118 animals | all animals | 0.9276 | 9.70 |
| C_tca = K_scale | all animals | the fold's 118 animals | 0.9418 | 10.84 |

**A versus B.** Pearson R **rises** by 0.018 when the leak is removed: the paired difference A - B is
**-0.0183 (95% paired bootstrap -0.0272 to -0.0100)**, and the mean absolute error falls by 1.29 days
(-2.08 to -0.54). The magnitude sits just inside the plan's no-change band of 2 pp, so the conclusion is
*Maintained*, but the interval excludes zero and its **sign is against the leak**: refitting the scaling and the
decomposition inside each fold makes the behavioural clock slightly *better*, not worse. Nothing about this
pipeline depends on the held-out animal having been in the decomposition.

**What each step contributes.** Correcting only the decomposition recovers most of the gain
(C_tca R = 0.9418 against A 0.9273 and B 0.9456), and correcting only the scaling recovers almost none
(C_scale R = 0.9276). That asymmetry has a mechanical explanation which was measured directly: **79 of the 119
animals change no syllable's dataset-wide maximum**, the mean number of syllables whose maximum moves when an
animal is dropped is 0.82, and the dataset minimum is 0 for every syllable whatever is dropped. The min-max
constants are therefore almost the same whether they are fitted on 119 animals or on 118, so the L2 path is
real but nearly empty — and the memoisation exploits it, collapsing the 60 (condition, fold) pairs onto 19
distinct decompositions.

## A is not as good as A0, and the reason is component identification
The reimplemented pipeline (A, R = 0.9273) falls short of the authors' own factors on the same ten animals
(A0 restricted, R = 0.9512). The decomposition itself is fine — the rank-45 non-negative fit on all 17,747
fish-days reaches a normalised reconstruction error of **0.4706** in 59 HALS iterations — but CP components are
identified only up to which local optimum the fit lands in. Matching this audit's 45 components to the
published 45 optimally gives |correlation| **>= 0.90 for 25 of 45, >= 0.75 for 34 and >= 0.5 for 39**, with a
median of 0.915 and a minimum of 0.059. So about three quarters of the published age factors are recovered and
a handful are not, which is enough to cost 0.024 in R. This is a property of non-negative CP on this tensor,
not of the leak, and it applies equally to A and to B, so it does not bias the A-versus-B comparison.

A separate detail worth recording: the two released factor files `df_factor1_tca_45_W_20230812.csv` and
`df_factor2_tca_45_W_20230812.csv` do **not** reconstruct the released age factors — holding them fixed and
solving the loadings explains only about 8% of the variance of `df_tca_model_45_20240306.csv` (31% after
per-component rescaling), against 43% for factors this audit fitted itself. They appear to come from an earlier
fit than the released age-factor table. The age-factor table, which is what the clock actually uses, is
internally consistent and is what A0 is built on.

## Limitations
- **COMPUTE.** One rank-45 non-negative decomposition of the 17,747 x 144 x 100 tensor takes 17 to 25 minutes;
  the 19 distinct fits needed here cost **6.4 hours of wall time**, and a single `RandomForestRegressor()` fit
  on 17.6k x 45 takes 5 to 15 minutes on this heavily loaded machine. Leave-one-fish-out over all 119 animals
  was therefore affordable only for A0, where no decomposition has to be refitted. The paired conditions use
  leave-one-fish-out over a **random subsample of 10 animals** (1,634 fish-days, fixed seed 20261231): every
  fold still trains on 118 animals exactly as in the paper, only the number of folds is reduced. Recorded as
  reason code COMPUTE. Two random-forest seeds were used instead of ten, also for compute.
- Fidelity **F1 for A0** (the authors' own released factors, their scheme, the model the Methods name) and
  **F2 for A, B and the per-step conditions** (the decomposition and the scaling reimplemented from the text
  against the released pre-decomposition table).
- The upstream Gaussian hidden Markov model that defines the 100 syllables was fitted by the authors to a
  200-day subset and then applied to the whole dataset. Refitting it is out of scope — the roughly 30 billion
  pose frames it consumes are not released — so it is held fixed in every condition.
- The component count 45 was chosen by the authors by holding out 50% of *time bins*, not animals, so it is
  not an animal-level selection and is held fixed at 45 in every condition.
- `ScaleSyllables` does not clip, so a held-out day may fall slightly outside [0, 1] in the corrected
  conditions; this is deliberate, since clipping would be a second fitted decision.
