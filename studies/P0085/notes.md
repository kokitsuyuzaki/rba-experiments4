# P0085 — what the reproduction shows

## What the paper says about its own leaks
This paper is unusual: it reports the leak itself. The abstract advertises "NSGA-II Pareto-optimal weight
optimization under leak-free cross-validation", but the body then lists four fitted steps that were not
inside the folds — median imputation and the top-2000-variance filter "performed once on the pooled cohort
prior to the outer cross-validation split, rather than per-fold" (Section 2.2), ComBat "estimated once on
the full internal cohort prior to the 5-fold split, allowing held-out test samples to contribute to the
estimated parameters" (Section 2.4), and the 500-gene SHAP selection taken "on the training set of the
first outer (internal) cross-validation fold, and the same gene set ... consistently applied across all
subsequent folds" (Section 2.5). Section 2.6.1 calls these "an acknowledged, partially unquantified source
of optimistic bias". The released code confirms every one of them line by line, so the evidence level is
E1 with E3-grade code corroboration, and the classification is **L2** (unsupervised preprocessing on all
samples) **+ L1** (label-driven selection whose gene set is reused on four fifths of the evaluation).

The authors also bounded it themselves, on one fold: re-deriving ComBat, SHAP and the hyperparameters from
fold 2's training partition alone gave F1-macro 0.707 against 0.726, **ΔF1 = −0.019** (Table 3). This audit
puts the same quantity at 1.86 pp over all five folds and three seeds — the authors' bound was honest.

Two steps are explicitly **not** leaks and were left alone: StandardScaler and SMOTE were already
training-only (Section 2.6.1), and the NSGA-II weights are already re-optimised inside each outer fold.

## Reproduction
The data preparation reproduces the paper exactly: the three GEO cohorts intersect to **16,156 genes**,
there are **132,303 missing values**, and dropping the 11 ALK samples leaves **n = 774** with EGFR 219,
KRAS 189 and TN 366 — every one of those figures is printed in the paper.

| condition | model | F1-macro (fold mean) | accuracy | AUROC |
|---|---|---|---|---|
| published, Table 5 | ParetoVoting | 0.7364 | 0.7365 | 0.8772 |
| **A0** the paper's order, its split, its 500 genes | ParetoVoting | **0.7244** | 0.7300 | 0.8783 |
| published, Table 5 | SoftVoting | 0.7350 | 0.7352 | 0.8773 |
| **A0** the paper's order, its split, its 500 genes | SoftVoting | **0.7229** | 0.7261 | 0.8784 |

A0 lands 1.20 pp below the published ParetoVoting figure and 1.21 pp below the published SoftVoting figure
— **reproduced** by the plan's 5 pp rule — with accuracy within 0.7 pp and AUROC within 0.2 pp of both.
This is condition A0 in the F1 sense for the data and the settings (the authors' own cohorts, split, 500
genes and Table 4 hyperparameters) but the model code is reimplemented from their script, so the fidelity
is recorded as **F2**: `neuroCombat` is replaced by this repository's ComBat, which agrees with R's
`sva::ComBat` to 1.6e-9 on this very matrix, and the 200 NSGA-II trials reuse one set of inner-fold
probabilities instead of refitting five learners per trial, which cannot change the selected weights.

## Moving the four steps inside the folds
ParetoVoting is the model the paper proposes as best, and F1-macro is the first metric its abstract gives
for that model, so that is the primary target.

| condition | F1-macro (pooled, mean of 3 seeds) | accuracy | AUROC |
|---|---|---|---|
| A  all four steps on all 774 samples | 0.7294 | 0.7321 | 0.8827 |
| B  all four steps inside the fold | 0.7108 | 0.7140 | 0.8691 |

**A − B = +1.86 pp of F1-macro, paired bootstrap 95% CI [−0.11, +3.71] pp.** The sign is the same at every
seed — +2.18, +1.44, +1.97 pp at seeds 42, 0 and 1 — and the same for every metric: accuracy +1.81 pp
(CI [−0.13, +3.49]), MCC +2.96 pp (CI [−0.14, +5.75]) and AUROC +1.36 pp (CI [**+0.59**, +2.17]). AUROC is
the only one whose interval excludes zero, because it does not depend on the decision threshold and so
carries less fold-to-fold noise. SoftVoting behaves the same way but smaller: A − B = +0.87 pp of F1-macro,
CI [−1.40, +3.07], with the same AUROC gap of +1.36 pp, CI [+0.79, +2.00].

By the plan's thresholds 1.86 pp is **no change at 2 pp** and a change at 1 pp. Condition B still reaches
F1-macro 0.711 and AUROC 0.869 against a majority-class baseline of 0.473 accuracy (F1-macro about 0.21),
so the paper's conclusion survives: the verdict is **Maintained**, with the leak worth just under two
points of F1-macro rather than the difference between a working and a non-working classifier.

## Which step pays for it
The per-step conditions were run on SoftVoting, which costs a third of ParetoVoting per condition, and at
the paper's own seed 42 only; the differences below are therefore against the seed-42 value of A (0.7250)
or B (0.7093), never against the three-seed means above.

| step moved | A − C_x (pp of F1-macro) | K_x − B (pp) |
|---|---|---|
| median imputation | +0.34 | −0.62 |
| the two ComBat corrections | −0.09 | −0.42 |
| top-2000-variance filter | +0.07 | +1.37 |
| SHAP 500-gene selection | **+2.42** | **+0.92** |

The label-driven step is the one that matters. Correcting only the SHAP selection costs more (+2.42 pp)
than correcting all four together (+1.57 pp at this seed), and leaving only the SHAP selection leaking
while correcting the rest recovers +0.92 pp of that 1.57. The interaction term,
(A − B) − Σ(A − C_x) = −1.17 pp, says the steps do not simply add: once the preprocessing is corrected, the
in-fold SHAP ranking has less to exploit.

The three unsupervised steps are individually worth nothing resolvable. ComBat is the clearest case: moving
it inside the fold *raises* F1-macro by 0.09 pp, which matches both the paper's own ablation (Table 12, "No
ComBat" −0.0052) and its single-fold check, where correcting ComBat on top of SHAP and the hyperparameters
improved the leak-free score from 0.676 to 0.707. The honest reading is that correcting ComBat per fold is
not a cost at all here, and the paper's Section 4 conclusion — that ComBat's value is in cross-platform
generalisation, not in internal cross-validation — holds.

**These per-step numbers should not be over-read.** A five-fold split of 774 samples carries roughly ±2 pp
of fold-to-fold noise on F1-macro (the paper itself prints ±0.023 to ±0.039 per row of Table 13), and the
single-seed C and K differences for imputation, ComBat and the variance filter are all inside that. The
C/K asymmetry on the variance filter (+0.07 against +1.37) is the clearest sign of it. Only the SHAP
result, at +2.42 pp and consistent in direction with A − B at all three seeds, is above the noise.

## Secondary observations
- **PC1 variance.** Section 2.4 reports that ComBat cut the first principal component's share of variance
  from 11.5 % to 10.2 %. Measured here, the second ComBat moves it from 14.21 % to 13.97 % on the top-2000
  matrix, and the first ComBat moves it from 87.00 % to 13.09 % on the 16,156-gene matrix. The direction
  agrees; neither pair of absolute values matches the published pair, and the paper does not say which
  matrix it measured. Recorded, not resolved.
- **Hyperparameters.** Table 4's values are exactly the `BEST_PARAMS` dictionary of the released script.
  Rerunning the paper's own 50-trial Optuna search for the SVM from the data recovers the rbf kernel and
  `gamma = "auto"` and C = 1.262 against the published 1.541; the published values are used throughout.

## What could not be done
- **The hyperparameter search is a fifth leaking step and is not measured.** It too ran once on fold 1's
  training partition (Section 2.6.1 (3)). Re-running a 50-trial Bayesian search inside every fold would
  give condition B a larger search budget than condition A, which the plan forbids, so the published
  hyperparameters are held fixed in every condition. The A − B reported here therefore omits this path.
  The authors' own single-fold check puts SHAP + hyperparameters together at ΔF1 = −0.051 before ComBat is
  also corrected, so the full effect is larger than the 1.86 pp measured here — how much larger is not
  established by this audit.
- **Repetitions are 3, not 20** (reason code `COMPUTE`): one repetition of one condition took 8 to 62
  minutes on a machine shared with about twenty other runs. A0 and the eight per-step conditions were run
  at the paper's own seed only.
- **The per-step decomposition is on SoftVoting, not ParetoVoting.** The two are published as
  indistinguishable (F1-macro 0.7350 against 0.7364, Cliff's δ = −0.12 per the abstract) and reproduce to
  within 0.15 pp of each other here, but the decomposition is strictly a SoftVoting result.
- **The external TCGA-LUAD validation was not audited.** It is a genuine held-out cohort and the reported
  reference-batch harmonisation is the right procedure for it; the audited claim is the internal
  cross-validation of Table 5.
