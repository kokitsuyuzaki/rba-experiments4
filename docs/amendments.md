# 解析計画の変更記録

（なし。v1.0 は 2026-12-30 に固定）

## 2026-12-31 — framing after the prior-work review (no change to the analysis plan)

`docs/prior_work.md` establishes that the mechanism, the prevalence and the possibility of ranking
reversals are all already published, and that two studies measure the preprocessing effect at a larger
scale than this project: García-Hidalgo et al. (2026) over 50 radiomics datasets with an explicit
global-versus-nested comparison, and Asiaee et al. (2026, not peer reviewed) over 32 drug-response
methods by code inspection without re-measuring performance. The claim of this manuscript is therefore the
design and not the size: each paper's own reported value is reproduced first, so that failure to
reproduce is separated from the effect of the correction; the correction is decomposed step by step with
an interaction term; unsupervised decompositions are corrected with stated out-of-sample extensions; and
the verdict on each paper's conclusion follows a rule fixed before the results were seen. Nothing in the
conditions, the metrics or the selection rules changes. The word "first" is not to be used of the
mechanism, the taxonomy or the prevalence.

Also recorded as a limitation: the automatic screen's list of papers that study leakage rather than
contain it (`literature/prior_work_candidates.tsv`) missed most of the closest prior work, which was found
by citation following instead.

## 2026-12-31 — P0172 and P0503: budget and scope deviations recorded by the study agent

Results seen at the time of writing: none of the conditions below had finished; only the published values,
the released code and the availability probes were known.

**P0172 (10.3390/brainsci16020181).** No condition was run. The input to the step under test — the
per-subject spatially constrained ICA feature vector before ComBat — is not published, and the released
scripts read matrices whose variable is already `combat_result`. Regenerating it needs DPARSFA and the GIFT
toolbox in MATLAB, neither of which is installed. Reason code `RAW_MISSING`, with `ENV_FAIL` and `COMPUTE`
secondary. Raw ABIDE I and II imaging is openly downloadable, so this is not `DATA_NONPUBLIC`. The leak
classification is kept and reported with quotations; the performance comparison is not.

**P0503 (10.1177/25424823261449503).** Three deviations from §6 of the plan, all forced by the shared
workstation (load average 120–230 on 32 cores from other studies running concurrently; a single XGBoost fit
with the paper's hyperparameters took 81 s against a nominal few seconds):

1. The hyperparameter-selection path (L6) is measured with a 12-candidate search instead of the paper's 40,
   with a 3-fold inner cross-validation and 5 outer repetitions. The budget is identical in both arms, which
   is what §8 of the instructions requires of an A-versus-B pair; it is smaller than the paper's, which is
   reproduced only in condition A0.
2. The fully nested condition — feature selection *and* hyperparameter search both inside every outer
   training fold — was not run. Its cost is the product of the two (about 40 × 5 × 5 recursive eliminations
   per seed), several hundred CPU-hours here. The two paths are therefore reported separately: A versus B for
   the selection path at the published hyperparameters, and A_tune versus C_tuning for the tuning path.
   Reason code `COMPUTE` for the missing joint condition.
3. The spatial-dependence conditions (A_state, B_state, folds grouped by state) use 5 repetitions.

The main A-versus-B comparison keeps the 20 repetitions of §6.
