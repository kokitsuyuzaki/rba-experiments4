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

## 2026-12-31 — S001, S002, S003: three adjudication cases, recorded by the study agent

Results seen at the time of writing: for S002, the structural TLE-HS-versus-HC conditions of a first run on the
paper's own unfiltered cohort (A accuracy 0.661, B 0.703, no-harmonisation baseline 0.773); for S001 and S003
no conditions exist to have seen. Nothing in the conditions, the metrics or the selection rules changes.

**S001 (10.3390/genes11121493).** No condition was run and none is definable. The tensor's modes *are* the
outcome: the sixteen classes are the pairs (multiomics measurement group, tissue), and the tissue is mode k of
x(i,j,k,m) in R^(123817 x 24 x 2 x 3), so the discriminant feature u(1,j) u(2,k) u(1,m) of a held-out sample
needs that sample's own tissue index k* and measurement-group index j* — that is, its label. There is no sample
mode along which one sample can be removed and projected back; a "sample" is a cell of a 24 x 2 x 3 index grid.
Reason code `NO_OOS_EXTENSION`, with `CODE_MISSING` secondary, conclusion `Not_assessable` by §9. The 49 GB
GSE130408 archive was deliberately not downloaded: an A0 reproduction with no definable B to compare it against
would not answer the question. The finding is checked instead against the paper's own Tables 2, 7 and 8 and
against the algebra of a two-level tensor mode (`studies/S001/structure_check.py`).

**S002 (10.1016/j.nicl.2021.102765).** Conditions A, B, K_scale, K_both and D were run. Five deviations:

1. The C grid is the nine values of the released `SVCModel.py`, not the thirty-nine of §2.6.3, to keep one
   condition inside the hour. The grid is identical in every condition.
2. The chosen C is refitted on the whole 80% split, where §2.7 step 3 keeps the best of the ten fold-pipelines.
3. Twenty repetitions, not the paper's one thousand (§6 of the plan).
4. The released cohort filter of `enigma_data.partition` (keep only label-by-site groups of more than nine; the
   paper does not mention it) is applied to the lateralisation and diffusion tasks, where without it a site
   contributes a single participant or misses the training split altogether and parametric ComBat has nothing to
   estimate. The primary structural task is reported both without the filter — the paper's own 336 + 336 — and
   with it, as separate dataset rows. The filter was chosen on the site-coverage diagnostic that
   `results.json:site_coverage` records (smallest site in the cohort, smallest site in the training split, sites
   absent from the training split), never on any accuracy; on the primary task, where it is not needed, it moves
   the Delta by 0.4 pp.
5. `ComBatSite.fit` in `studies/S002/pipeline.py` substitutes the unshrunk gamma and delta for a batch holding a
   single row, where `rba4.steps.ComBat` divides by zero and returns NaN (the within-batch variance estimate is
   then the constant 1 for every feature, so its variance across features is zero and the empirical-Bayes prior
   parameters blow up). That is a latent bug in the shared library; it was left for the coordinator rather than
   patched here, because other studies were running against `scripts/rba4/` at the time.

The attribution question the paper poses — whether the published numbers came from the whole-cohort ComBat its
text describes three times, or the in-fold ComBat its released pipeline implements — is recorded as **not
established** (`LEAK_UNCERTAIN`, `leakage.attribution.held: true`): the only released snapshot was pushed
2020-11-19, two months before the article was submitted and eight before the accepted revision, and it
contradicts the text in four further checkable respects. The A/B pair is still run, because the input matrices
are public and both candidate fit scopes are well defined. The measured levels are not treated as evidence
about which version ran.

**S003 (10.1016/j.celrep.2021.108927).** No condition was run, by step 2 of the brief: the scaling and the HOSVD
are refitted on the sub-tensor that excludes the held-out patient, and that patient enters by a genuine
out-of-sample projection onto the training location vectors. Reason code `LEAK_ABSENT`, evidence level `E5`,
conclusion `Maintained`. Two sentences of the paper would, read literally, describe a representation-learning
leak that the released code does not contain; both are recorded under `leakage.text_code_discrepancies`.
