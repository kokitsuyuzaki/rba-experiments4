# Verifier review 01 — RBA4 manuscript against its evidence

**Date: 2026-12-31.** Reviewer role: adversarial verification. Nothing in the manuscript, the tables or the
study files was edited by this review.

## What was checked, and against which snapshot

The repository was being rewritten throughout the review. `results/tables/*` was regenerated at 02:18, 02:19,
02:23–02:24, 02:34–02:36 and 02:36–02:38 UTC; `manuscript/manuscript.md` was regenerated at 02:23, 02:27:35,
02:34:07 and 02:38:50. Two studies (`studies/P1365/run.py`, `studies/P1287/run.py`) were still running.

Unless a finding says otherwise, every claim below was recomputed from the state of
**02:38:50 UTC** (`manuscript/manuscript.md`, `manuscript/numbers.json`) against
**results/tables as of 02:36–02:38** and the per-study files in `results/reproduction/` and
`results/predictions/`. Recomputation was done with independent scripts, not by rerunning
`scripts/manuscript/compose.py`, `scripts/statistics/aggregate.py` or `scripts/statistics/analyse.py`.

**Numbers that do verify.** All literature counts reproduce exactly: `n_search` 18,509 (rows of
`literature/search_results.tsv`), `n_hits` 36,619 (sum of `hits` in `literature/search_log.tsv`, 12 query ids
× 6 periods), `n_fulltext` 17,329 (`/data/rba4/raw/fulltext/*.xml.gz`), `n_screened_flagged` 3,271
(`candidates_priority.tsv`), `n_triaged` 280, eligible 42 / excluded 226 / uncertain 12, and the reason-code
counts. The family statistics reproduce: accuracy n=9, median 0.00 pp, q1 0.00, q3 1.50, max 18.97→19.0;
AUROC n=6, median 0.39→0.4, q1 −0.40, q3 1.90, max 19.56→19.6; shares 29/59/12, 24/65/12, 12/88/0.
Accuracy-type differences are in percentage points and the sign convention (A−B, B−A for errors) is applied
correctly, including the relative scale for the one error-family paper (P0503, 0.0053126 absolute →
0.00673768 relative). Exactly one row has `is_primary == 1` per study and no study appears twice, so no paper
contributes more than once to any pooled count. AUROC is computed from pooled out-of-fold predictions
(`scripts/rba4/metrics.py:30,33`), as the Methods state.

---

# Findings, most serious first

## 1. P0417's "A versus B" is not a fit-scope comparison, and the two arms do not evaluate the same samples

**What the manuscript says.** Abstract, lines 18–21: "The two runs share samples, folds, seeds, algorithms,
hyperparameter grids, search budgets and metrics, so the only thing that differs between them is where each
fitted step was fitted — with one documented exception, that a paper which chose a quantity on its reported
folds has that choice made by an inner cross-validation in the corrected run." Methods, line 258: "A keeps the
authors' order of operations but uses the outer folds, seeds and evaluation samples shared with the corrected
run."

**What the evidence shows.** `studies/P0417/notes.md:3–11` records that the preprocessing leak this paper was
selected for is **absent** ("Reason code `LEAK_ABSENT`"), and lines 12–28 record that the three steps that do
run on the whole cohort "could not be moved inside the folds either". What `results/reproduction/P0417_metrics.tsv`
actually contains under conditions A and B is the cohort-exclusion contrast described at
`studies/P0417/notes.md:44–56`: A is the mean C index over the paper's 20 cohorts, B is the mean over 21
cohorts with PRAD put back. Confirmed directly: for `metric == cindex, model == BlockForest` only condition
`A0` carries per-cohort rows (62 of them); A and B exist only at `multiomics:aggregate`,
`twoblocks:aggregate`, `twoblocks_mutation:aggregate`. So for P0417

* **A and B do not evaluate the same samples** — B adds an entire cohort (PRAD) of patients absent from A;
* **no fitted step is relocated at all** — the difference is which datasets enter an average;
* **there are no per-sample A/B predictions** — `results/predictions/P0417_*.tsv.gz` contain condition `A0`
  only, so the paired bootstrap the Methods promise (line 291) cannot have been computed for this paper.

P0417 is nevertheless `is_primary == 1` in `results/tables/primary.tsv` with delta 0.0049, it is the sole
member of the `cindex` family, and it is counted as "unchanged" in all three share counts (24 % / 65 % / 12 %,
29/59/12, 12/88/0) that appear in the abstract and in Results line 106.

**What would fix it.** Either drop P0417 from the primary set and the share counts and report it only in the
narrative as the L6 cohort-exclusion case it is, or state in the Results and in the Figure 2 legend that one
of the papers in the pooled counts differs between arms in which cohorts are averaged rather than in where a
step was fitted. The abstract sentence "the only thing that differs between them is where each fitted step was
fitted" cannot stand as written while P0417 is inside the set.

## 2. "936 single-step conditions" is the row count of the whole ablation table, not a count of single-step conditions

**What the manuscript says.** Results, line 117: "936 single-step conditions, covering 21 named steps that
fall into 10 families, separate the contribution of each fitted step from their joint effect (Figure 3)."

**What the evidence shows.** `results/tables/ablation.tsv` has exactly 936 data rows, and `compose.py` sets
`n_ablation_rows = ints(len(abl))` — every row of the table, with no filter. Of those 936:

| | rows | distinct condition names | distinct (study, dataset, model, condition) |
|---|---|---|---|
| `C_*` (corrects one step) | 440 | 21 | **39** |
| `K_*` (leaves one step published, corrects the rest) | 496 | 19 | 45 |

Three separate inflations compound:

* `K_*` conditions are not single-step corrections — the Methods itself (line 263) defines them as "leave one
  step as published and correct the rest". `K_both` (40 rows) moves several steps at once and `common.py`
  excludes it from the per-step analysis via `MULTI`.
* Every condition is counted once **per metric**. Each study writes up to 12 metrics, so `C_select` on N0028
  appears 12 times. The number of distinct single-step condition instances is 39, not 936 — a factor of 24.
* Only 13 of the 19 papers contribute any `C_*` condition at all, with 1–3 steps each (N0209 and N0252: one
  step; N0051: 3 on 4 metrics).

The "21 named steps" is defensible (`nunique` of 21 distinct `C_*` names), though those 21 names come from 13
papers.

**What would fix it.** Report the honest count: "39 single-step conditions across 21 named steps in 13
papers", and compute `n_ablation_rows` from
`abl[abl.condition.str.startswith("C_")].drop_duplicates(["study_id","dataset","model","condition"])`.

## 3. The abstract's "largest single change" is the wrong maximum

**What the manuscript says.** Abstract, lines 23–24: "...and the area under the ROC curve by a median of 0.4
points (−0.4 to 1.9), with the largest single change 19.0 points." Japanese abstract, line 11:
"最大の変化は 19.0 ポイントであった".

**What the evidence shows.** 19.0 is `accuracy_max_drop` only. Over all 17 primary comparisons the largest
single change is **19.56 pp**, N0028's AUROC (`results/tables/primary.tsv`, row N0028: A 0.862605, B 0.667017,
delta 0.195588) — and the sentence immediately above it in the abstract quotes "19.6" as the AUROC family's
largest. The abstract therefore names a smaller number as "the largest single change" one clause after
printing a larger one. Both editions carry the error.

**What would fix it.** Use `max(accuracy_max_drop, auroc_max_drop, ...)` for the abstract sentence, or say
"the largest single change in an accuracy-type metric".

## 4. The ranking statistic pools metric families, counts each paper twelve times, and scores six of its forty-two comparisons in the wrong direction

**What the manuscript says.** Abstract, lines 26–28: "Among the 4 papers that put several methods on one
dataset and metric, 31% of method pairs (147 of 474) change order and the best method changes in 12 of 42
comparisons." Results, lines 170–175, repeats it and adds "Rankings move more than the headline numbers do"
and "A method can therefore lose its place in a benchmark without the published accuracy of any single method
changing much".

**What the evidence shows.** Recomputed from `results/tables/performance.tsv` exactly as
`scripts/statistics/analyse.py` does (groups keyed on `study_id, dataset, metric` with ≥2 models): 42 groups,
474 pairs, 147 reversals (31.01 %), 12 winner changes. The 42 "comparisons" are

* **four papers, each counted once per metric** — N0004: 12, N0006: 12, N0034: 12, P0417: 6. The same model
  ranking on the same samples is counted twelve times, so neither 474 nor 42 is a count of independent
  comparisons, and the unit is not a paper.
* **pooled across metric families**, which the plan (§10, "異なる指標を平均しない") permits only for the
  share-of-papers counts of §8: of the 42 groups, 24 are `accuracy`, 6 `auroc`, 6 `error`, 3 `cindex`, 3
  `other`.
* **scored with `best = highest` regardless of direction.** `analyse.py` takes
  `g.sort_values("A", ascending=False).model.iloc[0]` as the winner. Six of the 42 groups are the error family
  (`brier` and `logloss` for N0004, N0006, N0034), where lower is better, so the *worst* model is recorded as
  the winner. Three further groups are `mean_rank`, which is not a performance metric at all — it is P0417's
  published mean rank of ten methods, where lower is better — and `is_performance()` does not filter it out.
* **41 of the 147 "reversals" involve a tie.** `np.sign(v[i,0]-v[j,0]) != np.sign(v[i,1]-v[j,1])` counts a
  sign of 0 in either arm as a reversal; with LOOCV accuracies on 14 samples (N0034) ties are common.

"Rankings move more than the headline numbers do" compares 31 % of *method pairs* with 24 % of *papers* —
different units, different denominators, and the first is not a rate over anything the design sampled.

**What would fix it.** Restrict the ranking analysis to each paper's own primary metric (one comparison per
paper), use `HIGHER` to orient the winner, drop `mean_rank` from `is_performance()`, count a sign of 0 as a
tie rather than a reversal, and report the number as "n of 4 papers" rather than a percentage of pairs. Remove
the "Rankings move more than the headline numbers do" comparison or restate it in one unit.

## 5. The primary-target rule is not enforced: three of seventeen primaries were chosen by alphabetical tie-break

**What the manuscript says.** Methods, lines 289–291: "One comparison represents each paper, chosen by a rule
fixed before the results were seen: the task and metric the paper's abstract reports first for the model it
proposes or singles out." The plan §5 requires this to be written into `studies/<ID>/meta.yaml:primary` before
the run.

**What the evidence shows.** `aggregate.py` implements the rule by exact string equality and, when the match
fails, falls through to `cand.sort_values(["dataset","model"]).index[0]` — alphabetical order — without
warning. Replaying the selection logic over all 17 papers, the declared target was not found in nine cases;
in three of those the fallback changed the answer:

| paper | declared in `meta.yaml` | used in `primary.tsv` | effect |
|---|---|---|---|
| **N0006** | model "random forest on the **52 fingerprint genes**" | "RandomForest on the **33 non-GSE156063 descriptors**" | the declared model's delta is **+2.16 pp**; the one used is **+2.34 pp** — the fallback picked the larger drop |
| **N0209** | metric **"AUC"**, published value 0.979 | metric **accuracy** | `family_of("AUC")` returns `other`, the family fallback is empty, so all ten metrics became candidates and `accuracy` won alphabetically. The AUROC delta is −0.33 pp against −0.35 pp, but the family assignment changes: with the declared metric the families would be accuracy 8 / AUROC 7, not 9 / 6 |
| **P0783** | `dataset: class123` (the abstract's AUC = 0.784, 257 features) | `class1` (39 features) | `class123` was never run as an A/B pair; `results/reproduction/P0783_metrics.tsv` contains only `class1` |

In four further cases (N0004, N0031, N0034, N0028) the declared model string also failed to match and the
alphabetical pick happened to coincide with the intent.

For P0783 the substitution is also undocumented: `studies/P0783/meta.yaml` names `class123`,
`studies/P0783/notes.md:81–96` records the compute limits but not the change of primary dataset, and
`docs/amendments.md` has no P0783 entry at all.

**What would fix it.** Make the selection fail loudly: if the declared dataset, metric or model is not present,
raise rather than fall back, and record the substitution in `docs/amendments.md` with the reason. Fix
`family_of` to recognise `auc`. Re-point N0006 at the declared model and N0209 at the declared metric, or
amend the meta files with a dated reason.

## 6. A Matthews correlation is counted in the accuracy family, and it is the family's maximum

**What the manuscript says.** Results, lines 101–104: "metric families are never pooled. For accuracy-type
metrics the median difference is 0.0 points over 9 papers (interquartile range 0.0 to 1.5, largest 19.0)".
Methods, line 288: differences "using a band of two percentage points".

**What the evidence shows.** `aggregate.py:FAMILY` maps `mcc` to `accuracy`, alongside `sensitivity`,
`specificity`, `precision`, `kappa`, `dice` and `iou`. P0798's primary metric **is** `mcc`
(`primary.tsv`: A 0.895704, B 0.706003, delta 0.189701), and that 18.97 is the accuracy family's `max_drop`
and the number the abstract prints as "the largest single change 19.0 points". The plan §10 lists the families
as AUROC / Accuracy系 / C-index / 相関・R2 / 相対誤差; the Matthews coefficient is a correlation coefficient on
[−1, 1], belonging to the 相関 family, and a 0.19 change in it is not 19 percentage points of anything.
`kappa`, `youden` and `iou` are in the same position.

**What would fix it.** Move `mcc`, `kappa` and `youden` to the `correlation` family, or add a sentence stating
that the accuracy family as used here means "bounded classification summaries on [0,1] or [−1,1]" and that one
of the nine is a Matthews coefficient. Either way the abstract should not call a ΔMCC "points".

## 7. P1221 has a complete A/B comparison and is excluded from every table and every number with no recorded reason

**What the manuscript says.** Limitations, line 202: "Several analyses could not be rebuilt at all, for
reasons recorded individually in Supplementary Table S9." Plan §4: "実行に着手した論文は、結果にかかわらず
すべて報告する."

**What the evidence shows.** `results/reproduction/P1221_metrics.tsv` holds a finished A/B pair for both
segments of a Tucker-decomposition pipeline (`studies/P1221/run.py` header: "Condition B refits the
decomposition on the 38 training samples of each fold"), and `results/reproduction/P1221_segments.tsv` and
`studies/P1221/results.json` hold the summary:

| segment | A auroc_micro | B auroc_micro | A accuracy | B accuracy |
|---|---|---|---|---|
| 0 | 0.74622 | 0.73241 | 0.61538 | **0.53846** |
| 1 | 0.69428 | 0.68475 | 0.53846 | 0.51282 |

It is a real audited paper — `literature/seed_metadata.tsv:3`, doi 10.1016/j.acax.2019.100005, PMC7587030,
*Analytica Chimica Acta: X* 2019 — and `results/tables/prior_work.tsv:43` lists it among the five studies with
metrics files. But `studies/P1221/` contains no `meta.yaml`, and `aggregate.py` iterates
`studies/*/meta.yaml`, so P1221 is absent from `studies.tsv`, `performance.tsv`, `primary.tsv`,
`summary.json`, `S5`, `S9` and every number in the manuscript. There is no reason code for it anywhere,
because it is not in the ledger to carry one.

The direction matters: the segment-0 accuracy drop is 7.7 pp, which would add a fourth "dropped at 5 pp" paper
and change the 12 % / 88 % band, and it is a decomposition case — the class the manuscript devotes a whole
Results section to.

**What would fix it.** Either write `studies/P1221/meta.yaml` with its declared primary target and let it into
the tables, or record an explicit reason code for its exclusion in the ledger and in S9. An exclusion that is
invisible because a file is missing is the hardest kind to defend.

## 8. "19 ... rebuilt and evaluated end to end" counts two papers that have no corrected run

**What the manuscript says.** Results, lines 87–89: "The study ledger holds 58 papers ... and 19 of them have
been rebuilt and evaluated end to end, across 10 fields." Abstract, line 16: "rebuilt 19 benchmarks from their
own deposited data".

**What the evidence shows.** `aggregate.py` sets `has_results = p.exists()` — true if a metrics file exists at
all. The 19 include:

* **N0239**: `results/reproduction/N0239_metrics.tsv` contains condition `A0` only, no A and no B, and
  `results/predictions/N0239.tsv.gz` likewise. `studies.tsv` records its cv as "none; the reported estimate is
  the forest's own out-of-bag vote AUC" — which is also not a cross-validated estimate, and so does not meet
  the plan's §3 eligibility condition.
* **N0265**: a single row, `condition = none`, carrying a `reason_code` column, verdict `not_assessable`
  (`studies/N0265/meta.yaml:75`).

Only **17** papers have an A/B pair, which the manuscript's own next paragraph (line 106) concedes: "over the
17 papers with a representative comparison". The abstract and Results use 19 for the same set.

**What would fix it.** Compute `n_reanalysed` from the papers with an A/B pair in `performance.tsv`, and report
the ledger papers with a metrics file but no corrected run separately ("two further papers were taken up and
stopped, for reasons in S9").

## 9. Reproduction fidelity is reported as degree of reproduction, and nine of seventeen papers have no A0 condition

**What the manuscript says.** Results, lines 89–91: "Of those, 4 reproduce the published analysis from the
authors' own code, 5 from the text alone and 7 only in part, which is recorded per paper in Supplementary
Table S5." Methods, line 256: "A0 reproduces the authors' analysis as closely as their code, environment and
split allow."

**What the evidence shows.** The three numbers are `summary.json:reproduction.by_fidelity` = F1 4, F2 5, F3 7,
i.e. the plan's §7 **fidelity** codes, which describe *how* a reproduction was attempted, not how well it
succeeded: F3 is "F2 だが未記載の設定に仮定を置いた" — reimplemented from the text with assumptions for
unstated settings. Rendering F3 as "only in part" misdescribes seven papers. Three further papers have
`unrecorded` fidelity and are silently dropped, so 4+5+7 = 16 of the 19 the sentence appears to partition.

The plan's actual reproduction verdict (reproduced / partial / not_reproduced / no_published_value) is a
separate axis and is recorded in the meta files: `reproduced` for N0006, N0028, N0031, N0051, N0068, N0239,
N0252, P0417; `partial` for N0034 and P0503; absent for the rest, including N0004 and N0209 which carry
neither a fidelity code nor a verdict.

Separately, **nine of the seventeen primaries have no `A0` condition in their metrics file at all** — N0004,
N0028, N0051, N0209, N0252, P0503, P0783, P0798, S002 — so for over half the set the "reproduce first, then
correct" design that `docs/amendments.md:5–17` names as the manuscript's whole contribution was not executed
on the primary comparison. `manuscript/supplementary/S5_published_vs_reproduced.tsv` nonetheless prints
condition **A** in a column headed `reproduced_leaky` next to the published value, which is exactly the P-minus-B
conflation the Methods forbid at line 265.

**What would fix it.** Report the fidelity codes as fidelity ("4 were rebuilt from the authors' own code, 5
reimplemented from the text, 7 reimplemented with documented assumptions, 3 unrecorded"), report the
reproduction verdict separately and state how many primaries have no A0, and rename S5's column.

## 10. "B fits every step that learns from data" is contradicted by the study records

**What the manuscript says.** Methods, lines 259–260: "B fits every step that learns from data inside the
training part of each outer fold and applies the fixed result to the held-out samples."

**What the evidence shows.** Three of the seventeen primaries correct only part of the pipeline, and in each
case the study's own file says so:

* **P0783** — `studies/P0783/notes.md:86–88`: "The released matrices are **already imputed and already scaled
  to 0-1**, both over the whole cohort, so those two whole-dataset steps cannot be moved inside a fold with the
  public data (`RAW_MISSING`, scoped to them). They are a second, smaller leak than the one measured here."
  Both arms carry those two leaks.
* **P0503** — `docs/amendments.md:43–46`: "The fully nested condition — feature selection *and* hyperparameter
  search both inside every outer training fold — was not run... The two paths are therefore reported
  separately: A versus B for the selection path at the published hyperparameters, and A_tune versus C_tuning
  for the tuning path." The primary row is the selection path only; L6 stays as published in B.
* **P0417** — finding 1 above: no step is relocated.

The abstract's new "one documented exception" clause covers only the inner-cross-validation point, not these.

**What would fix it.** Qualify the Methods sentence ("B confines every fitted step whose pre-step input is
public; where a deposited matrix had already been transformed over the whole cohort, that step is left
identical in both arms and recorded as a residual leak") and mark the affected papers in the Figure 2 panel or
in S6.

## 11. The Discussion asserts two things the Results says are not yet supported

**What the manuscript says.** Results, lines 119–124: "The largest single-step effects we have measured come
from batch correction and from scaling or normalisation fitted across the whole cohort, rather than from
supervised feature selection ... **but each of those cells rests on one or two papers, as Figure 3d shows, and
the comparison between step families is not yet supported.**" Then Discussion, lines 191–193: "the steps most
often treated as harmless housekeeping — normalisation, harmonisation, filtering — **carry effects comparable
with or larger than supervised selection**, so confining only the selection step is not enough."

Likewise Results, lines 176–178: "that adjudication is not complete for the papers rebuilt so far and Figure
5d is empty until it is" against Discussion, lines 194–195: "**we classify each paper's conclusion separately
from its number**".

**What the evidence shows.** Both contradictions are in both editions (Japanese lines 45 and 73–75 carry the
same pair). The step-family comparison additionally rests on a pooled statistic — see finding 12. The
conclusion verdicts do exist in the meta files but were never aggregated: `studies.tsv` has no
`conclusion_verdict` column, so `fig_rankings.py:83` falls to its else branch and draws
"d The original conclusion (not yet adjudicated)". Where verdicts were written by hand they are not reassuring
and are nowhere reported: `Reversed` for P0417 multi-omics (`studies/P0417/meta.yaml:167`), `attenuated` for
N0028, `Inconclusive` for N0034 and N0051, `Maintained` for N0006, N0031, N0068, N0252, S002, S003.

**What would fix it.** Bring the Discussion down to the hedge the Results already carries, and either
aggregate `conclusion` from the meta files into `studies.tsv` and report the tally, or say plainly in the
Discussion that the conclusion-level verdict is not yet reported.

## 12. Three pooled statistics average across metric families

**What the manuscript says.** Results, line 101 and Methods, line 286: "Metrics are never averaged across
families"; "only the counts of papers whose result dropped, held or improved are pooled". The plan §10 allows
exactly one pooled statistic — the cross-cutting share of papers, by the §8 band.

**What the evidence shows.** The share counts themselves are compliant: `analyse.py` builds `scale` as the raw
delta for bounded families and the relative delta for the `error` family, matching §8, and that is the only
place the manuscript pools. But three other pooled quantities exist:

* **`summary.json:by_leak_class`** — a median of `scale` over all families per leakage class (L1 n=7 median
  0.00245, L2 n=11 median 0.0049, L5 n=5 median 0.01503, and so on). These mix AUROC, accuracy-type, C-index
  and relative-error differences in one median. They are a deposited table, and the abstract's claim that the
  effect's "size is a property of the individual analysis rather than of the leakage path alone" is the kind
  of statement they would have to support.
* **`summary.json:cluster_bootstrap_median_all`** — the same pooled median, bootstrapped.
* **Figure 3 panels (b) and (c)** — `fig_steps.py` takes `np.median(v)` over
  `c.groupby("uses_labels")` and `c.pivot_table(index="family", columns="model_short", values="points",
  aggfunc="median")` with no metric-family split, after filtering to four families. Panel (a) does split by
  family and its comment says so, so the violation in (b) and (c) is inconsistent with the figure's own legend
  ("the median is taken within a family, never across families").

Two further points on Figure 3. Its source is the `K_*` conditions (`fig_steps.py:24`:
`a.kind == "one step leaking"`), while the plan §10 makes the `C_*` conditions primary for the per-step
analysis ("前処理別は C 条件（当該工程だけ修正）を主とし"), and the legend calls the K condition
"the contribution of each leaking step **on its own**", which is what `A − C_i` measures, not `K_i − B`. And
each point in the panel is a (condition, metric) row, so a study reporting twelve metrics contributes twelve
points while N0209 and N0252 contribute ten each — the `n` annotation is `study_id.nunique()`, which hides this.

**What would fix it.** Split panels (b) and (c) by metric family or drop the medians from them; remove
`by_leak_class` and `cluster_bootstrap_median_all` or recompute them per family; switch Figure 3 to the `C_*`
conditions, or keep `K_*` and relabel the legend; de-duplicate to one metric per study in the per-step figure.

## 13. Figure 2b mixes 0–1 and percentage-point scales on one axis

**What the evidence shows.** `common.py:pp(delta, family)` multiplies by 100 **only** when
`family == "accuracy"`. `fig_overall.py` panel (b) plots `[pp(x, fam) for x in ...]` for every family on a
single shared x axis labelled "difference (positive = correction lowers the estimate)" with no unit. The
AUROC, C-index and error points are therefore drawn at 1/100 of the scale of the accuracy points — N0028's
19.6-point AUROC drop appears at 0.196 beside P0798's 18.97. The text that cites this panel (Results, lines
101–104) quotes both families in points.

**What would fix it.** Multiply every bounded family by 100 in `pp`, or give panel (b) one row of axes per
family.

## 14. The repetition count falls below the plan's floor in three studies with no amendment

**What the evidence shows.** Plan §6 requires 20 repetitions for k-fold and holdout schemes, reducible to 5
with a record. `primary.tsv:n_seeds` gives: **P0417 = 1** (the paper's scheme is 5-fold repeated five times
per cohort), **N0209 = 2** (holdout 70/30), **P0783 = 3** (stratified 10-fold). N0034, P1287 and P1291 at 1
are deterministic LOOCV and compliant. P0503's reduction to 5 is recorded (`docs/amendments.md:36–50`);
P0783's is recorded in `studies/P0783/notes.md:94` but not in `amendments.md`; P0417's and N0209's are
recorded nowhere. The manuscript gives no repetition counts anywhere.

**What would fix it.** Add the three to `docs/amendments.md` with dates and reasons, and put the repetition
count per paper in S6.

## 15. Every sensitivity analysis the plan requires is missing from the manuscript

**What the evidence shows.** Plan §10 lists six: a cluster bootstrap over shared public datasets, E3 excluded,
`not_reproduced` excluded, F3 excluded, holdout excluded, and the 1-pp / 5-pp thresholds. Only the thresholds
appear (Results, lines 109–110). None of the exclusion-based analyses is reported, although each would bite:
seven of nineteen are F3, N0004 is E3 (`studies.tsv`), and at least six primaries are holdout rather than
cross-validation (N0031, N0051, N0068, N0209, N0252, S002 — `studies.tsv:cv`, and the plan §3 explicitly
requires `cv_type=holdout` papers to be reported with a sensitivity analysis that excludes them). The Methods
also promise at line 246 that "Papers settled only by code are counted separately throughout" — no such count
appears anywhere in the manuscript.

The cluster bootstrap is computed, but `cluster_boot(D, "dataset")` keys on the exact dataset string, so
N0051 ("TCGA-LIHC (n=344)") and P0417 ("multiomics:aggregate", whose 20 cohorts include LIHC) are treated as
independent clusters despite drawing on the same archive.

**What would fix it.** Either report the sensitivity analyses (a short table of the median and the share at
2 pp under each exclusion) or state in the Limitations that at this size they are not yet informative — but do
not leave the plan's requirements silently unmet while the Methods claim the holdout papers are distinguished.

## 16. "The per-sample held-out predictions for every condition accompany this report" is not true

**What the manuscript says.** Data and code availability, lines 297–298.

**What the evidence shows.** `results/predictions/` contains no A or B predictions for **P0417** (A0 only, in
all three of its files), none for **N0239** (A0 only) or **N0265** (no file), and `P0503_spatial.tsv.gz`
carries only `A_state`/`B_state` while the spatial conditions in `P0503_metrics.tsv` have no seeds recorded.
Elsewhere the claim holds: for every other study the A and B prediction sets match exactly, which is the next
finding.

**What would fix it.** Say "for every condition of every paper with a corrected run, except P0417, whose
comparison is at the cohort level" — or deposit the P0417 per-patient predictions from the released
`res<i>.Rda` files the notes describe.

## 17. The fairness condition does hold everywhere else — this is worth stating in the paper

**What the evidence shows.** For all fifteen remaining studies with an A/B pair, recomputed from
`results/predictions/*.tsv.gz` at the level of (seed, fold): the set of (seed, fold) keys is identical between
A and B, the held-out sample list within every single fold is identical, and the total and unique sample
counts match (N0004 107 samples × 20 seeds; N0006 234 × 20; N0028 151 × 20; N0031 308 × 20; N0034 14 × 1;
N0051 344 × 20; N0068 910 × 20; N0209 475 × 2; N0252 227 × 20; P0503 3141 × 5; P0783 6181 × 3; P0798 1614 × 20;
P0849 760/936/67256; P1287 49; P1291 19; S002 961/935/285/1515 × 20). The seed sets are equal in every case.

Two qualifications. **N0031's primary comparison cannot move by construction** —
`studies/N0031/meta.yaml:primary.note` says so: "No resampling is applied there, so the L5 path does not touch
the primary value and condition A equals condition B exactly". Its delta of exactly 0 nonetheless counts as one
of the eleven "unchanged" papers at the 2-pp band, so one of the seventeen denominators is a tautology; the
leak-affected variants (`balanced`, `upsampled`) are in `performance.tsv` but not in the primary set. And
**S002's primary dataset choice** (unfiltered `all_TLE_HS_vs_HC`, −4.22 pp, over `all_TLE_HS_vs_HC_sitefilter`,
−3.83 pp) matches the paper's own 336 + 336 cohort and the amendment's statement that the filter "moves the
Delta by 0.4 pp" — I recompute 0.39 pp. That choice checks out.

**What would fix it.** Add one sentence to the Results recording the check, since it is the manuscript's
central methodological claim and it is true; and flag N0031 in Figure 2c as a comparison that is zero by
construction.

## 18. Citations: six of seven verify; two problems

Every cited DOI resolves through Crossref and the authors, year, venue, volume, issue and pages match the bib:
@ambroise2002 (PNAS 99(10):6562–6566), @varma2006 (BMC Bioinformatics 7:91), @kriegeskorte2009 (Nat Neurosci
12(5):535–540), @moscovich2022 (JRSS-B 84(4):1474–1502), @kapoor2023 (Patterns 4(9):100804),
@garciahidalgo2026 (European Radiology, advance online, PMID 42844394). Two problems:

**(a) @ambroise2002 — the sentence does not say what the work showed.** Background, lines 48–50: "Ambroise and
McLachlan showed that selecting genes on all samples before cross-validation made **a classifier of noise look
almost perfect**". The paper's abstract (Europe PMC, PMID 11983868) describes something else: "Using **two
published data sets**, we demonstrate that when correction is made for the selection bias, the cross-validated
error is **no longer zero** for a subset of only a few genes." The demonstration is on real colon and
leukaemia data, and the result is that an apparently zero error becomes non-zero — not that noise looks
perfect. The noise/permuted-label demonstration is the one usually attributed to Simon, Radmacher, Dobbin &
McShane 2003, which is in the bib as `@simon2003` and is not cited in the body. *Fix:* reword to "showed that
the near-zero cross-validated error of small gene subsets disappears when the selection is made external to
the cross-validation", or cite @simon2003 for the noise claim.

**(b) @asiaee2026 — wrong given name, and the work is understated.** Crossref gives the authors as **Amir**
Asiaee, **Jared** Strauch, **Leila** Azinfar, **Samhita** Pal, Heather H. Pua, James P. Long, Kevin R.
Coombes; the bib has "Asiaee, Amin" and initials for the middle authors, with a note saying the given names
"were not independently verified" — they are available from Crossref. More seriously, Background lines 63–64
say the study "inspected the code of thirty-two drug-response methods and found leakage in most of them.
Neither rebuilt the original analyses from the original deposited data to ask what the published claims
become", and `docs/amendments.md:12` calls it "32 drug-response methods by code inspection **without
re-measuring performance**". The abstract re-measures performance directly: "Across 265 drugs and 1,462 cancer
cell lines, leakage-free CV raises mean squared error by 16.6% on average, with near-zero feature overlap
between leaked and corrected pipelines (mean Jaccard 0.18...)". The audit count and 72 % figure are accurate;
the characterisation of the study's scope is not, and it is load-bearing for the novelty claim. *Fix:* correct
the given names, correct the amendment, and narrow the novelty sentence to what is actually unique — that
neither study reproduces each paper's own published value first.

@garciahidalgo2026's content check passes: the abstract confirms 50 radMLBench datasets, "paired
global-versus-nested comparison", and "SMOTE leakage inflated AUC by a pooled 0.09 (95% CI 0.07, 0.11),
exceeding 0.05 in 64%", which supports "inflated the area under the ROC curve substantially".

## 19. Over-generalisation and claims the design cannot support

The purposive-set paragraph (lines 91–93), the Limitations section, the Figure 4 paragraph and the admission
that Figure 5d is empty are all honest and should be kept. The following go further than the evidence:

* **Abstract, lines 28–29:** "its size is a property of the individual analysis rather than of the leakage
  path alone." This is a claim about where variance lives, and the only quantity that bears on it is
  `by_leak_class`, which pools metric families (finding 12), has n between 1 and 11 per class, and has
  intervals that overlap each other and zero. *Fix:* "the size varied more within than between the leakage
  paths we could measure, on 17 papers" — or drop.
* **Results, line 170:** "Rankings move more than the headline numbers do." Two different units (finding 4).
* **Results, lines 173–175:** "A method can therefore lose its place in a benchmark without the published
  accuracy of any single method changing much, which is the part of this result that bears on how benchmarks
  are read." "Therefore" generalises from four papers, six of whose forty-two comparisons are scored in the
  wrong direction. *Fix:* name the papers and drop "therefore".
* **Discussion, lines 184–186:** "in a few cases the corrected estimate is higher than the leaky one, which is
  what should be expected when a step fitted on the whole dataset dilutes a training-set-specific advantage
  rather than manufacturing one." A mechanism is asserted for the improvements as a class. The one improvement
  the paper works through (S002) is explained differently in the Results — the site confound — and the other
  (N0252) is not diagnosed at all. *Fix:* present the mechanism as a hypothesis, or restrict it to the case
  where it was checked.
* **Discussion, lines 191–193 and 195:** see finding 11.
* **Abstract, line 12:** "are often fitted on an entire dataset before cross-validation". A prevalence claim
  about the literature, uncited in the abstract, which the Methods (lines 231–233) and Limitations (lines
  199–200) both disclaim any ability to estimate. *Fix:* cite @kapoor2023 and the field reviews here, or
  soften to "are fitted on an entire dataset before cross-validation in the analyses audited here".
* **Results, lines 77–83:** "Access was not the main obstacle. The largest single group, 70 papers, were
  method, tool or benchmark papers rather than applied analyses." Reading the 72 `OTHER` notes in
  `literature/triage_*.tsv`, roughly 45 are method / benchmark / leakage-study papers, about 14 are out of
  scope by subject rather than by design (autonomous-vehicle crash severity N0009, Urdu speech emotion N0010,
  spot welding N0019, Android malware N0067, learning analytics N0055), 4 are reviews, and the rest are
  miscellaneous. Describing all 70 as method/tool/benchmark papers is not accurate. Also, 237 reason codes
  cover 238 non-eligible papers, so one has none. *Fix:* split `OTHER` into "not a life-science prediction
  task", "methodological study of leakage itself" and "review", which the notes already support, and give the
  one paper with no code a reason.
* **Abstract, line 15:** "We searched the open full text of 18,509 papers". `literature/search_log.tsv` sums
  to 36,619 hits, 20,567 fetched and **16,052 not fetched** against the retrieval cap — 44 % of hits never
  entered the pipeline. This is disclosed in the Methods (lines 218–220) but not where the number is first
  used. *Fix:* "18,509 of 36,619 records, the remainder beyond the retrieval cap".
* **Results, line 89:** "across 10 fields". `fields_rebuilt = 10` is correct as computed, but the field labels
  are free text and two of them are the same field ("clinical" for N0031/N0068 and "clinical tabular data
  (diabetes classification)" for P0849), so the real count is nine, and nine of the nineteen are
  transcriptomics. The ledger's 18 distinct labels collapse to about 12 on the same reading. *Fix:* normalise
  the `field` vocabulary before counting, and give the modal field.
* **Methods, line 242:** the taxonomy is enumerated as L1–L6, but `studies.tsv` and
  `summary.json:by_leak_class` both carry **L7** (P0503), and the plan §13 refers to "L1–L7". *Fix:* define L7
  in the Methods or remove it from the tables.

## 20. The verification harness cannot detect a stale manuscript

**What the evidence shows.** `scripts/manuscript/check_numbers.py` states its own limit in its docstring:
"This script recomputes nothing: it checks that each value occurs in the English source, the Japanese source
and ... the built documents". It also skips any value shorter than two characters (`if key == "reasons" or not
v or len(v) < 2: continue`), so `auroc_n`, `accuracy_n`, `ablation_steps`, `rank_papers` and every single-digit
count are never checked at all, and a value like "0.0" passes if the string occurs anywhere in the document.

The consequence was visible during this review. At 02:23 UTC `manuscript/manuscript.md` claimed "0.6 points
over 5 papers (0.2 to 2.3)" for AUROC and "69 % stayed within two points", while `results/tables/summary.json`
of 02:19 gave 0.39 pp over 6 papers (−0.40 to 1.90) and 62.5 %. The manuscript had been composed against an
earlier table state and no check could tell. The abstract's "every number here is regenerated from the
deposited tables" is a strong claim and the harness does not enforce it — and one number, the "0.72" at line
160, is not in `numbers.json` at all. It is correct (`studies/S002/site_confound.json:site_only_accuracy_mean`
= 0.7241), but it is typed by hand, and the same file records that 3 of the 16 sites contain one class only,
which is part of why a site-identity rule reaches 0.72.

**What would fix it.** Have `check_numbers.py` recompute the family statistics, shares and counts from
`results/tables/` and compare them with `numbers.json`, rather than only grepping; drop the `len(v) < 2`
skip; make `scripts/refresh.sh` regenerate the tables, the numbers and both manuscripts in one transaction and
fail if the tables change under it; and add `site_only_accuracy` to the composed values.

## 21. English against Japanese: no divergence found

The two editions were compared token by token on the 02:38:50 build. The section structure is identical
(18 headings each, in the same order), every inserted number is identical, and the hedging matches sentence for
sentence — including the Figure 3 hedge ("工程の族どうしの比較を支持できる段階にはない"), the Figure 4
provisional-estimates paragraph, the empty Figure 5d, the structural tensor case, the S002 reverse case with
its 0.72, and the purposive-set caveat. The numeric tokens differ only where English spells a number as a word
(fifty / thirty-two / twenty / two points) and Japanese uses digits, and in hyphenated year ranges.

Two trivial asymmetries: the Japanese abstract's "改善した論文が 12%" omits the band that the English keeps
("improve by more [than two points]"), and the English abstract omits the "(29 %)" that the Japanese Results
carries for the winner change — the English Results carries it. Neither edition claims more than the other.
Every error above is present in both; nothing needs correcting in one edition alone.

---

## Summary of what must change before this is submittable

1. Remove P0417 from the pooled counts or disclose that one member of the set differs in samples, not fit
   scope (finding 1).
2. Replace "936 single-step conditions" with the real count, 39 (finding 2).
3. Fix the abstract's "largest single change" (finding 3).
4. Rebuild the ranking statistic on one comparison per paper, oriented by metric direction, without
   `mean_rank` and without ties counted as reversals (finding 4).
5. Make the primary-target rule fail loudly instead of falling back alphabetically, and reconcile N0006,
   N0209 and P0783 (finding 5).
6. Move the Matthews coefficient out of the accuracy family (finding 6).
7. Give P1221 a `meta.yaml` or a recorded reason code (finding 7).
8. Report 17, not 19, as the number of papers rebuilt end to end (finding 8).
9. Stop reporting fidelity codes as degrees of reproduction; disclose that nine primaries have no A0
   (finding 9).
10. Qualify "B fits every step" (finding 10) and bring the Discussion down to the Results' own hedges
    (finding 11).
11. Split or remove the three cross-family pooled statistics (finding 12) and fix the Figure 2b unit mismatch
    (finding 13).
12. Record the three sub-floor repetition counts in `amendments.md` (finding 14) and either run or explicitly
    defer the plan's sensitivity analyses (finding 15).
13. Correct the two citation problems (finding 18) and the over-general sentences listed in finding 19.
14. Make `check_numbers.py` recompute rather than grep (finding 20).
