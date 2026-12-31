# Verifier review 02 — the RBA4 manuscript against its evidence, second pass

**Date: 2026-12-31.** Adversarial verification. Nothing in the manuscript, the templates, the tables or any
study file was edited by this review, and git was not run.

## Snapshot and method

Everything below was recomputed from the state of **07:22 UTC**: `manuscript/manuscript.md` and
`manuscript/manuscript_jp.md` (both written 07:22:55), `manuscript/numbers.json` (07:22:55),
`results/tables/*` (07:22) and `results/tables/summary.json` (07:22:23). Recomputation was done with
independent scripts over `results/tables/`, `results/reproduction/`, `results/predictions/`, `studies/*/`,
`literature/triage_*.tsv` and the de-tagged full text under `/data/rba4/raw/fulltext/`, not by rerunning
`compose.py`, `aggregate.py` or `analyse.py`.

**The repository moved under the review.** `results/reproduction/N0070_metrics.tsv` appeared at 07:38:28 —
after the tables and both manuscripts were written — carrying a complete A/B pair plus three C/K step pairs
for `GSE25628+GSE51981_eutopic`. `studies/N0070/meta.yaml` has a filled-in `primary` block. So a **39th**
rebuilt paper is about to enter the ledger, and every count in this report and in the manuscript will move
when the tables are next regenerated. N0070 is correctly recorded as `has_results=False` in the 07:22
tables; this is a timing note, not a finding.

Prior-pass fixes confirmed: P1221 now has a study file and is in the tables (01/7); the Matthews coefficient
is its own metric family (01/6); Figure 2b splits by metric family and scales every bounded family by 100
(01/13); every excluded triage paper now carries a reason code (01/19); the Ambroise and Asiaee citation
problems are repaired (01/18); P0417 is held out of the pooled statistics with a stated reason (01/1); the
plan's sensitivity analyses are computed (01/15, but see F25).

---

# Findings, most serious first

## F1. The Japanese edition has no "What this result is not" section at all

**Where.** `manuscript/templates/body_ja.md` and `manuscript/manuscript_jp.md`: the headings run
`## 考察` (112) → `### 限界` (120). The English edition carries `### What this result is not`
(`manuscript.md:370–401`) between them.

**What is missing.** The whole four-part argument that the report is not a licence — nobody can tell in
advance which case they are in; conclusions move further than numbers; the features change even when the
number does not; the correct order is not a trade-off — and the closing paragraph, "The take-home message is
therefore the plain one: fit every step that learns from data inside the training part of each fold, and say
in the Methods where it was fitted."

**And the Japanese abstract drops the same argument.** English abstract (line 29–32): "…rather than of the
leakage path alone — **which is the reason it cannot be anticipated, and why the finding that most numbers
moved little is not an argument for leaving the steps outside the folds. What moves is more often a
conclusion than a number.** This is an interim report…" Japanese abstract (`manuscript_jp.md:11`):
「…その大きさはリーケージの経路そのものよりも個々の解析の性質によって決まる。本稿は中間報告であり…」 — both
clauses are absent.

A Japanese reader therefore gets the medians, the "most numbers barely moved" distribution and the
Discussion's "the correction is not a uniform tax on published performance", with no counterweight anywhere.
This is the one finding that bears directly on the paper's stated purpose. **Serious: wrong (by omission),
and it inverts the intended take-home message in one of the two editions.**

## F2. The English and Japanese Discussions make opposite claims about the central per-step result, and the English one contradicts its own Results

**English Results, lines 135–136:** "the largest single-step effect comes from batch correction
(41.5 points, over 8 papers), followed by supervised selection (20.1 points)."

**English Discussion, line 362:** "Second, **supervised selection does carry the largest single-step effect
we have measured**, which is what the methodological literature would predict…"

**Japanese Discussion, line 118:** 「第二に、これまでに測定した範囲で単一工程として最大の効果を示したのは、
**教師あり選択ではなく**、無害な下ごしらえとして扱われがちな工程——正規化、ハーモナイゼーション、
フィルタリング——であった。」

Recomputed from `results/tables/ablation.tsv` exactly as `compose.py` does (K conditions at each paper's own
primary dataset and metric, bounded families):

| step family | median pts | max pts | papers |
|---|---|---|---|
| batch correction | −0.25 | **41.46** | 8 |
| supervised selection | 0.77 | 20.13 | 15 |
| resampling | 1.16 | 18.82 | 5 |
| model selection | 1.56 | 15.16 | 4 |
| scaling | 0.00 | 4.23 | 13 |

The Japanese Discussion agrees with the Results; the English Discussion asserts the opposite. The Japanese
Discussion also says the family comparison 「いずれも 1 報ないし 2 報に依拠しており」 (one or two papers each)
where the Results gives 8 papers for batch correction and 25 for the inputs-only group. **Serious: wrong, in
both editions, in opposite directions.**

## F3. The two largest "steps fitted on the inputs alone" are the two steps the manuscript says were handed the labels

**What the manuscript says.** Results, lines 137–144: "Steps fitted on the inputs alone — scaling,
normalisation, filtering, harmonisation, imputation, decomposition — have a median effect of 0.00 points
over 25 papers: in the typical analysis they cost nothing at all. … **the largest single inputs-only effect
we have measured is 41.5 points, from harmonisation in a cohort where the batches themselves carried the
outcome.**"

**What the evidence shows.** `compose.py` builds the `sees` split as
`np.where(k.fam.isin({"supervised selection", "model selection"}), "labels", …)`, so every batch correction
is "inputs". The "inputs only" group, sorted:

| rank | study | condition | pts |
|---|---|---|---|
| 1 | **N0203** | K_sva | **41.46** |
| 2 | **N0061** | K_combat | **15.83** |
| 3 | N0272 | K_qnorm | 4.23 |

Those top two are the exact pair the manuscript describes three sections later (lines 201–211) as corrections
"handed the outcome as a covariate of its own design matrix, so the correction was told, for every sample
including the held-out ones, which class it belonged to", and `studies/N0203/notes.md:30` classifies that
step as "**L2 with an L1 component**" because "the design matrix carries every sample's own class label".

Consequences:

* "the largest single inputs-only effect we have measured is 41.5 points" is **not true**. With the two
  label-aware corrections removed the largest inputs-only effect is **4.2 points**.
* "from harmonisation in a cohort where the batches themselves carried the outcome" misdescribes the
  mechanism the manuscript itself gives for that paper: the step was *told* the outcome, not confounded with
  it.
* This is the sentence that stops the 0.00-point median being read as a licence ("The medians are not the
  whole story and should not be read as a licence either"). The anti-licence clause currently rests on a
  misclassified step, and the honest version of the number is ten times smaller — which makes this a finding
  the authors will not like in either direction. The fix is to move label-aware batch corrections into the
  "uses the labels" group and restate both the median and the maximum.
* The same misclassification feeds Figure 3b.

**Serious: wrong, and load-bearing for the paper's central per-step claim.**

## F4. "the largest change in either family 19.6 points" names the smaller of the two maxima

**Abstract, line 23** (and `manuscript_jp.md:11`: 「いずれかの族での最大の変化は 19.6 ポイントであった」).
The template hardcodes `{{auroc_max_drop}}` (`body_en.md:23`).

Recomputed from `primary.tsv`: accuracy n=14, max drop **34.45 pp** (N0203); AUROC n=13, max drop 19.56 pp
(N0028). The Results prints both correctly two paragraphs later ("largest 34.5 … largest 19.6",
lines 117–119), so the abstract contradicts the Results. This is prior finding 01/3 recurring in a stronger
form: the earlier version said "the largest single change", the current one says "in either family", which
makes it unambiguously false. **Serious: wrong, both editions.**

## F5. "bounds them … at 1.9 points of F1. Repeating that over five folds and three seeds gives 15.8 points: the authors' own bound was accurate."

**Where.** Results, lines 186–191, and `manuscript_jp.md:59`.

**What the evidence shows.** The paper described is **P0085** (abstract advertises "leak-free
cross-validation"; four fitted steps outside the folds — `C_combat`, `C_impute`, `C_shap`, `C_vartop`;
stratified 5-fold, 3 seeds). The quotation is verbatim (see C7). `studies/P0085/notes.md:18–20`: "re-deriving
ComBat, SHAP and the hyperparameters from fold 2's training partition alone gave F1-macro 0.707 against
0.726, **ΔF1 = −0.019** (Table 3). This audit puts the same quantity at **1.86 pp** over all five folds and
three seeds." P0085's primary delta in `primary.tsv` is 0.018613 → **1.9 points**.

The template substitutes `{{design_small_bound}}`, which `compose.py:165` sets to `pp(g["delta"])` for
**N0061** — a different paper, a different metric, 15.8 accuracy points. As printed the sentence says the
authors bounded the effect at 1.9, the audit measured 15.8, and the bound was accurate. The correct number is
1.9, and only with 1.9 does the sentence make sense. **Serious: wrong, both editions; a templating error, and
the only number in the paper that is self-refuting on its face.**

## F6. The verdict breakdown sums to 38 against a stated denominator of 37

**Results, lines 319–320:** "**37 of the 37 papers** with a representative comparison have been adjudicated
so far: 20 Maintained, 8 Inconclusive, 5 Attenuated, 4 Reversed, 1 Not assessable."

20 + 8 + 5 + 4 + 1 = **38**. `compose.py:195` builds `verdict_breakdown` from
`studies.tsv[has_results == True]`, which is 38 papers and includes **P0417** — the paper the same Results
section (line 101) says is "kept out of every pooled statistic". `summary.json:conclusion_audit` gives
`n_checked` and `n_recorded` as 37, so the audit and the breakdown have different denominators. Over the 37
in-summary papers the counts are 20 / 8 / 5 / **3** / 1.

The narrative compounds it: of the "Two reversals … worth stating in full" (lines 331–342), the second is
P0417, i.e. the held-out paper, whose leak is a cohort exclusion rather than a fit-scope problem and whose
`stopping.reason_codes` include `LEAK_ABSENT`. **Serious: wrong (a denominator the brief specifically warned
about).**

## F7. "that path is worth 0.3 points" attributes one paper's maximum to a different paper

**Results, lines 182–184:** "A third states verbatim that it min-max normalised the training and test sets
jointly; **that path is worth 0.3 points**, while the surrogate variable analysis it does not flag is worth
51.6."

The template uses `{{named_said_max}}` for the individual value. `compose.py:147` sets it to
`max(abs(x[1]) for x in nm)` — the maximum across the three named papers, which is **P0783's `C_relief`
(−0.284 pp)**, not N0203's min-max step. `ablation.tsv` gives N0203 `C_minmax` `delta_from_A` = **0.000665**,
i.e. **0.1 points**. The sentence misstates the value by a factor of four and attributes it to the wrong
paper. (`named_other_max` 51.6 = N0203 `C_sva` 0.515615 is correct.) **Wrong.**

## F8. "That single step accounts for 51.6 points of it", where "it" is 34.5 points

**Results, lines 205–208.** `primary.tsv` N0203: A 0.922591, B 0.578073, delta 0.344518 → 34.5 points.
`ablation.tsv` N0203 `C_sva`: value **0.406977**, `delta_from_A` 0.515615 → 51.6 points. Correcting SVA alone
lands **below B**: a single-step correction that overshoots the joint correction by 17 points. "Accounts for
51.6 points of it" is arithmetically impossible for a 34.5-point difference, and it contradicts the
manuscript's own rule that "the single-step conditions are reported alongside the joint difference and never
summed" (line 147). The honest statement is that correcting that step alone costs more than correcting
everything, which is a stronger and more interesting result. Same sentence in Japanese (line 65:
「この一工程だけでそのうち 51.6 ポイントを占め」). **Wrong.**

## F9. The search funnel attributes a 44 % retrieval shortfall to deduplication

**Results, lines 81–82:** "Twelve full-text queries over six publication periods returned 36,619 records,
18,509 **after merging on identifier and normalised title and removing reviews, editorials, letters,
comments, errata and retractions**."

`literature/search_log.tsv` sums to hits **36,619**, fetched **20,567**, not_fetched **16,052**.
`literature/search_results.tsv` has 18,509 rows. So 16,052 records (44 % of hits) were never retrieved at
all, against the retrieval cap, and only 20,567 ever entered the merge; the merge and type filter account
for the drop from 20,567 to 18,509. The Methods disclose the cap (lines 424–426) but the Results sentence as
written is wrong about what removed 18,110 records. Prior finding 01/19 raised this against the abstract;
it is now a factual error in the Results. **Wrong.**

## F10. "The largest single group, 92 papers, were method, tool or benchmark papers", and "Access was not the main obstacle"

**Results, lines 85–91.** The reason-code counts all reproduce (`OTHER` 92, `DATA_REQUEST` 73,
`NO_CV_METRIC` 61, `LEAK_ABSENT` 51, `DATA_NONPUBLIC` 36; 338 excluded papers, all now coded). Two problems
with the prose:

* Reading the 92 `OTHER` notes in `literature/triage_*.tsv`: **20** are explicitly recorded as not
  life-science studies (N0009 crash severity, N0010 Urdu speech emotion, N0019 spot welding, N0055 learning
  analytics, N0067 and N0243 Android malware, N0095 and N0332 injection moulding, N0103 credit scoring,
  N0114 food composition, N0117 IoT intrusion, N0149 Twitter misinformation, N0225 UCI/Spambase, N0237 lemon
  juice, N0240 air pollution, N0283 hyperspectral remote sensing, N0299 rolling bearings, N0314 bankruptcy,
  N0320 composite rotors, N0383 civil unrest), and **6** are reviews or tutorials (N0048, N0087, N0154,
  N0160, N0227, N0256). At least 26 of the 92 are therefore not method/tool/benchmark papers. This is prior
  finding 01/19 unfixed, at a larger n. The notes already support the three-way split the fix needs.
* "Access was not the main obstacle" is only true if the access codes are not aggregated:
  `DATA_REQUEST` 73 + `DATA_NONPUBLIC` 36 + `DATA_LINK_DEAD` 4 = **113 > 92**. The sentence sets the single
  largest code against two of the three access codes separately.

**Wrong (the first); unsupported (the second).**

## F11. "61 reported no out-of-sample estimate at all, because every performance figure was computed on the same samples used to select the features"

**Results, lines 87–88.** The count is right (`NO_CV_METRIC` 61) but the causal gloss is not. Reading the 61
notes, roughly half fit that description (N0022, N0030, N0038, N0058, N0207, N0249, N0277, N0430, N0435 …),
while many have no predictive task at all for unrelated reasons: N0007 (CV is a stability check on gene
programs), N0021 (imputation methodology, "cross-valid" does not occur in the text), N0255 and N0327
(genetic association, no classifier), N0260 (genomic offset), N0343 (a biological cross-check, not a
resampling scheme), N0384 (no predictor at all), N0385 (a study protocol with no results), N0391 and N0393
(colloquial uses of "cross-validation"), N0427 (a STAR Protocols tutorial that teaches the correct order).
One reason code is being given one cause it does not have for all 61 papers. **Imprecise.**

## F12. "with eighteen non-constant binary symptoms the table cannot hold more"

**Results, lines 161–163:** "One paper's 5,434 rows contain **453 distinct predictor patterns and 466
distinct records**: with eighteen non-constant binary symptoms **the table cannot hold more**…"

`studies/N0150/notes.md:121–123`: "with twenty binary predictors, of which two are constant, the table **can
hold at most 2^18 patterns and it holds 453**". 2^18 = 262,144. The manuscript asserts a combinatorial
ceiling of 453 that does not exist; the real point is that only 453 of 262,144 possible patterns occur. The
other figures in that paragraph check out (5,434 / 453 / 466 verbatim from the notes; 5,434 ÷ 453 ≈ 12;
published 0.9884 → "98 per cent"; all three leaking steps in `ablation.tsv` are worth < 0.03 pp).
**Wrong (one clause).**

## F13. "median 0.67 over 11 papers" is a median over 12 measurements in 10 papers

**Results, line 244.** `results/tables/selection_stability.tsv` has 12 rows. `compose.py:120` computes
`stab_n` as `sb.study_id.str.replace("_state", "").nunique()`, which strips only the `_state` suffix, so
**N0234_cox** and **N0234_de** are counted as two papers. The distinct papers are N0004, N0011, N0028,
N0150, N0187, N0205, N0234, P0503, P1287, P1291 = **10**. The range (0.12–0.968 → 0.97) and the median
(0.6725 → 0.67) are correct as a median over the 12 measurements, not over papers. **Wrong (count);
imprecise (unit).** The accompanying claim "the paper with the largest performance difference is not the one
with the least stable selection" is correct (N0028, delta 19.6 pp, Jaccard 0.39; least stable N0187 at 0.12,
delta 4.8 pp).

## F14. The per-step medians pool metric families, against the manuscript's own rule

**What the manuscript says.** Results, line 113: "metric families are never pooled." Methods, line 492:
"Metrics are never averaged across families … **only the counts of papers whose result dropped, held or
improved are pooled**." Plan §10 permits exactly that one pooled statistic.

**What the evidence shows.** `compose.py:228–254` filters to `BOUNDED = {accuracy, auroc, cindex, mcc,
correlation}` and then takes medians and maxima over all of them at once. So

* `sees_inputs_median` 0.00, `sees_labels_median` 0.81, `sees_resampling_median` 1.16 — the split the
  Results calls "The split that holds over the most papers" — are medians over five metric families mixed
  together;
* `step_top_max` 41.5 (an accuracy delta), `step_second_max` 20.1 (an AUROC delta) and the resampling
  maximum 18.8 (an MCC delta) are compared across three different families;
* `fig_steps.py` panel (a) splits by metric family and says so in the code; panels (b) and (c) still take
  `np.median` and a `pivot_table` median across families.

Prior finding 01/12, partly fixed in the figure, still live in the numbers the Results quotes. **Unsupported
/ inconsistent with the stated Methods.**

## F15. Those medians are medians over conditions, labelled with paper counts

Same recomputation: the "inputs only" group is **40 conditions in 25 papers**, "uses the labels" **23 in
17**, "resampling" **6 in 5**. A paper contributes once per step and (where a study writes several datasets
or models at its primary metric) more than once per step: N0034's `K_pergene` appears twice at 0.00 and
−7.14, N0006's `K_bin` twice. "a median effect of 0.00 points **over 25 papers**" attaches a paper
denominator to a condition-level median. **Imprecise** — exactly the "n papers versus n comparisons"
confusion the brief flags.

## F16. N0004's Inconclusive verdict rests on a clause the plan does not contain, and the manuscript's defence of it fails on that paper's own record

**What the manuscript says.** Results, lines 325–327: "One further verdict is flagged rather than
contradicted, because it rests on the clause about the width of the paired interval, which the aggregated
tables do not carry and which the rule applies before the clause on reversal; **that paper's own record gives
the interval**."

**What the evidence shows.** `summary.json:conclusion_audit.flagged` names N0004 (recorded Inconclusive,
implied Reversed). Plan §9's Inconclusive clause requires either `A0 not_reproduced` or a Delta 95 % interval
**wider than 20 pp that also contains 0**. N0004's reproduction verdict is `no_published_value`, not
`not_reproduced` (`studies/N0004/meta.yaml:99`), and its own record gives the Delta interval as
"+0.20 pp of AUROC **[0.00, +0.91]**" (`meta.yaml:per_step`) — a width of 0.91 pp, two orders of magnitude
inside the plan's threshold. The recorded `conclusion_basis` appeals instead to a different quantity: that
the *spread between methods* under B (0.9973–0.9993) lies inside each method's own interval. That is a
reasonable judgement but it is not in the plan, and the plan's order of application therefore gives
**Reversed** ("MSPJ is tied first under A and fourth of six under B", `meta.yaml:111`).

So the one flagged verdict is not covered by the clause the manuscript cites, and the paper's record does not
contain an interval that would cover it. Fixing it would move the breakdown to 7 Inconclusive / 4 Reversed
among the 37. **Unsupported.**

## F17. P0417's Reversed verdict departs from the plan's Reversed clause by its own record

Plan §9: "Reversed: 順位の主張で、A では提案手法が最良だが B では比較手法の平均が上回る."
`studies/P0417/meta.yaml:176–180`: "BlockForest still has the best mean and median rank with all 21 cohorts
(2.95 and 2.5), so **the ordering claim stands; only its statistical support does not**." The manuscript says
the same (lines 340–342: "The ranking survives; the evidence for it does not"). The verdict is recorded as
Reversed on a ground (loss of adjusted significance) the plan's clause does not provide, and that verdict is
one of the 4 in the headline breakdown. Either amend the plan with a dated reason or record the verdict the
plan gives. **Unsupported.**

## F18. The whole ranking result is one paper, and the manuscript understates how completely

**Results, lines 310–314:** "7 of 20 method pairs swap order when the leakage is corrected and the best
method changes for 1 of the 7; **12 of those pairs** come from N0004 alone, which is also the paper whose
winner changes."

`summary.json:rankings.per_paper`: N0004 contributes 12 pairs and **7 reversals**; N0006, N0011, N0034,
N0150, N0187 and P0085 contribute 8 pairs and **0 reversals between them**. So *every* reversal and the only
winner change is N0004's — a stronger and plainer statement than the one made, and the one a reader needs.
Two further points:

* "12 of those pairs" reads, immediately after "7 of 20 method pairs swap order", as 12 of the 7 swapped
  pairs, which is impossible. It means 12 of the 20. **Imprecise.**
* N0004 has `reproduction_verdict = no_published_value` (its per-method figures exist only as figure panels)
  and `A = 1.000000` AUROC. The sole support for "a method can lose its place in a benchmark while the
  published accuracy of every method in it moves very little" is a paper with no published number to compare
  and a saturated leaky arm. The hedges ("on a base too small to measure", "an observation and not yet an
  estimate") are honest and should stay; the sentence should name N0004 as the sole case.

**Unsupported as generalised; imprecise as written.**

## F19. The @mirghayed2026 number is used as reassurance that the cited authors explicitly withhold

**Background, lines 68–72:** "One rectal-cancer transcriptomic study states that its prior version contained
exactly this leakage and presents itself as a corrective reanalysis, **though it does not report the
uncorrected arm beside the corrected one**. Its corrected pooled out-of-fold area under the ROC curve is
0.987, **which is a reminder that removing leakage does not always lower a number much.**"

0.987 is verbatim in PMC13720817 (verified). But the manuscript concedes in the same sentence that the leaky
arm is not reported, so there is no before/after from which "does not always lower a number much" can be
read. And the cited paper says of that very number: "a pooled OOF AUC of 0.987 in a 46-patient cohort is
**biologically implausible** as a true generalisation estimate"; "Near-perfect GNB performance requires
cautious interpretation in this 46-patient cohort". The manuscript turns a number its own authors disclaim
into reassurance about leaky practice, in the Background, where the reader has no context to discount it.
**Unsupported, and it undercuts the take-home message — exactly the failure mode the brief names.**

## F20. "manufactures nothing when there is nothing to find (−0.000 on the null settings)"

**Results, lines 232–234.** `compose.py:179` computes `sim_null_pca` as the **median** of
`delta` over the null PCA cells. Recomputed from `results/tables/simulation_summary.tsv`: 12 null PCA cells,
median delta −0.000155, **max delta +0.069964** — nearly 7 AUROC points manufactured from pure noise in one
null setting. The sentence states a median as an absolute ("manufactures nothing"), in the paragraph whose
job is to corroborate "inputs-only steps costing close to zero". Give the median *and* the maximum, as the
Results does for the real papers one section earlier. **Unsupported.**

## F21. "the ordering of the steps is the same as in the papers"

**Results, lines 234–237.** The four simulation values check out exactly (selection_ttest +0.28245,
smote +0.069584, pca +0.029437, standardise +0.000609). The ordering claim does not:

| | simulation (median, real signal) | papers (median, K at primary metric) | papers (max) |
|---|---|---|---|
| supervised selection | +0.282 (1st) | 0.77 (3rd) | 20.1 (1st) |
| synthetic over-sampling | +0.070 (2nd) | **1.16 (2nd, above selection)** | 18.8 (2nd) |
| decomposition | +0.029 (3rd) | **0.00** | **0.00 (below scaling's 4.2)** |
| standardisation | +0.001 (4th) | 0.00 | 4.23 |

On medians, over-sampling is above selection in the papers and below it in the simulation; on maxima,
decomposition is below scaling in the papers and above it in the simulation. Neither statistic supports "the
same as in the papers". The simulation also has no batch-correction arm, which is the family the Results
calls largest. **Unsupported.**

## F22. "Another worries about quantile-normalising all its arrays together" — that paper expresses no worry

**Results, lines 180–182,** under the heading "What the authors said about their own leaks", whose premise is
that "A number of these papers name a leakage path themselves".

Of the three papers:

* **P0783** does flag it — `meta.yaml:54–57`, Discussion (limitations): "feature ranking was performed on the
  entire dataset prior to cross-validation … **this approach introduces a risk of data leakage and potential
  overfitting**." The manuscript's "One paper's limitations apologise for…" is accurate.
* **N0097** does not. `meta.yaml:31` gives only a Methods description — "First, we normalized the data of
  total 348 microarrays using quantile method and log2-trasformed them" — with no limitation, caveat or
  mention of leakage anywhere in the record. "Worries about" attributes a stance the paper does not take.
* **N0203** states what it did, verbatim and deliberately ("The original source code of this function was
  modified to perform min-max normalization on the training and test sets jointly") but does not flag it as a
  risk. "States verbatim" is accurate; the framing is not.

So the section's "all four are candid" and its conclusion that "the step an expert author identifies as the
worry is **routinely** not the step that carries the effect" rest on one genuine self-identified worry
(P0783) plus two Methods descriptions. The framing sentence does allow "a methods sentence", but the body
then treats all three as self-criticism. **Unsupported as generalised; "worries" is wrong for N0097.**

## F23. One of the 37 primary comparisons is zero by construction and is counted as "unchanged"

`studies/N0031/meta.yaml:primary.note`: "No resampling is applied there, so the L5 path does not touch the
primary value and **condition A equals condition B exactly**." `primary.tsv` N0031: A = B = 0.901923,
delta 0.000000. It is one of the 21 papers in the 57 % "stayed within two points", one of the 14 in the
accuracy family, and one of the 37 in every band. Nothing in the manuscript says that one denominator
member cannot move. (The leak-affected `balanced` and `upsampled` variants are in `performance.tsv` and not
in the primary set.) Prior finding 01/17, unfixed. **Imprecise, and it is a free "unchanged" in the headline
share.**

Related fragility worth one sentence in the Limitations: several "unchanged" papers are tiny-n LOOCV where a
single sample spans the band — N0034 (n = 14, one patient = 7.1 pp, and the non-primary model variant of the
same paper moves 7.1 pp while the primary moves 0), P1291 (n = 19), N0097 (n = 58 patients, delta = one
patient), P1221 (n = 39).

## F24. Twelve papers run below the plan's repetition floor; two are recorded, and the amendment says "three"

Plan §6: 20 repetitions for k-fold and holdout, reducible to 5 with a record; LOOCV deterministic at 1.
`primary.tsv:n_seeds`, excluding genuinely deterministic LOOCV (N0034, N0084, N0097, P1221, P1287, P1291,
N0100):

| study | n_seeds | scheme |
|---|---|---|
| N0119 | **1** | holdout 367/368 |
| P0085 | **3** | stratified 5-fold |
| P0783 | **3** | stratified 10-fold |
| P1365 | **3** | nested 5×5-fold |
| N0203 | 5 | 5-fold (paper: 20 reps) |
| N0208 | 5 | pooled 10-fold |
| N0229 | 5 | balanced 5-fold |
| N0272 | 5 | holdout 80/20 |
| P0040 | 5 | 10-fold |
| N0011 | 6 | holdout 70/30 |
| N0080 | 6 | nested 10-fold ×5 |
| N0061 | 10 | holdout ×10 |

Only **N0208** (`amendments.md:141`) and **P0503** (`amendments.md:44–62`) are recorded. The other ten,
including the four below the reduced floor of 5, have no entry. `docs/amendments.md:217–219` states "**Three
studies** were run with fewer repetitions than the plan sets" — itself wrong. The manuscript gives no
repetition count anywhere, and S6 does carry `n_seeds`, so the information exists but is never surfaced.
Prior finding 01/14, worse. **Unsupported (an unrecorded plan deviation).**

## F25. The sensitivity analyses are computed and reported nowhere; the E3 promise is still unmet

`summary.json:sensitivity` now holds the five subsets the plan requires (all / excluding E3 / excluding F3 /
excluding single splits / reproduced only) and they bite — excluding F3 halves the set (n = 19) and moves the
AUROC median from 0.63 to 0.20 pp; excluding single splits gives n = 16. Neither manuscript mentions any of
them: grepping both editions for "sensitivity" finds only the metric name and the 1/5-point bands.
`manuscript.md:452` still promises "Papers settled only by code are counted separately throughout" and no
such count appears. The cluster bootstrap promised at line 499 appears only as
`cluster_bootstrap_by_family` in the deposited JSON. Half-fixed from 01/15: computed, not reported.
**Imprecise / presentational, but the Methods makes a promise the text does not keep.**

## F26. The mechanical verdict audit's Attenuated clause is dead code

`scripts/statistics/analyse.py:179`: `elif abs(float(r.scale)) >= 5: implied = "Attenuated"`. `scale` is a
raw difference on a 0–1 scale (largest value in the table: 0.344518), so the comparison is never true and the
clause never fires. The plan's threshold is 5 pp, i.e. `0.05`. The `abs()` is also wrong in direction: a
5-point *gain* is not attenuation.

The manuscript's claim — "Reapplying the rule mechanically to the aggregated tables now contradicts 0 of
those verdicts" (lines 321–322) — therefore tests only two of the plan's clauses. At the correct threshold
the six papers with |delta| ≥ 5 pp are N0028, N0061, N0089, N0203, P0040, P0798, all recorded Attenuated or
Reversed, so **no verdict would change today** and the claim is accidentally true. Fix the threshold before
the next batch, where it will not be. **Latent bug; the claim is currently true by luck.**

## F27. Presentational

* **Line 101:** "**1 rebuilt papers are** kept out of every pooled statistic because **their** two runs
  cannot be scored on the same samples" — singular/plural, visible in the PDF and the DOCX.
* **Lines 97–99:** "38 of them have been rebuilt … Of those, **7** … **12** … **18**" sums to 37. The 38th is
  N0100, whose fidelity is the composite string "F1 for A0, F2 for A/B and the per-step conditions";
  `compose.py:212` turns it into an unused key and it is dropped from the partition. Prior finding 01/9 in
  miniature.
* **Line 97:** "across **14** fields" counts free-text `field` labels. "transcriptomics" and "transcriptomics
  / survival prediction" are one field, as are "clinical" and "clinical tabular data (diabetes
  classification)", and "cheminformatics / QSAR" and "cheminformatics / QSAR pharmacokinetics". The honest
  count is about **11**, and **23 of the 38** are transcriptomic. Prior finding 01/19, rescaled rather than
  fixed. Give the modal field.
* **Line 153:** "Three cases from a single **batch of four**" — "batch" is an internal work unit of the audit
  that the manuscript never defines; a reader cannot resolve it.
* **Lines 289–290:** "correcting that changes the error by **0.006** (−0.006 to 0.025)" is an absolute RMSE
  difference with no unit, against the convention the same Results states two sections earlier ("for an
  unbounded error … it is given as a percentage of the error itself"). `primary.tsv` carries P0503's relative
  figure as 0.0074.
* **Lines 124–125:** at the one-point band the Results gives "51% dropped and 38% unchanged" and omits
  improved, which is **10.8 %** (`share_at_0.01`) — larger than the 5 % it does report at two points. All
  three directions are given at two and five points; give all three here.
* **Line 504:** "the per-sample held-out predictions for **every condition** accompany this report".
  `results/predictions/P0417_*.tsv.gz` carry condition `A0` only, as does `N0239.tsv.gz`. Prior finding
  01/16, still true for P0417 — which is defensible given the held-out framing, but the sentence is absolute.
* **Figure 3 excludes the MCC family** (`fig_steps.py:25` filters `metric_family` to accuracy / auroc /
  cindex / correlation) while the text's per-step numbers include it via `BOUNDED`, so P0798's 18.8-point
  resampling condition is in the prose and absent from the figure the prose cites.

---

# Checked and found correct

This list matters as much as the findings; several of these are the manuscript's load-bearing claims.

**C1. The fairness condition holds for every primary comparison.** Recomputed independently from
`results/predictions/*.tsv.gz` for all **37** in-summary papers: the set of (seed, fold) keys is identical
between conditions A and B, and the held-out sample list within every single fold is identical. No
exceptions. (The files that report "A = 0, B = 0" are the auxiliary ones — `N0006_a0` is A0-only,
`N0080_D` is the baseline, `P0503_spatial` carries `A_state`/`B_state`, `P0503_tuning` carries
`A_tune`/`C_tuning`.) The abstract's central methodological claim is true, and prior finding 01/17's
recommendation to state the check in the Results still stands.

**C2. One comparison per paper.** `primary.tsv` has 37 rows, `is_primary == 1` on all of them, 37 distinct
`study_id`s, no study twice. No paper contributes more than once to any pooled count.

**C3. The family statistics and shares.** accuracy n = 14, median 1.682 → 1.7, q1 0.0, q3 2.911 → 2.9,
max 34.452 → 34.5; AUROC n = 13, median 0.628 → 0.6, q1 −0.066 → −0.1, q3 2.345 → 2.3, max 19.559 → 19.6.
Families partition the 37 exactly (14 + 13 + 4 + 3 + 2 + 1). Shares at 2 pp: 14 / 21 / 2 = 38 / 57 / 5 %;
at 5 pp 16 / 84 / 0; at 1 pp 51 / 38 / 11. The sign convention (A − B, B − A for errors) and the relative
scale for the error family are applied correctly.

**C4. Literature and triage counts.** 36,619 hits (12 queries × 6 periods), 18,509 rows in
`search_results.tsv`, 17,329 full texts, 3,271 flagged, 440 triaged = 81 eligible + 338 excluded +
21 uncertain, and every one of the 338 now carries a reason code. S2 (440 rows), S4 (59), S9 (359 = 338 + 21)
and S10 are consistent with the text, and S4 does carry `out_of_summary_reason`, as line 103 claims.

**C5. The simulation grid.** 175 cells, every one at 50 repetitions (so "at 50 repetitions each" is exact).
Null settings: 25 cells; the largest null delta is `selection_ttest` at n = 20, p = 10,000 with A = 1.00000
and B = 0.47021 — a perfect classifier of noise, as stated; B over all null cells ranges 0.43858–0.53043,
matching "between 0.439 and 0.530". The four real-signal medians reproduce to the printed digit.

**C6. The per-paper facts read from study files.** P0503: 0.006 (−0.006, 0.025) random, 0.062 (0.037, 0.087)
state-held-out, ratio 10.6 → 11. N0208: best mean AUC 0.99717 → 0.997, pooled 0.94300 → 0.943, gap 5.4,
larger than either leak in that paper (primary delta 0.63 pp). P0040: C-index A 0.735, B 0.624, baseline
0.658, A − D +0.076 (+0.009, +0.143), B − D −0.034 (−0.107, +0.029). N0203: published 1.00, A 0.923,
B 0.578, delta 34.5, K_sva 0.993. N0061: A 1.000, B 0.842, delta 15.8, C_combat 15.0, and `E_combat_unsup`
exists in the predictions, so the "without the labels" contrast the text describes was actually run. N0150:
all three leaking steps < 0.03 pp. N0234: 3.1 pp for the full-cohort reporting choice against 1.7 pp for the
leak ("nearly twice"). N0097: C_quantile exactly 0.000000 and C_pcut = the whole delta.

**C7. Quotations are verbatim.** Checked against the de-tagged full text with the same normalisation
`check_triage.py` uses: "an acknowledged, partially unquantified source of optimistic bias" — found in
PMC13703602 (P0085); "The original source code of this function was modified to perform min-max normalization
on the training and test sets jointly." and the 100 %-accuracy claim — found in PMC10970626 (N0203); "0.987"
and its surrounding sentence — found in PMC13720817 (@mirghayed2026). P0417's "a delicate thing to do" is
presented as a paraphrase, not a quotation, and the paper's words are "it is a very delicate issue to exclude
a data set from a study after having observed the results" — fair. No quoted fragment in either manuscript
failed a verbatim check.

**C8. Citations.** @ambroise2002 is now described correctly: the permuted-label colon control is in the
paper, and `docs/prior_work.md:50–57` records it with the figures (internal estimate near zero for a
128-gene subset against corrected estimates of 0.40–0.45), so "towards zero even where the classes carry no
signal" is supported. @asiaee2026 now gives initials with the reason, and the novelty sentence is narrowed to
"Neither rebuilt the original analyses from the original deposited data", which `prior_work.md:258–270`
supports (the audit is code inspection; the 16.6 % MSE figure is the authors' own pipeline, not any of the
32). @garciahidalgo2026's characterisation was verified in the previous pass and is unchanged.

**C9. Held-out and excluded papers.** Exactly one rebuilt paper (P0417) is out of the summary, with a stated
reason in `summary.json:papers_held_out` and in S4. P1221 is now in the tables with a `meta.yaml`, closing
prior finding 01/7. N0239 (A0 only) and N0265 (`not_assessable`) are recorded as `has_results = False` with
`out_of_summary_reason`. I found no paper with a finished A/B pair silently missing from the tables, other
than N0070, which postdates them.

**C10. The two editions agree on every inserted number.** `check_numbers.py` reports "6 documents,
115 values, 0 problems", and I confirmed independently that every templated value in `body_ja.md` resolves to
the same figure as in `body_en.md`. The divergences found (F1, F2) are in prose the template writes out by
hand, which that script cannot see — and the F5 error is in both editions identically.

**C11. Figures.** Figure 2b now scales every bounded family by 100 and splits by metric family, closing
prior finding 01/13. Figure 3a takes medians within a metric family, as its comment says.

---

# What should change before submission, ranked

1. Restore the "What this result is not" section and the two dropped abstract clauses to the Japanese edition
   (F1).
2. Reconcile the English Discussion with the English Results and with the Japanese Discussion on which step
   family carries the largest effect (F2).
3. Move label-aware batch corrections out of the "inputs only" group and restate both the median and the
   maximum; the honest inputs-only maximum is 4.2 points, not 41.5 (F3).
4. Fix the abstract's "largest change in either family" to 34.5 (F4).
5. Fix the "authors' own bound" sentence to 1.9 points (F5).
6. Make the verdict breakdown and its stated denominator agree, and decide whether P0417 is inside the tally
   or outside it (F6).
7. Give N0203's min-max path its own value, 0.1 points, instead of the group maximum (F7); restate the
   SVA single-step result as overshooting the joint correction rather than "accounting for 51.6 points of"
   34.5 (F8).
8. Correct the search funnel (F9), the `OTHER` characterisation and the "access was not the main obstacle"
   comparison (F10), the `NO_CV_METRIC` gloss (F11), the 2^18 claim (F12) and the stability paper count
   (F13).
9. Either split the per-step medians by metric family or state plainly that this one statistic pools them,
   and relabel their denominators as conditions (F14, F15).
10. Settle N0004's and P0417's verdicts against the plan as written, or amend the plan with dated reasons
    (F16, F17); name N0004 as the sole source of every ranking reversal (F18).
11. Remove the @mirghayed2026 reassurance or report it with the authors' own caveat (F19); report the null
    PCA maximum beside its median (F20); drop or restate the "same ordering as in the papers" claim (F21);
    stop attributing a worry to N0097 (F22).
12. Disclose N0031's zero-by-construction comparison (F23); record the ten unrecorded repetition shortfalls
    and correct amendment 10 (F24); report or explicitly defer the sensitivity analyses and the E3 count
    (F25); fix the dead Attenuated clause before it matters (F26).
13. The presentational list (F27).
