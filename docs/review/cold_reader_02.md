# Cold Reader, second pass

Role: naive first-time reader (section 19, Agent B). I read title → abstract → body in order, and did not
look at code, logs or study records. I opened `manuscript/figures/*.png`, `manuscript/supplementary/*.tsv`,
`manuscript/supplementary_methods.md` and `results/tables/selection_stability.tsv` only to check whether
something the text promises is actually there, as the brief allows. I checked no arithmetic against the data.

Note on files: `manuscript/body_en.md` does not exist. The rendered editions are
`manuscript/manuscript.md` (English) and `manuscript/manuscript_jp.md` (Japanese); `manuscript/templates/`
holds the un-rendered templates. I read the two rendered editions and both legend files.

Findings are ordered most serious first. Presentational findings are grouped at the end and labelled.

---

## 1. The Japanese abstract drops the sentences that stop the paper being read as a licence

This is the most serious finding and it is of the kind the brief names explicitly.

The English abstract ends:

> "The effect is therefore neither universal nor negligible, and its size is a property of the individual
> analysis rather than of the leakage path alone — **which is the reason it cannot be anticipated, and why the
> finding that most numbers moved little is not an argument for leaving the steps outside the folds. What moves
> is more often a conclusion than a number.** This is an interim report…"

The Japanese abstract ends:

> 「すなわち影響は普遍的でもなければ無視できるものでもなく、その大きさはリーケージの経路そのものよりも個々の解析の
> 性質によって決まる。本稿は中間報告であり、記載したすべての数値は公開した集計表から自動生成されている。」

Both the em-dash clause ("not an argument for leaving the steps outside the folds") and the sentence "What
moves is more often a conclusion than a number" are absent from the Japanese. What a Japanese reader gets
instead, in the same abstract, is: median 1.7 points, median 0.6 points, 「2 ポイント未満の変化にとどまる論文が
50%」. A Japanese referee or busy researcher who reads only the abstract — the normal case — can come away
believing the paper reports that preprocessing leakage mostly does not matter. The protection exists in the
Japanese body (「この結果が意味しないこと」 is complete and strong), but it is not where it is needed.

The English abstract does carry the clause, but it is clause 11 of a 13-sentence single-paragraph abstract and
it arrives after four sentences of small numbers. A reader skimming the title and the first numbers is still
at some risk. The title — "What changes when published life-science machine-learning benchmarks are rebuilt
without preprocessing leakage" — is accurate and does describe the paper, but it carries no part of the
take-home either.

Also missing from both abstracts: the finding the Discussion calls the most actionable one — that the split
runs between steps that see the labels and steps that do not, and that the largest single-step effect was a
batch correction. A reader of the abstract alone does not learn the one thing the paper says a practitioner
should act on.

## 2. Figure 5 does not show what the text says it shows

Text:

> "Only 8 of the rebuilt papers compare several methods on one dataset and metric. Taking each of them at
> its own primary metric, 9 of 26 method pairs swap order … and the best method changes for 2 of the 8."
> "47 of the 48 papers with a representative comparison have been adjudicated so far: 23 Maintained, 11
> Inconclusive, 7 Attenuated, 5 Reversed, 1 Not assessable, with Figure 5d showing the distribution."

What `fig5.png` shows:

- Panel (a) is annotated **n = 10**, not 8, and plots several hundred points with ranks running to ~78 — not a
  set of 8 papers with 26 method pairs.
- Panel (b) is annotated **n = 87**.
- Panel (c) labels its pairs bar **1152/9471** (share ≈ 0.12), not 9/26 (0.35), and the winner-changes bar sits
  at ≈ 0.30, not 2/8 (0.25).
- Panel (d) bars read approximately **maintained 26, attenuated 7, reversed 5, inconclusive 11, not assessable
  2** — a total of 51, against the text's 23/11/7/5/1 totalling 47. Maintained and Not assessable disagree
  with the text outright.

A first-time reader who looks from the sentence to the panel cannot reconcile them, and the panel's numbers are
the more favourable ones (a 12 % pair-reversal rate rather than 35 %). Either the figure is drawn from a
different, wider set than the text describes, or one of the two is stale; nothing in the legend says which.

The Figure 5 legend also contradicts the body: "(d) The verdict on each paper's own stated conclusion … **the
panel is empty until that adjudication is complete.**" The panel is not empty. The Japanese legend repeats the
same stale sentence (「この判定が完了するまでパネルは空である」).

## 3. Figure 3 appears to contradict the paper's central per-step claim

The claim the Results build the section around:

> "Over 50 such conditions in 31 papers the median effect is 0.00 points and **the largest is 4.2**." (steps
> fitted on the inputs alone)
> "… has a median of 1.73 over 34 conditions in 24 papers and **a largest of 41.5**." (steps that see the labels)

`fig3.png` panel (b), titled "What the step is allowed to see", shows the **inputs only** cloud spanning roughly
−25 to +45 points, with many points far beyond 4.2; panel (a) shows unsupervised-filter, scaling, decomposition
and batch-correction rows with points out to ±25 and beyond, and supervised-selection points near +90, which
exceeds the stated maximum of 41.5 as well. Panel (a) is annotated **n = 42**, a number that matches neither
the 219 conditions, the 62 steps, nor any paper count in the text.

The likely explanation is that the text takes each paper at its primary dataset and metric while the figure
plots every condition — but neither the body nor the legend says so, and the body sends the reader to the
figure for exactly this claim ("separate the contribution of each fitted step from their joint effect
(Figure 3)"). As it stands the headline distinction of the section looks refuted by its own figure.

## 4. C and K are defined in opposite senses in the main Methods and the Supplementary Methods

Main Methods:

> "Conditions of the form **C correct one step and leave the rest as published**; conditions of the form **K
> leave one step as published and correct the rest**…"

Supplementary Methods S1, table:

> "| C_\<step\> | **exactly one step leaks; the rest are corrected** |
>  | K_\<step\> | **exactly one step is corrected; the rest leak** |"

These are exact inversions of each other. Figure 6's in-figure key ("only this step corrected" for C_…, "only
this step leaks" for K_…) agrees with the main Methods, so the Supplementary table is the one a reader would
have to discard — but a reader cannot know that. The Japanese Methods follow the main English Methods; there
is no Japanese Supplementary Methods, so the contradiction is invisible to a Japanese reader and the inverted
definition is the only one an English reader meets in the supplement.

Consequence for the body: the reader cannot tell which condition type produced which number. The per-step
section reports a maximum single-step effect of **41.5**; two later sections report single steps worth **51.6**
("Correcting that one step and nothing else costs 51.6 points"; "the undescribed step as much as 51.6"). Both
are called single-step effects, neither is labelled C or K, and 51.6 > 41.5 with no explanation. The Discussion
then says "The largest single-step effect we measured is not a feature selection at all; it is a batch
correction" without saying whether that is the 41.5 or the 51.6.

## 5. Supplementary Table S10 disagrees with every sensitivity number in the text

Text: "All **48** papers give medians of 1.7 … leaves **46** … leaves **21** … leaves **24** … leaves **29** …
Supplementary Table S10 gives every family in every subset."

`S10_sensitivity.tsv` `n_papers`: all **49**, excluding E3 **47**, excluding F3 **22**, excluding single splits
**25**, reproduced only **30**. Every row is exactly one higher than the text. A reader who opens the table the
sentence points to finds a different denominator in every subset, with no note explaining the difference
(presumably the paper held out of the pooled statistics, but the table's own note says "every paper in the
summary").

The same off-by-one appears in Figure 2, which is annotated **n = 49** in panels (a) and (d) while the text
says "over the 48 papers with a representative comparison".

## 6. The verdict categories are used throughout and defined nowhere a reader can see

"23 Maintained, 11 Inconclusive, 7 Attenuated, 5 Reversed, 1 Not assessable" carries a whole section, a figure
panel and part of the Discussion, yet neither edition, neither legend file, nor the Supplementary Methods says
what any of the five words means. The text refers repeatedly to clauses the reader has never been shown:

> "The plan applies **the clause on an unreproduced baseline** first, so that verdict is now Inconclusive…"
> "…each rests on **a clause the aggregated tables cannot evaluate and the plan applies before the clause this
> check reaches**…"

The criteria do exist (`docs/analysis_plan.md`), but as an internal Japanese file that the manuscript never
cites by name; "deposited with this report" appears once, about the plan's ten-paper floor, with no pointer.
A referee cannot evaluate 23 Maintained without knowing what Maintained required.

The same section's audit-of-its-own-verdicts passage is, for a first-time reader, the least followable prose in
the paper: "Reapplying the rule mechanically to the aggregated tables now contradicts 0 of those verdicts; when
it was first run it contradicted one, where a paper whose reproduction had failed had been recorded as
Maintained because the difference between its arms was inside the no-change band." I read this three times and
still cannot tell whether anything in the reported distribution changed as a result.

Related, smaller: "reproduced" is used as a sensitivity subset ("restricting to papers whose published number we
reproduced leaves 29") without the manuscript ever stating what counts as having reproduced a published number.

## 7. Counts that do not add up, as the text presents them

These are reader-visible inconsistencies, not arithmetic against the data.

- **Fidelity breakdown, 47 of 49.** "Of those, 7 were rebuilt from the authors' own code and data, 13
  reimplemented from the text on the authors' data, and 27 reimplemented with an assumption about a setting the
  paper does not state." 7 + 13 + 27 = 47, but the sentence is about the 49 rebuilt papers and reads as
  exhaustive. Two papers are unaccounted for.
- **The ledger holds fewer papers than the triage found eligible.** "81 were eligible" … then "The study ledger
  holds 60 papers with their evidence recorded — the eligible papers from the triage **together with** the seed
  candidates and the special cases". A set described as the eligible papers plus extras cannot be smaller than
  the eligible count. A reader stops here.
- **One excluded paper or two?** "Of the rebuilt papers, 1 is kept out of every pooled statistic" (→ 48), but
  the structural tensor case is also said to be "excluded from the quantitative summary above", and the
  multi-omics paper is separately "the paper held out of every pooled statistic above". Whether the tensor paper
  is one of the 49 is never stated, so 49 − 1 = 48 cannot be checked by the reader.
- **26 pairs, 17 accounted for.** "9 of 26 method pairs swap order … all 9 of them … come from 2 papers
  (N0004, N0070), while **the 8 pairs contributed by the other 6** do not reverse at all." 9 + 8 = 17, not 26.
  It is reconcilable (the two papers contribute 18 pairs, 9 of which swap) but only on a second reading.
- **Band percentages that stop summing.** At two points: 42/50/8. At five points: "21% dropped and 79%
  unchanged" (improved silently 0). At one point: "52% dropped and 35% unchanged" — the missing 13 % improved is
  never stated, in the band where improvement is largest. Both editions.
- **15 fields vs 16 rows.** The text says the rebuilt papers span "15 fields"; Figure 1d lists 16 category rows,
  one of which is "other" and several of which overlap ("transcriptomics" and "transcriptomics / survival
  prediction"; "cheminformatics / QSAR" and "cheminformatics / QSAR pharmacokinetics").

## 8. "Conclusions move further than numbers" reads as an overclaim against the paper's own verdicts

Abstract: "What moves is more often a conclusion than a number." Discussion heading sentence: "**Conclusions
move further than numbers.** In the papers rebuilt here the headline accuracy often survived while the claim
built on it did not".

The evidence the reader has been given is: 42 % of numbers fell by more than two points, and of 47 adjudicated
conclusions, 23 were Maintained and 12 (7 Attenuated + 5 Reversed) moved — about 26 %. On the paper's own
figures, conclusions moved *less* often than numbers, not more. The claim may be meant qualitatively ("when a
conclusion moves it moves further"), or may rest on the ranking analysis, but as written it is a frequency
claim and the reader's natural comparison contradicts it. Given that this sentence is doing load-bearing work
against the "leakage doesn't matter" reading, it should be a claim the reader can verify from the text rather
than one the text appears to undercut.

A related softer point: "Rankings appear to move more than the headline numbers do, on a base too small to
measure" is hedged to the point where I could not tell whether the paper is asserting it or withdrawing it;
two sentences later the same finding is called "an observation and not yet an estimate", and three sentences
after that "Neither of the two is a clean demonstration".

## 9. Claims that arrive without what a first-time reader needs

- **How the 440 were chosen.** "A sentence-level screen … flagged 3,271 papers for reading. Of the 440 read in
  full so far…" The reader is never told how 440 were picked out of 3,271 — by score, by date, by field, at
  random? Every downstream count (81 eligible, the reason breakdown) rests on it, and the Limitations do not
  cover it.
- **Field concentration is absent from the text.** Figure 1d shows ~30 of 49 rebuilt papers are transcriptomics.
  The body says only "across 15 fields", which reads as breadth. A referee would want this in the Limitations
  beside "the set is therefore purposive".
- **Units that are never given.** The county-level case: "correcting that changes the error by 0.006 (-0.006 to
  0.025)" and "costs 0.062 (0.037 to 0.087)" — points? proportion of the error? The Methods say unbounded
  errors are reported "as a percentage of the error itself", which does not obviously fit these values. The
  neuroimaging case: "the scanning site alone predicts diagnosis at 0.72 in that cohort" — accuracy? AUROC? The
  simulation reports "+0.282", "+0.070", "+0.029" as fractions while the real analysis reports "1.73 points",
  so the reader is silently switching scales between adjacent sections.
- **Terms used before definition.** "bounded family" and "single-step conditions" in the abstract; "a
  representative comparison" at first use in Results (defined only in Methods, as "One comparison represents
  each paper"); "The fidelity code records how a paper was rebuilt" (the reader has not been told there are
  codes); "E3" in the Methods sentence about sensitivity subsets, used before the E-levels are listed in the
  next paragraph.
- **"a single batch of four".** "Three cases from a single batch of four make the point… The same batch
  supplies…" Nothing has told the reader that papers were processed in batches, and "batch" collides with
  "batch correction" two sections later. In Japanese the same opacity: 「同じ 4 報のバッチ」.
- **"family" means two different things in one section.** "62 named steps that fall into 10 families" sits
  three paragraphs from "metric families are never pooled".
- **"453 distinct predictor patterns and 466 distinct records".** Why both numbers, and what distinguishes a
  record from a pattern, is never said; only the 453 is then used. "the reported 98 per cent" does not say of
  what metric.
- **An unexplained number in the SVA case.** "Leaving that step leaking while correcting everything else still
  returns 0.993" — higher than the faithful reproduction (0.923) that the same paragraph has just given. A
  first-time reader stops on this; nothing explains how a partly corrected arm beats the reproduction.
- **The tensor paragraph is asserted, not shown.** "Because the tissue mode has two levels, its factor is a
  two-by-two orthogonal matrix with one positive and one negative entry, while the leading factors of the other
  modes are single-signed; the sign of the discriminant feature is therefore the tissue label by construction."
  Why the factor must be orthogonal, and why the other modes' leading factors must be single-signed, are not
  given, and there is no supplementary pointer. This is the one place where a reader must simply take the
  authors' word.
- **The referent shifts in the selection-stability section.** The measurement is defined as "the set chosen
  inside a fold overlaps **the set chosen on all samples**", but the unstable end is described as "a selector
  returns a list that overlaps **the published one** little more than two random subsets" — a third list the
  reader has not been told was measured.

## 10. Figure 1 panel (b) contradicts the Methods

The bar is labelled "**records retrieved: 36,619**". The text says the opposite: "Twelve full-text queries over
six publication periods **reported** 36,619 matching records, **of which 20,567 were retrieved**: 16,052 were
left unretrieved by the per-query cap". The figure's flow also omits the 20,567 stage entirely, so the one
number that quantifies the search's main limitation is missing from the only picture of the search.

Relatedly, the English abstract says "We searched the open full text of **18,509 papers**", which is the
post-deduplication count, not what was searched. The Japanese is more accurate here (「全文検索で 18,509 報を
収集し」 — collected, not searched).

## 11. Figure 4 and its text disagree about whether panel (c) clears the pre-specified floor

Text: "The panel for the fraction of features kept by the selection step carries only the papers whose own
results file records that count unambiguously, **which is well short of the floor**" — the floor being ten
papers, below which no association is estimated.

`fig4.png` panel (c) is annotated **n = 13** and displays "Spearman -0.37, p = 0.215". Thirteen is above the
floor, and the rank correlation the text says is withheld is printed. All four panels show a Spearman, so the
legend's "otherwise the panel states the count" describes nothing in the figure.

Separately, this section reports no result at all ("none is used to support a claim in this report"), so a
reader reaches the end of it unsure why Figure 4 is in the paper.

## 12. Promised material that is missing, uncited or not in the form promised

- **Supplementary Figure S1** ("Supplementary Figure S1 gives the full grid") has no legend in either legend
  file and no entry in `manuscript/supplementary/index.tsv`, which lists tables only. The file exists as
  `results/figures/supp_simulation.pdf`.
- **`results/tables/selection_stability.tsv`** is cited in the body by repository path — the only such citation
  in the paper, where everything else is a numbered supplementary item. Opened as a TSV it is malformed: three
  or four rows have the quoted `source_sentence` field broken across lines, so a parser sees rows whose
  study_id is `**Jaccard of 0.938**"`. The 12 real measurements in 10 papers are there.
- **The "amendments file"** ("the deviations are listed in the amendments file") is named only like this; a
  reader has no identifier for it.
- **The analysis plan** is said to be "deposited with this report" but is never given a number, name or
  location, and it is the document that defines the verdicts, the floor and the pre-specified subsets.
- **Supplementary Tables S2, S7 and S11 are never cited** anywhere in either edition. S7 is the ablation table —
  the entire "Which step is responsible" section and Figure 3 point to no table at all.
- **Figure 1 is never cited in the body** of either edition; it appears only as a placeholder between
  paragraphs.
- **Figure 5c** is never cited either (the text cites 5a, 5b and 5d).

## 13. English / Japanese differences other than the abstract

Apart from finding 1, the Japanese edition is a genuine full reading edition — every section, every number and
the whole of 「この結果が意味しないこと」 are present, and in places it is clearer than the English. Remaining
differences:

- **Untranslated, undefined category names.** 「23 Maintained, 11 Inconclusive, 7 Attenuated, 5 Reversed, 1 Not
  assessable」 are left in English in the Japanese body with no gloss, in a paper that never defines them.
- **Internal vocabulary leaks into the Japanese only.** 「計画は「A0 が **not_reproduced** なら Inconclusive」の項を
  より先に適用するため」 — a raw code token. The English says it in words ("the clause on an unreproduced
  baseline"). `A0` is used here before the Japanese Methods introduce it.
- **No Japanese Supplementary Methods.** `supplementary_methods.md` exists in English only, so the Japanese
  reader has no access to the condition table, the eight automated checks or the "what is not treated as
  leakage" list — the last of which is the natural answer to a sceptical Japanese referee's first question.
- **Small emphasis difference.** The Japanese Results adds 「対象集合は目的的であって**無作為ではない**」 (not
  random), which the English does not say; this is an improvement, not a problem, but the two editions differ.

---

## Presentational findings

These are about rendering and polish rather than about what the paper claims.

- **Figure 1b is unreadable**: on the log axis all seven bars are nearly the same length, and the x tick labels
  overprint into "1 10 100 10,000". Panel (c)'s title and x-axis label are cut off at the page edge
  ("c Paths record…", "papers in the led…"). Panel (d)'s category labels run off the left margin.
- **Figure 2a is dominated by one unbounded-error point at ~5.2**, which compresses all the 0–1 metrics into a
  corner. Panel (b)'s x-axis label is clipped ("positive = correction lowers the estima…"). Panel (c)'s study
  labels overlap into a solid block.
- **Figure 2b draws a median tick for the mcc family from a single point**, next to text saying MCC papers are
  "not covered by either median".
- **Figure 3c and 3d are illegible**: row labels overlap each other, the ~40 model names on the x-axis overprint
  into a smear, panel titles are clipped, and the "n = 42" annotation sits on top of the "batch correction"
  tick label. Panel (d) is a grid of the digit 1.
- **Figures report fractions (A − B = 0.35) while the text reports points (34.5)**, throughout.
- **"bounds them on a single fold at 1.9 points of F1. Repeating that over five folds and three seeds gives 1.9
  points of the same metric: the authors' own bound was accurate."** Two identical rounded numbers used to
  demonstrate agreement reads like a templating error; one more digit would make the point.
- **"Over 50 such conditions in 31 papers"** and "over 34 conditions in 24 papers" — "over" reads as "more
  than" before it resolves to "across". It recurs ("over 18 papers", "over 17 papers").
- **"panels that clear it carry a rank correlation and panels that do not state the count instead"** needs a
  comma; I parsed "panels that do not state the count" as a noun phrase first.
- **"Grouping the 338 recorded reasons by the kind of obstacle they describe, rather than setting one code
  against another"** — I could not work out what "setting one code against another" rules out.
- **"the pooled figures are given only where all three groups are pooled the same way"** — opaque on first
  reading.
- **Figure 6's "smallest change: N0031" panel shows only A and B**, no C or K rows, while the legend says each
  panel shows the C and K conditions.
- **The composed PDF captions lose the "Figure N |" prefix** (`manuscript/.build/manuscript_with_figures.md`
  passes the legend text alone to the image), so the captions begin "The audit. (a) …".
- **Three names for one object** in English: "headline", "primary comparison", "representative comparison". The
  Japanese uses 代表比較 throughout.
