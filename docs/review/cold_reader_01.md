# Cold reader report

Date: 2026-12-31
Material read: `manuscript/manuscript.md`; `manuscript/figures/fig1.png`–`fig6.png` with
`manuscript/figure_legends.md`. Nothing else. No plan, no status file, no ledger, no study
directories, no commit history.

I read the title, then the abstract, then the body in order, then the figures with their captions.
Everything below is what a first-time reader can and cannot get from those files alone.

---

## 1. What I believed after the title and abstract alone

Written down before reading the body:

> A team searched the literature, found papers whose preprocessing was fitted before the
> cross-validation split, re-ran 18 of them with the fitted steps confined to the training folds,
> and found that it usually does not matter much: the typical headline accuracy does not move at
> all, AUROC moves about half a point, but a quarter of papers move by more than two points and one
> moved by 19. The conclusion I expected to be defended is "the effect is real but idiosyncratic;
> you cannot predict it from the leakage path, you have to rebuild the analysis." I also expected,
> from "single-step conditions separate the contribution of each step", a per-step attribution
> strong enough to say which step to worry about.

How the body matched it:

- The central numbers matched. The framing ("neither universal nor negligible") matched.
- Three things in the abstract did not survive the body.
  1. The abstract says "the largest single change 19.0 points". The body (Results, "How far the
     headline numbers move") reports a largest AUROC change of **19.6**. 19.0 is not the largest
     single change; it is the largest *accuracy* change. As a reader I had already memorised 19.0
     as the paper's extreme case and had to unlearn it.
  2. The abstract says "69% of papers move by less than two points and 25% by more". By the body's
     own breakdown, 25% fell by more than two points *and* 6% improved by more than two points, so
     31% move by more than two points. The abstract's own sentence uses "move", which is
     direction-free. 69 + 25 = 94 and the reader is left holding 6%.
  3. The abstract says 18 benchmarks were rebuilt. Every figure that carries an n says **16**
     (Fig 2a, 2d, 4d), and the body itself says "With 16 papers rebuilt" in the Figure 4 section.
     I never found the sentence that reconciles 18 with 16.
- The per-step attribution I expected is delivered as a claim but not as evidence: Figure 3d shows
  that every cell of Figure 3c rests on exactly one paper. See §5.
- Nothing in the abstract prepared me for what I now think is the paper's strongest result —
  147 of 474 method pairs change order after correction (Figure 5c) — because it appears nowhere
  in the text. See §7.

---

## 2. Paragraph-by-paragraph: where I could follow, where I stopped

**Abstract.** Followed on one reading except for the arithmetic above. One sentence overclaims:
"The two runs share samples, folds, seeds, algorithms, hyperparameter grids, search budgets and
metrics, so the difference between them is attributable to the order alone." The Methods say that
in B, "where the paper chooses a feature count, a rank, a model or a hyperparameter, B makes that
choice by an inner cross-validation within each outer training set". An inner loop that the
original analysis did not have is a change in the selection procedure, not only in the order. The
abstract's "alone" is not what the Methods describe.

**Background, paragraphs 1–2.** Clear, well paced, no stops. The best writing in the paper.

**Background, paragraph 3.** Followed. The list of prior work is legible.

**Background, paragraph 4.** Followed. "The contribution is the design — reproduce first, then
correct one step at a time" sets an expectation that is never met: see §6 on P and A0.

**Results, "What the search found and what could be rebuilt".** This is where I first stopped.
- The exclusion reasons are printed as raw codes: "OTHER 72; DATA_REQUEST 46; NO_CV_METRIC 37;
  LEAK_ABSENT 34; DATA_NONPUBLIC 24; METHOD_UNDERSPECIFIED 7; LEAK_UNCERTAIN 5; RAW_MISSING 5".
  None is defined. `RAW_MISSING` and `DATA_REQUEST` I can guess; `OTHER` I cannot, and it is the
  largest category. This is pipeline output pasted into a journal sentence.
- **The numbers do not close.** Those eight counts sum to 230. The same sentence says 226 were
  excluded. Either papers carry more than one reason — which is not stated — or one of the two
  numbers is wrong.
- The sentence that introduces them, "The dominant reasons for exclusion were not access but design
  and reporting", is contradicted by its own list: the dominant reason is `OTHER` at 72 of 226
  (32%), which is neither access nor design nor reporting. The claim is stronger than the data
  behind it.
- "In particular, a large group of papers report every performance figure on the same samples used
  to select the features, with no split at all". "A large group" where every neighbouring statement
  is a count. If this is the 37 `NO_CV_METRIC` papers, say so; if it is not, the reader has no idea
  whether "large" means 15 or 150.
- "58 papers are in the ledger with their evidence recorded, and 18 have been rebuilt". I had to
  stop twice here. First, **"the ledger" is never defined anywhere in the manuscript** — it is
  project vocabulary; it also appears on the x-axis of Figure 1c ("papers in the ledger"). Second,
  58 cannot be placed in the cascade: the cascade goes 280 read → 42 eligible → 18 rebuilt, and 58
  is larger than 42 and appears in no panel of Figure 1b. Where do 58 come from?
- "18 have been rebuilt and evaluated end to end, spanning 18 fields". Figure 1d shows **ten**
  field labels whose bars sum to 18 papers. "18 fields" is wrong, and the repetition of 18 twice in
  one clause reads like a transcription slip.

**Results, "How far the headline numbers move".** Followed, with two gaps.
- "the median difference is 0.0 points over 9 papers ... for the area under the ROC curve it is 0.6
  points over 5 papers". 9 + 5 = 14. Figure 2a plots four metric families (accuracy, auroc, cindex,
  error) and 16 points. The error and c-index families are simply not reported in the text, with no
  sentence saying why. A reader counting papers gets 14, 16 and 18 from three places.
- Every percentage in the direction paragraph (25, 69, 6, 12, 88, 31, 56) is given **without a
  denominator**. Working backwards they are all sixteenths, which is how I eventually concluded the
  quantitative set is 16 and not 18. The reader should not have to reverse-engineer the n.
- 25 + 69 + 6 = 100 at two points; 12 + 88 = 100 at five points; but at one point 31 + 56 = 87 and
  the missing 13% (improved) is left for the reader to supply. The three sensitivity bands should be
  reported in the same shape.

**Results, "Which step is responsible".** Two stops.
- "916 single-step conditions across 21 distinct steps". Figure 3a shows **ten** step labels;
  Figure 3c adds an eleventh row ("other"). Where are the other ten steps? And 916 conditions over
  16 papers is 57 per paper, which is surprising enough that it needs a unit: 916 conditions in
  total, or per metric, or per fold?
- "The largest single-step effects come from batch correction and from scaling or normalisation
  fitted across the whole cohort, not only from supervised feature selection". Figure 3d, the
  panel that exists precisely to qualify this, shows **1 in every populated cell**. Batch correction
  is two cells, i.e. two papers. The sentence is a generalisation over the field; the evidence is
  two analyses. This is the single largest gap between claim and display in the paper, and it is
  repeated in the Discussion ("carry effects comparable with or larger than supervised selection").

**Results, "What the size of the change travels with".** This paragraph says the opposite of its
figure, and it is the most serious problem I found. The text: "With 16 papers rebuilt, the
associations are not yet estimated; the plan fixes a minimum of ten papers per association and the
panels state the count rather than showing a correlation that the data cannot support." Figure 4
shows Spearman coefficients in three of four panels, including panel d: **Spearman 0.64,
p = 0.00776** for the number of coexisting leakage paths, on n = 16. Either the text was written
against an older figure or the figure violates the stated rule. Also, "the plan fixes a minimum of
ten papers per association" is a sentence addressed to the project, not to a reader: no reader knows
what "the plan" is.

**Results, "Decompositions, and the cases with no corrected analysis".** The decomposition paragraph
is clear and I was glad to have it. The structural case is where my reading slowed most:
- "A held-out cell's feature is a product of entries of the mode factors selected by its own class,
  so choosing the entry is knowing the label, and removing the cell breaks the array's
  rectangularity." Three independent assertions in one sentence, the middle one an aphorism. I read
  it three times.
- "its factor is a two-by-two orthogonal matrix with one positive and one negative entry" — a 2×2
  matrix has four entries. The reader has to guess that you mean one entry of a particular column,
  or one sign pattern per row.
- The neuroimaging case: "the scanning site alone predicts diagnosis at **0.72** in that cohort".
  0.72 of what? Accuracy, balanced accuracy, AUROC? The paper is scrupulous about never pooling
  metric families and then prints a bare number in the one place it matters most.
- This whole section is two papers out of eighteen and runs longer than the section that answers
  the Background's third question. See §8.

**Results, "Whether the conclusions survive".** Two sentences, both of which only point at figures.
The sentence "Figure 5 asks what happens to ... the verdict on each paper's own stated conclusion by
criteria fixed before the results were seen" promises a result that does not exist: Figure 5d is an
**empty panel** whose own title reads "The original conclusion (not yet adjudicated)". The text
should say that. As written, a reader who trusts the text and skims the figure will believe the
adjudication was done.

**Discussion.** Followed. One mechanism is asserted without support: "in a few cases the corrected
estimate is higher than the leaky one, which is what should be expected when a step fitted on the
whole dataset dilutes a training-set-specific advantage rather than manufacturing one." The one
worked example given earlier (the neuroimaging site effect) has a *different* mechanism — site
predicts diagnosis, so removing it removes real signal. The general explanation and the single
instance do not match, and nothing shows the dilution mechanism in any rebuilt paper.

**Limitations.** Honest and welcome. "Our reading of the prior literature was assembled by hand
after an automated search that missed most of the closest work" is a strong admission buried in the
last clause of the last sentence.

**Methods.** Mostly clear and unusually complete. Problems in §4 and §6.

**Data and code availability.** "The analysis code, the study ledger, the aggregated tables and the
per-sample held-out predictions for every condition accompany this report." A reader cannot act on
"accompany": no repository, DOI or archive is named. "The study ledger" again, still undefined.

---

## 3. Could I keep A, B, C, K straight?

A and B: yes. They are defined in Figure 1a's caption and panel labels, used consistently as
"leaky order (A)" and "leakage-free (B)", and the sign convention (positive = correction lowers the
estimate) is restated in Figure 2b and in the Methods. This part works.

C and K: **no, and the paper contradicts itself.**

- The Methods say: "Conditions of the form C correct one step and leave the rest as published;
  conditions of the form K leave one step as published and correct the rest."
- Figure 6's legend says the opposite: red = "only this step leaks" for the `C_*` points, green =
  "only this step corrected" for the `K_*` points.

The data in Figure 6 side with the Methods, not with Figure 6's own legend. In the P0798 panel,
`C_var` sits on top of A (the leaky value) and `K_var` sits on top of B (the corrected value) —
exactly what you expect if C corrects one harmless step (so nothing changes from A) and K leaks one
harmless step while correcting the rest (so it lands at B). So **Figure 6's legend has C and K
reversed**, and it is the one place in the paper where a reader is shown what C and K mean. I spent
longer on that panel than on any other part of the paper.

Figure 3's caption is consistent with the Methods ("taken from the conditions that leave one step as
published and correct the rest" = K, matching the panel title "One leaking step at a time"), but the
body sentence for Figure 3 says only "916 single-step conditions", never which family, so the reader
cannot check the caption against the text.

Other labels:

- **P and A0 are defined in the Methods and never used again** — not in the Results, not in any
  figure, not in Figure 6's "whole ladder of conditions". Since P is the printed value and A0 the
  reproduction attempt, their absence means the Background's stated contribution, "reproduce first,
  then correct one step at a time", is never evidenced. The paper does not report whether any paper
  reproduced. That is a missing result, not just a missing label.
- **L1–L6** are defined in the Methods, which comes after the Results, while Figure 1c uses them as
  axis labels. Tolerable. But Figure 1c also shows **"L7 other"**, which is defined nowhere in the
  manuscript or the legends.
- **E1–E6** are defined in careful detail in the Methods and then never used anywhere — no figure,
  no result, no count. The sentence "Papers settled only by code are counted separately throughout"
  promises a count that never appears.
- **`C_detect`, `C_pergene`, `C_qnorm`, `K_smote`, `C_tuning`, `C_bin`, `C_over`, `K_var`** in
  Figure 6 are internal condition names. The suffixes are not explained in the caption or the body.
- **`N0028`, `P0798`, `P1287`, `S002`** in Figures 2c and 6 are internal study identifiers with no
  key anywhere. A reader cannot connect a point to a paper, a field or a citation. `S002` also has a
  different format from the rest (one letter, three digits), which made me wonder whether it is a
  simulation rather than a paper — nothing says.
- "accuracy-type" (abstract and Results) is never defined. Figure 6 labels P0798's metric as `mcc`
  while the body's accuracy family of 9 papers appears to include it. If Matthews correlation is in
  the "accuracy-type" family, say so; it is not obvious.
- "the ledger", "the plan", "the screen", "primary comparison" are used before, or without, any
  definition.

---

## 4. Can each figure stand on its own?

**Figure 1 — nearly.** Panel a is excellent and does real work. Problems: panel c is **clipped at
the right edge** (title reads "c Paths recor", axis reads "papers in the le"); the panel b x-axis
tick labels **collide into "1100,000"**; L7 is undefined; panel d contradicts the body's "18
fields" with ten rows. Panel b's bars are so similar in length under the log scale that the funnel's
shape — four orders of magnitude — is not visible; the numbers carry it, not the bars.

**Figure 2 — mostly, with one unexplained conflict.** Panel a is clear. Three issues.
- Panel b's caption says "points are coloured by metric family"; in the rendered panel **every point
  is the same colour**, so the colour key from panel a does not apply and the caption misdescribes
  the figure.
- In panel b the ~19-point outlier sits on the **accuracy** row. The body's largest AUROC change is
  19.6 and Figure 6 labels N0028, the paper with the ~19-point drop, as **auroc**. I could not
  reconcile the row assignment with the text; one of the two is mislabelled.
- Panel c carries two colour schemes at once: the panel title says "leaky (purple) to corrected
  (blue)" while the caption says the segments are "coloured by direction" (they are red/green/grey).
  Both are true of different marks in the same panel and the caption mentions only one.
- Reading panel d against the text: at the 2 pp band the figure's green block appears to span
  roughly 0.875–1.0, i.e. about 12% improved, where the text says 6%. At 1 pp and 5 pp the figure
  and the text agree. Worth checking; as a reader I could not make the 2 pp bar and the sentence
  give the same three numbers.

**Figure 3 — no.** The two right-hand panels are **clipped** (titles end "allowed to se" and
"each combinatio"; the x-axis label is cut). An annotation reading "n = 12" sits **on top of** the
"batch correction" tick label in panel a and is never explained — 12 papers? 12 conditions? The
colour legend in panel a means metric family; in panel b the colours instead track the two rows,
which is a different encoding with no key. Panels c and d have model names truncated mid-word
("KNN k=5 on the P<0", "LDA on the first L", "stacking (LR, CB,"), which are in any case internal
descriptions rather than model names. The colour bar introduces a fourth name, "median inflation",
for a quantity called "difference" in the text, "A − B" in Figure 2 and "points of the metric
attributable to the step" one panel earlier. And panel d's uniform "1"s quietly undercut panel c.

**Figure 4 — no.** Panel c is **empty**, with default 0–1 axes, no axis labels, and "(no data)" in
its title. The y-axes of a, b and d are in **fractions** (0.02) while the entire text is in
**points** (2.0); a reader moving from Figure 2 to Figure 4 will read a 0.02 as two hundredths of a
point. Panel b's axis says "features per sample (p/n)" and shows values from 10⁻² to 10³, so it is a
ratio, while the caption and body both call it "the number of features per sample". And, as above,
the figure shows correlations that the body says were not estimated.

**Figure 5 — no.** Panel d is **empty**. Panel c's second bar has no count label, so its height
(~0.29) has no denominator, while the first bar is labelled 147/474; the two cannot both be papers,
since panel a says n = 4. Panel b's "n = 42" **overlaps the "corrected" axis label**, and 42 matches
neither 16 nor 18 nor 4 — it is the number of *eligible* papers from Figure 1b, which cannot be
right for a panel of rebuilt margins. Panel b's y-axis, "best minus second best", reaches 1.25 with
no unit; if the underlying metrics are bounded by 1, a margin of 1.25 is impossible, so the unit
must be points — unsaid. The caption promises "papers whose winner changes drawn in red"; there are
no red lines in the panel.

**Figure 6 — no.** The shared legend at the bottom **overlaps the bottom-left panel's axis tick
labels**, and the legend reverses C and K (see §3). The last panel ("smallest change: N0031") shows
only A and B, no intermediate conditions, so the caption's "whole ladder of conditions" is false for
it. The first panel (N0034) has all eight conditions at the same value on an axis spanning 0.88–0.96,
which looks like a rendering failure until you realise that is the result. The body says the panels
are "one per kind of leaking step"; four kinds are shown and Figure 3 lists ten or eleven.

---

## 5. Where the paper claims more than it shows

1. Results, "Whether the conclusions survive": "...and the verdict on each paper's own stated
   conclusion by criteria fixed before the results were seen." Figure 5d is empty and says
   "not yet adjudicated".
2. Results, "Which step is responsible": "The largest single-step effects come from batch correction
   and from scaling or normalisation fitted across the whole cohort..." Each cell behind this is one
   paper (Figure 3d); batch correction is two.
3. Discussion: "the steps most often treated as harmless housekeeping — normalisation,
   harmonisation, filtering — carry effects comparable with or larger than supervised selection, so
   confining only the selection step is not enough." Same evidence base, stated as practice guidance
   for the field.
4. Abstract: "the difference between them is attributable to the order alone" — contradicted by the
   Methods' inner cross-validation in B.
5. Results, "What the search found": "The dominant reasons for exclusion were not access but design
   and reporting" — the dominant single reason is `OTHER`.
6. Background: "The contribution is the design — reproduce first, then correct one step at a time" —
   no reproduction result (P versus A0) is reported anywhere.
7. Discussion: the dilution mechanism offered for the improvements is not demonstrated for any
   paper.

## Where it claims less than it shows

1. Figure 5c: **147 of 474 method pairs (31%) change order, and ~29% of papers change their best
   method, after correction.** These numbers appear only as a label inside a figure. In a paper
   whose Background asks "whether the comparisons that papers draw their conclusions from ...
   survive the correction", this is the answer to the question, and the text does not state it.
2. Figure 4d: a rank correlation of 0.64 (p = 0.008) between the number of coexisting leakage paths
   and the size of the change. The text says the associations "are not yet estimated".
3. The abstract leads with "a median of 0.0 points", which is the least informative summary of a
   distribution the paper itself calls "strongly right-skewed".

---

## 6. Numbers missing a denominator, a unit, or a referent

- All seven percentages in the direction paragraph (25/69/6, 12/88, 31/56): no denominator.
- "0.72" for site predicting diagnosis: no metric named.
- "916 single-step conditions": total, per paper, or per metric?
- "n = 12" (Fig 3a), "n = 42" (Fig 5b), "n = 4" (Fig 5a): units unstated and mutually unreconcilable.
- Figure 5c's second bar: no fraction printed, while the first bar has one.
- Figure 5b's y-axis: no unit; values exceed 1.
- Figure 4a/b/d: fractions where the text uses points.
- "points" vs "percentage points" are used interchangeably (text: "two points"; Methods: "a band of
  two percentage points"; Figure 2d: "pp").
- "largest 19.0" and "largest 19.6": which paper, which dataset, how many samples? Figure 6
  identifies the 19-point case as N0028, but only by an internal code.
- "58 papers are in the ledger": of what, and where in the cascade?
- 230 reasons against 226 exclusions.
- "spanning 18 fields" against ten fields in Figure 1d.
- 18 rebuilt against n = 16 in every figure.

---

## 7. Buried, and over-prominent

**Buried.** The method-ranking result (§5, "claims less", item 1). If a third of pairwise method
comparisons reverse, that is a finding about the literature's conclusions, not about its decimal
places, and it is the only result in the paper that bears directly on the Background's third
question. It currently exists as a bar label.

**Buried.** The negative-control observation — that correcting a leak can *raise* accuracy because
the leaking variable carries real signal (the 0.72 site effect) — is conceptually the most
interesting thing in the Results and is placed in the second half of a section titled
"Decompositions, and the cases with no corrected analysis", after a dense paragraph about tensor
modes. It is also the one place the paper teaches the reader something they could not have guessed.

**Buried.** Figure 3d's finding that most step × model cells rest on a single paper. That is the
honest limit of the attribution analysis and it appears only as a grid of the digit 1.

**Over-prominent.** The search funnel. 36,619 → 18,509 → 17,329 → 3,271 opens the Results and owns
a panel, but the Methods themselves say "The screen is a way of ordering reading, not a
measurement", and only 280 papers were read. The four large numbers do no inferential work and they
set the reader up to expect a prevalence estimate the paper then (correctly) refuses to give.

**Over-prominent.** The structural tensor case: one paper, excluded from every quantitative summary,
given the longest and hardest paragraph in the Results.

---

## 8. Does the Results order follow the Background's questions?

The Background asks three questions in this order: (i) how far do the numbers move; (ii) which steps
are responsible; (iii) do the papers' comparisons and conclusions survive.

The Results run: search and rebuild → (i) how far → (ii) which step → *what the change travels with*
→ *decompositions and structural cases* → (iii) whether the conclusions survive.

So the order is right in outline but the third question — the one with the most at stake for a
reader, and the one the Background sets up most vividly ("this method beats that one, these features
are biomarkers, this signature predicts survival") — arrives last, after two interpolated sections,
and gets **two sentences, both of which only point at figures, one of which is empty**. Meanwhile
the "what the change travels with" section answers a question the Background never asks and
currently answers it with "not yet" (while its figure answers it with p = 0.008).

The imbalance is visible in line count: the structural/negative-control section is about four times
the length of the section answering question (iii).

---

## 9. Sentences I had to read twice for their grammar, and register slips

Grammar / construction:

- "Twelve full-text queries over six publication periods returned 36,619 records, 18,509 after
  merging on identifier and normalised title and removing reviews, editorials, letters, comments,
  errata and retractions." — the ", 18,509 after" apposition has to carry too much; and "merging on
  identifier and normalised title and removing" runs two unlike verbs through one "and".
- "...and 18 have been rebuilt and evaluated end to end, spanning 18 fields." — "spanning" dangles
  off the wrong noun and the two 18s collide.
- "Conditions of the form C correct one step and leave the rest as published; conditions of the form
  K leave one step as published and correct the rest, which together separate the contribution of
  each step from their joint effect." — "which together" has no single antecedent; also "each
  step ... their joint effect" disagrees in number.
- "A0 reproduces the authors' analysis as closely as their code, environment and split allow,
  including, where they did so, evaluation on synthetic samples." — "where they did so" has no verb
  to refer back to, and "evaluation on synthetic samples" is introduced here and never explained.
- "A held-out cell's feature is a product of entries of the mode factors selected by its own class,
  so choosing the entry is knowing the label, and removing the cell breaks the array's
  rectangularity." — three claims, one sentence, two of them novel.
- "Because the tissue mode has two levels, its factor is a two-by-two orthogonal matrix with one
  positive and one negative entry..." — a 2×2 matrix has four entries.
- "Our reading of the prior literature was assembled by hand after an automated search that missed
  most of the closest work, which is itself a caution about screen-based claims of novelty." — the
  final "which" can attach to the search, the miss, or the whole clause.
- "Areas under curves were computed from the pooled held-out predictions of all folds rather than
  averaged over folds, which for leave-one-out is the only definition available." — the "which"
  attaches to the rejected alternative on first reading.

Register slips into notes or project vocabulary:

- "OTHER 72; DATA_REQUEST 46; NO_CV_METRIC 37; LEAK_ABSENT 34; DATA_NONPUBLIC 24;
  METHOD_UNDERSPECIFIED 7; LEAK_UNCERTAIN 5; RAW_MISSING 5" — database enum values in prose.
- "58 papers are in **the ledger**"; "the study ledger" (availability section); "papers in the
  ledger" (Figure 1c axis) — internal artefact, never introduced.
- "**the plan** fixes a minimum of ten papers per association" — addressed to the project, not the
  reader.
- "This is an interim report: the audit continues, and every number here is regenerated from the
  deposited tables" (abstract) — "regenerated from the deposited tables" is a build-process
  reassurance, not a finding.
- Study codes `N0028`, `P0798`, `P1287`, `S002` and condition codes `C_qnorm`, `K_smote`,
  `C_pergene` printed in figures with no key.
- Figure 3c/d model labels ("KNN k=5 on the 40", "five-PR-lncRNA Cox", "stacking (LR, CB,") are
  working notes, not model names.
- "The analysis code ... **accompany this report**" — placeholder language where a URL belongs.

---

## 10. The five things I would fix before a reader sees this again

1. Figure 6's legend reverses C and K against the Methods. One of the two is wrong, and the figure
   is the only place a reader learns the convention.
2. Figure 4 shows three correlations, one of them significant, in the section whose text says no
   association was estimated.
3. Two figure panels (4c, 5d) are empty, and the body describes 5d as if it contained a result.
4. The paper's n is 18 in the abstract and body, 16 in every figure, 14 in the metric-family
   breakdown, and the reader is never told which is the denominator of the percentages.
5. The exclusion counts sum to 230 against a stated 226, and "18 fields" contradicts the ten fields
   in Figure 1d.

Separately, five figure panels are clipped or overlapping at the edges (Fig 1b tick labels, Fig 1c
right edge, Fig 3b/d right edge, Fig 3a "n = 12", Fig 5b "n = 42", Fig 6 legend). Any one of them
would be caught at proof; together they read as a figure pipeline whose canvas sizes were never
checked.
