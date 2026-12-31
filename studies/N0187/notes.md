# N0187 — what the reproduction shows

## The dataset and what reproduces

The bulk half of this paper classifies lesional against non-lesional atopic-dermatitis skin in **GSE121212**.
The deposited counts parse to 147 samples × 31,364 genes, and the series matrix carries both labels the
analysis needs: `patient's condition` (AD 54, PSO 55, CTRL 38) and `skin type` (lesional 49, non-lesional 54,
healthy 38, chronic_lesion 6). The atopic-dermatitis block is **21 lesional, 27 non-lesional and 6
chronic_lesion**; the six chronic lesions belong to patients AD_032–AD_037, who contribute no lesional sample,
and **21 patients contribute both** a lesional and a non-lesional sample. The paper reports "lesional (n = 20)
and non-lesional (n = 27) samples; 20 patients contributed both", which is one lesional sample short of the
public record, and it does not say which one. This audit keeps all 21 and records the discrepancy. The
`drop_one_lesional_diagnostic` block of `results.json` tries each of the 21 possible drops and asks which best
reproduces the authors' own 29 candidate genes; the answer ties across many choices (28 of 29 recovered, 76
genes screened, in every case), so the sample cannot be identified and the assumption stands.

The paper's supplementary archive, fetched from the publisher's public `/s1` endpoint, makes every
intermediate count of the cascade checkable: **Supplementary Table S2** lists the 134-gene AD-associated set,
marks the **29** that became candidate features in Figure 7A and the **14** the LASSO retained in Figures 7D–8.
129 of the 134 are in the reconstructed matrix, and all 29 candidates and all 14 LASSO features are among them.

The cascade has the paper's shape but is considerably more permissive here:

| step | published | here |
|---|---|---|
| AD-associated gene set | 134 | 129 present in the matrix |
| candidate features (differentially expressed, lesional vs non-lesional) | 29 | 80 |
| features retained by LASSO | 14 | 16 |

28 of the paper's 29 candidates are inside the 80 (PPARG, the 29th, does not reach *P* < 0.05 on log2(CPM+1)),
and 5 of its 14 LASSO features are among the 16 (Jaccard 0.20). The paper names neither the test behind
"differed significantly", nor the penalty rule, nor its normalisation, so a looser screen is the expected
consequence of filling those gaps with a moderated *t* test at *P* < 0.05, `cv.glmnet`-style binomial deviance,
and log2(CPM + 1). Fidelity is therefore **F3**.

Despite that, the reported performance reproduces. There is **no separate A0 condition**: the paper resamples
nothing, evaluates no synthetic sample, and its "held-out test set (30%; n = 14)" is exactly the evaluation set
of condition A. Over 20 repeated 70:30 splits condition A gives **AUROC 0.9955** (SD 0.011) and **accuracy
0.963** against the published **0.98** and **0.93** — differences of 1.6 pp and 3.3 pp, `reproduced` by the rule
in `analysis_plan` §7.

## What the leak is

Classification **L1**, evidence **E1**, and the authors say it themselves three times. Methods §2.6:

> "Genes from the AD-associated gene set that differed significantly between lesional and non-lesional samples
> were used as candidate features."

> "LASSO logistic regression with cross-validated selection of the penalty parameter was used to select a
> reduced feature set. Samples were then randomly divided into a training set (70%; n = 33) and a held-out test
> set (30%; n = 14; 6 lesional and 8 non-lesional samples)."

> "LASSO selection was performed on the full dataset before the split, and samples were allocated at random
> without grouping by patient."

and Results §3.7:

> "In the held-out test set (n = 14; 6 lesional and 8 non-lesional samples), AUC values ranged from
> approximately 0.70 to 0.98 (likely optimistic estimates, as LASSO feature selection preceded the
> training–test split and paired lesional and non-lesional samples from the same patients may span both
> partitions; Figure 7F)".

Both selection steps use the lesional/non-lesional label of every sample, including the 14 that are later
scored. The 134-gene set itself is a fixed external reference (GeneCards, OMIM, DisGeNET, TCMSP,
SwissTargetPrediction, SuperPred) assembled before this analysis and is **not** part of the leak, and neither
are the single-cell steps, which feed only the candidate list, nor the NMF, which never enters the classifier.

## What the correction costs

20 repeated 70:30 splits, the same samples, folds, seeds, model (unpenalised logistic regression, the paper's
caret `glm`, no tuned parameter in any arm) and metric in every condition. 15 real samples are scored per
repetition.

| condition | AUROC | accuracy | features kept (median) | Jaccard with the all-sample set |
|---|---|---|---|---|
| A — the paper's order | **0.9955** | 0.963 | 16 (always the same 16) | 1.00 |
| B — both steps inside the training 70 % | **0.9473** | 0.870 | 12 (8–22) | 0.12 |
| C_de — only the screen corrected | 0.9973 | 0.957 | 14 (13–16) | 0.14 |
| C_lasso — only the LASSO corrected | 0.9393 | 0.847 | 12 (8–26) | 0.42 |
| K_de — only the screen still outside | 0.9393 | 0.847 | 12 (8–26) | 0.42 |
| K_lasso — only the LASSO still outside | 0.9973 | 0.957 | 14 (13–16) | 0.14 |

With exactly two fitted steps, C_de and K_lasso are the same condition (only the LASSO leaks) and C_lasso and
K_de are the same condition (only the screen leaks); the rows are listed in both forms because the plan's
condition table asks for both, and their agreement is a consistency check, not a second measurement.

Sample-level paired bootstrap, 1000 draws across the 20 repetitions:

| comparison | AUROC difference | 95 % interval |
|---|---|---|
| A − B | **+4.82 pp** | 0.0 to +26.8 |
| A − C_de (screen corrected) | −0.18 pp | −4.57 to +2.31 |
| A − C_lasso (LASSO corrected) | +5.63 pp | 0.0 to +27.8 |
| K_de − B | −0.80 pp | −10.7 to +5.56 |
| K_lasso − B | +5.00 pp | 0.0 to +27.3 |

and on accuracy, A − B = +9.33 pp (0.0 to +33.3).

**The LASSO step is the whole effect.** Correcting the screen alone leaves A where it was, to within 0.2 pp;
correcting the LASSO alone reproduces B to within 0.8 pp. The interaction term,
(A−B) − (A−C_de) − (A−C_lasso), is −0.63 pp. The reason is visible in the last column of the table: the 16
genes chosen on all 48 samples are reproduced identically in every repetition in which the LASSO stays outside
the fold (Jaccard 1.00), while a LASSO fitted inside the training 70 % overlaps that reference set at a
**Jaccard of 0.12**. The published 14-gene signature is not a stable property of this cohort; it is a property
of these particular 48 samples, and SELE, TOP2A and IRF1 are ranked by SHAP inside a feature set the held-out
samples helped choose.

Two further arms, each reported separately in `results.json`:

* **Candidate set fixed to the authors' own 29 genes** (Supplementary Table S2), which removes the screen from
  the comparison and pins the LASSO's input to the paper's: A 0.9723, B 0.9402, difference +3.21 pp
  (−3.57 to +19.7). The same direction, smaller, because 29 genes leave the LASSO much less room to overfit
  than 80 do.
* **Patient-grouped 70:30 splits**, since 21 patients contribute both samples: A 0.9936, B 0.9461, difference
  +4.74 pp (−0.0 to +25.5). Keeping a patient's two biopsies on the same side of the split changes nothing
  about the size of the leakage effect, so the two problems the authors flag are separable — this one is not
  driving the other.

## Reading

The verdict by `analysis_plan` §9, applying its clauses in order, is **Inconclusive**. A0 reproduced, so clause
1 does not fire; clause 2 does, because the 95 % interval of Delta spans 26.8 pp — more than the plan's 20 pp —
and touches zero at its lower limit. With 15 held-out samples per repetition, of which 6–7 are lesional, a
single AUROC estimate moves in steps of about 3 pp and no narrower statement can be extracted from this cohort.

That is not the same as "no effect". The point estimate is a 4.8 pp drop in AUROC and a 9.3 pp drop in
accuracy; every one of the six conditions lines up with a single step carrying all of it; and the instability of
the selected gene set under honest folds (Jaccard 0.12) is a direct measurement that does not depend on the
test set at all. The authors predicted the direction themselves and called their own estimates "likely
optimistic"; this audit puts +4.8 pp AUROC on that prediction, attributes it to the LASSO rather than to the
differential-expression screen or to the patient pairing, and says plainly that 14 held-out samples cannot
settle the magnitude. Their own framing of the study as "hypothesis-generating", and of SELE, TOP2A and IRF1 as
"candidate discriminatory genes and not as validated biomarkers", survives this audit unchanged.
