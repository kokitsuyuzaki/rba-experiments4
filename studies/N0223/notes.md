# N0223 — a narrow leak, a signature that cannot be rederived, and sixteen deaths

## The claim

> "ROC analysis was conducted to evaluate the predictive accuracy of the risk score and the areas under
> the ROC curve (AUC) were 0.829 for 3 year, 0.716 for 5 year, and 0.721 for 10 year"
> (Results > Construction of immune-related eRNAs risk signature)

and, for the value this audit pre-registered as primary,

> "The ROC analysis showed that the risk signature exhibited a reliable predictive capability
> (AUC = 0.813 in 3 year, 0.819 in 5 year and 0.824 in 10 year)"
> (Results > Validation the risk signature in total cohort)

A nine-gene LASSO-Cox risk score over "immune-related eRNAs" in TCGA thyroid carcinoma. The candidate pool
is built from every sample before the cohort is split; the coefficients are fitted on the training half
only.

## A quotation that had to be withdrawn

The triage `meta.yaml` for this study carried, under `leakage.quotes`, attributed to "Materials and methods
> Identification of immune-related eRNAs":

> "The eRNAs related to immune cell infiltration were screened by WGCNA, and the differentially expressed
> eRNAs between tumor and normal samples were identified."

**That sentence is not in the paper.** It does not appear in `/data/rba4/raw/fulltext/PMC9549686.xml.gz`
under any section, and it misdescribes the method besides: WGCNA is run on the 362 differentially expressed
immune genes, not on the eRNAs, and the eRNAs reach the pool through a Pearson correlation against those
genes, not through WGCNA. It was a paraphrase set in quotation marks. It has been removed; the eight quotes
now in `meta.yaml` were each re-extracted from the XML with their true section headings, and
`meta.yaml:leakage.quote_corrected` records the withdrawal. Everything else in this file was checked the
same way.

## What actually crosses the split

Three steps run before the 1:1 split:

* **DE** — tumour-versus-normal differential expression over all samples, `|log2FC| > 1`, FDR < 0.05,
  3451 DEGs, intersected with ImmPort and InnateDB to 362 DE-IRGs. **L1**: it uses a label, and it uses
  every held-out patient's.
* **WGCNA** — on those 362, giving "two gene modules (turquoise and grey modules)", of which grey is kept.
* **CORR** — Pearson correlation of the 1565 retrieved eRNAs against the 271 surviving genes, `|R| > 0.4`,
  `p < 0.001`, giving the **125 immune-related eRNAs**. **L2**: expression only, but every sample's.

Only then: "All patients were randomly divided into a training cohort (n=251) and a validation cohort
(n=251) at 1:1 ratio", univariate Cox at p < 0.05 inside the training half (16 eRNAs), LASSO-Cox inside the
training half (9 genes). Evidence level **E2** — the text never states the scope; it follows from the order
of the sections, and from the split section naming the Cox and LASSO steps as the ones confined to training.

It is worth being exact about how narrow this is, because it would be easy to overstate. **The label the DE
step leaks is not the outcome.** The outcome is overall survival among the tumours; the DE step uses
tumour-versus-normal status. What crosses the split is which genes are *eligible*, not any patient's
survival. The two steps that touch survival are confined to the training half, as the paper says, and
nothing found here contradicts that.

Two observations that are not leak classes but belong in the record:

* **The headline 0.813 is partly in-sample.** It is the *total* cohort value, and the total cohort contains
  the 251 training patients whose data fitted the coefficients. That is the simplest explanation for why it
  sits above the test-cohort 0.764 at the same horizon.
* **"Grey" is WGCNA's unassigned pile.** With only two modules reported on 362 genes, selecting "the grey
  module" as the THCA-specific module means keeping the 271 genes WGCNA could not assign to the turquoise
  one. The paper gives grey a correlation of r = 0.62, p = 1e-62 with tumour status, which is unsurprising
  for a set drawn from genes already selected for differential expression against normal tissue.

## Sixteen deaths

`prepare.py` reproduces the cohort to within two patients: **504** primary tumours with a positive overall
survival time, one sample per patient, against Table 1's 502 (251 + 251); and 572 deposited samples (505
primary, 8 metastatic, 59 normal) against the DE set's "510 THCA samples and 58 normal samples".

The cohort carries **16 deaths**, 11 of them inside three years. Every number in this paper — three AUCs in
each of three cohorts, a univariate screen over 125 candidates, a LASSO fit, a nomogram — rests on those 16
events, about 8 per half. A univariate Cox screen at p < 0.05 over 125 candidates expects 6.25 passes by
chance alone; the paper reports 16. That is the structural fact behind everything below, and it is not a
leakage finding: it is the reason the estimates in either arm are fragile.

## What could not be rebuilt

The pool step operates on the expression matrix of **1584 PreSTIGE eRNAs, 1565 of them retrieved**. That
list is external and fixed — not itself a leak — but it is needed to rebuild the pool, and it is not
obtainable here. The trail is:

`N0223` → ref 22, Cai et al. 2021 (PMC8226176) → its own citation, Gu et al. 2019 (PMC6468641) →
**Vucicevic et al. 2015 (PMC4614992)**, whose Supplementary Materials zip `kccy-14-02-977641-s001.zip`
holds the 2,695 long ncRNAs overlapping PreSTIGE-predicted tissue-specific enhancers.

PMC's file server answers automated requests for that zip with a `Checking your browser - reCAPTCHA` page.
The Europe PMC `supplementaryFiles` endpoint returns HTTP 500 for every identifier tried, this paper's own
included. The article is not in the PMC Open Access subset, so it is not on the FTP mirror either. Bypassing
a bot check is outside what this audit may do. The paper's own Additional files are no help: they are two
TIFF figures, the qRT-PCR primers and the high-versus-low-risk DEG table.

The other two external lists go the same way. **ImmPort**'s gene lists are behind a registration wall, and
this audit may not create accounts or log in. Every **InnateDB** download path tried returned 404.

So all three of the gene lists the candidate pool is built from are unavailable, and the paper's own pool
cannot be reconstructed. Reason code **RAW_MISSING**, scoped to the only leaking steps this paper has.

## What was done instead, and labelled as such

Two things can still be measured.

**A0 needs no universe at all.** The paper's nine genes and its nine published coefficients, applied to the
deposited matrix and scored on the whole cohort exactly as the headline value was:

| | 3 year | 5 year | 10 year | C-index |
|---|---|---|---|---|
| **A0, published genes and coefficients** | **0.7467** | 0.7554 | 0.7676 | 0.7302 |
| published, total cohort | 0.813 | 0.819 | 0.824 | — |
| shortfall | 6.6 pp | 6.4 pp | 5.6 pp | — |

**`partial`** by plan §7 (5 pp for `reproduced`, 10 pp for `partial`). A consistent ~6 pp offset at all
three horizons, not a disagreement about shape. Nothing was tuned to close it. The likeliest cause is the
normalisation, which the paper never names ("RNA sequencing transcriptome data ... downloaded from TCGA");
the one check that would have tested it, the Xena TPM matrix, returned HTTP 429 on every attempt while four
sibling studies were pulling from the same hub, so it is recorded as not done rather than guessed at.

**The mechanism can be measured on a declared surrogate.** Both arms are given the identical universe and
the identical immune set, so the A-versus-B contrast stays well posed; what a surrogate costs is
comparability with the published pool and signature, not the validity of the comparison. Fixed before any
condition was run (`studies/N0223/surrogate.py`):

* universe — GENCODE v36 `gene_type == "lncRNA"`, 16,901 genes. Five of the nine published genes are lncRNA
  and fall inside it; FAAHP1 and TP73-AS1 are pseudogenes, TMEM184A and IQANK1 protein-coding, so four
  do not.
* immune set — the 1,886 matrix genes annotated to GO:0002376 "immune system process" or any of its 662
  descendants. This stand-in lands close to the paper's own count: **281** differentially expressed immune
  genes here against its 362.

## Results on the surrogate

20 repeated 1:1 unstratified splits of the same 504 patients; identical folds, seeds, Cox screen, LASSO grid
and metric in every condition; the metric is the paper's own, survivalROC's `method = "KM"` time-dependent
AUC, reimplemented in `pipeline.py:td_auc` and cross-checked against scikit-survival's Uno estimator. The
59 normals, 8 metastatic samples and second vials sit in the fitting set of every condition in both arms:
they have no survival time, so they cannot carry a test patient's outcome, and the DE step cannot run
without the normals.

| condition | DE fitted on | CORR fitted on | AUC 3y | AUC 5y | AUC 10y | C-index | features |
|---|---|---|---|---|---|---|---|
| **A** (paper's order) | all | all | **0.5457** | 0.5232 | 0.5209 | 0.5962 | 194.6 |
| **B** (both in fold) | train | train | **0.5749** | 0.5506 | 0.5417 | 0.6156 | 196.3 |
| C_de (= K_corr) | train | all | 0.5453 | 0.5265 | 0.5248 | 0.5986 | 194.5 |
| C_corr (= K_de) | all | train | 0.5742 | 0.5567 | 0.5465 | 0.6122 | 196.4 |
| D (published 9 genes and coefficients) | — | — | **0.7725** | 0.7591 | 0.7684 | 0.7722 | 9 |

**A − B = −0.0292 at three years, 95 % interval [−0.0592, +0.0044]** (C-index −0.0194 [−0.0455, +0.0067]).
The sign is negative: confining both pool steps to the training half makes the arm *slightly better*, not
worse. The magnitude is 2.9 pp, just outside the plan's 2 pp no-change band and inside its 5 pp sensitivity
bound, and the interval contains zero.

Per step, against A at three years:

* **A − C_de = +0.0004 [−0.0022, +0.0039]** — moving the differential expression into the fold changes
  nothing at all. The step that leaks a *label* is worth zero, which is what the mechanism predicts: the
  label it leaks is tumour-versus-normal, and the outcome is survival.
* **A − C_corr = −0.0285 [−0.0548, −0.0002]** — the correlation step carries the whole of the (small,
  negative) difference, and at three years its interval just excludes zero. **The step that carries the
  effect is the eRNA-to-immune-gene correlation**, and it carries it in the direction of the leak very
  slightly *hurting*: fitting the correlation on every sample makes the eventual risk score marginally
  worse than fitting it inside the training half.

Interaction, (A − B) − Σ(A − C_i) = −0.0292 − (−0.0281) = **−0.0011**: additive to within a tenth of a
point, which is unsurprising when neither path does anything.

## The surrogate's own limit, stated plainly

Condition **D** is the honest check on all of this. The paper's nine genes with its own coefficients score
**0.7725** on the very same held-out halves, while the rebuilt pipeline reaches 0.546 (A) and 0.575 (B) —
both near chance. A surrogate universe that excludes four of the nine published genes cannot rediscover the
published signature, and it does not. So the A-versus-B numbers above are evidence about the *mechanism* —
that pool construction before the split neither helps nor hurts survival prediction here — and not a verdict
on the paper's reported performance.

The selection is also unstable in a way worth recording, and the instability is not the leak's doing.
Jaccard overlap of the candidate pool and of the genes the Cox screen then keeps, between splits and
against the all-sample selection:

| condition | pool, between splits | pool, vs all-sample pool | Cox selection, between splits | Cox selection, vs all-sample |
|---|---|---|---|---|
| A | **1.000** | **1.000** | 0.097 | 0.182 |
| B | 0.841 | 0.867 | 0.083 | 0.162 |
| C_de | 0.985 | 0.990 | 0.096 | 0.181 |
| C_corr | 0.842 | 0.870 | 0.084 | 0.162 |

A's two 1.000s are the internal check that the scopes do what they claim: a pool fitted on every sample is
bit-identical across all 20 splits and identical to the all-sample pool, while B's moves (0.84) because it
is refitted inside each training half. The pool size follows the same pattern — 5,566 genes in A in every
split, 5,714 to 6,150 in B.

The interesting column is the fourth-from-last. **Even with an identical, perfectly stable pool, the 200
genes the univariate Cox screen keeps overlap between splits at a Jaccard of only 0.097.** Correcting the
leak barely changes that (0.083). The downstream selection is close to arbitrary in *both* arms, and the
cause is not leakage: it is 16 events. This is the same instability the paper's own 125 → 16 screen would
have had, and it is why fixing a nine-gene signature from one draw of one split is fragile regardless of
where the pool was fitted.

## One implementation note

`pipeline.py:td_auc` reimplements survivalROC's `method = "KM"`, and the first version of it was wrong: it
re-sorted the curve's points by false-positive rate before integrating, which for a marker that separates
the groups perfectly joins the wrong pair of the several cutoffs sitting at the same fp and cuts the corner
off the curve. `tests/test_N0223.py` caught it — a perfect marker scored 0.90 instead of 1.00. The points
are in threshold order already, which walks the curve monotonically, so the fix was to stop re-sorting. The
test now pins the metric to an exact reference: with no censoring before the horizon the cumulative/dynamic
AUC must equal `roc_auc_score` on the binary label `T <= t`, and it does to within 0.02 over ten random
cohorts at three horizons each, with the perfect and perfectly inverted markers giving exactly 1 and 0.
Every number above was recomputed after the fix; on 504 patients with no tied marker values the correction
moved the AUCs by at most 0.001, but the metric is now verified rather than assumed.

## Reproduction verdict

**`partial`.** A0 = 0.7467 against the published 0.813 at three years, a 6.6 pp shortfall; 6.4 pp and 5.6 pp
at five and ten years. Inside plan §7's 10 pp band for `partial`, outside its 5 pp band for `reproduced`.

## Conclusion verdict

**Not assessable**, by plan §9 applied from the top.

* *Not assessable* — **this is the verdict.** The paper's own candidate pool cannot be recomputed: all three
  external gene lists it is built from are unobtainable here, one behind a captcha and one behind a
  registration wall and one simply gone. Plan §3 makes obtaining "the input and the labels upstream of the
  step in question" an eligibility condition, and this study fails it for its only leaking step. The
  quantity this audit exists to measure was never computed on the paper's pipeline.

The later clauses are not reached, and should not be read off the surrogate. For the record, had they been
applied to the surrogate run they would have returned *Maintained* — A0 is `partial` and not
`not_reproduced`; the A − B interval is 6.4 pp wide, far inside the 20 pp Inconclusive bound; the Reversed
test cannot fire because A is itself at chance, so its lower bound was never above it; and Δ is negative, so
Attenuated cannot fire either. Reporting "Maintained" would be the wrong message by a wide margin, because
what it would be describing is a pipeline that never reproduced the finding in *either* arm. That is the
reason the verdict stops at the first clause rather than running to the last.

Nothing here impugns the published signature itself: with the published genes and coefficients the score
does separate patients, at a C-index of 0.73 on all 504 and 0.77 on the held-out halves. What could not be
checked is whether the procedure that produced those nine genes would produce them again, and whether the
pool's exposure to the held-out half mattered when it did.

## Not done, and why

* **RAW_MISSING / the eRNA universe and both immune gene lists.** As above. This is the reason the
  conclusion verdict is Not assessable and the reason the conditions ran on a surrogate.
* **DATA_LINK_DEAD / the normalisation check.** `TCGA-THCA.star_tpm.tsv.gz` answers HEAD with 200 but every
  GET returned HTTP 429 from the Xena hub across repeated attempts with backoff, so whether the authors used
  TPM rather than log2 counts — the most likely explanation for A0's 6.6 pp gap — is untested.
  `downloads.tsv` keeps the attempt with status `FAILED` rather than dropping the row.
* **METHOD_UNDERSPECIFIED / WGCNA and the split.** The WGCNA step is omitted: its effect is to narrow 362
  genes to 271, the chosen module is WGCNA's unassigned remainder, and with the surrogate immune set the
  module assignment would not correspond to the paper's in any case. The authors' own 251/251 partition is
  not published, so no condition reproduces their exact split; all 20 repetitions are fresh draws.
* **limma.** Replaced by Welch's t with BH adjustment from `rba4.steps`, which gives 5127 DEGs where the
  paper reports 3451. Recorded as an assumption, applied identically in every condition.
* **The Cox screen is capped at 200 genes** so the LASSO always receives a finite matrix. On the surrogate
  universe the cap binds in nearly every split — the pool is 5,566 genes where the paper's is 125 — and it
  applies identically to every condition. It is a property of the surrogate, not of the paper.
* **Not audited at all:** the qRT-PCR validation in 62 paired tissues (material not deposited anywhere), the
  CIBERSORT / ESTIMATE / ssGSEA / immunophenoscore analyses (descriptive, no prediction metric), and the
  nomogram (fitted and calibrated on the total cohort).

## Paths

`studies/N0223/prepare.py`, `studies/N0223/surrogate.py`, `studies/N0223/pipeline.py`,
`studies/N0223/run.py`, `studies/N0223/results.json`, `studies/N0223/condition_table.tsv`,
`studies/N0223/meta.yaml`, `tests/test_N0223.py`, `results/reproduction/N0223_metrics.tsv`,
`results/predictions/N0223.tsv.gz`, and the intermediates under `/data/rba4/processed/N0223/`.
