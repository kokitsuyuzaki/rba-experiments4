# N0272 — a leak the data can be used to measure, and one it cannot

## The order of operations

> "Data were normalized using the stratified quantile normalization procedure implemented in the
> 'preprocessQuantile' minfi function … a detected batch effect (Slide) was corrected using the
> 'ComBat' method" (Methods > Bioinformatics and statistics)

> "The most variable CpG probes were selected based on their Standard Deviation (SD cutoff: 0.4,
> n = 48,452 probes) among all samples" (Methods > Bioinformatics and statistics)

> "For each comparison, training (80%) and validation (20%) samples were randomly selected by
> maintaining the initial proportion of samples in each hypertension type" (Methods)

Three learned steps, all over the 255 samples, and only then the split. **L2, evidence E1**: the paper
says "among all samples" itself. Figure 1b repeats the number — "the most variable CpG sites
(n = 48,452 with M-Value SD > 0.4)".

## What the deposited data settle

S-BSST831 carries both matrices. `BetaValue_Raw.txt` holds exactly **731,635** probes on 255 samples,
the paper's "731,635 informative CpG sites", and Table S5 gives PA 101, CS 57, PPGL 55, PHT 42, so
EHT = 213 against PHT = 42. Drawing the 80/20 split with `StratifiedShuffleSplit` on
`Hypertension_type` reproduces **Table S7 exactly**: 170 EHT + 34 PHT = 204 training, 43 + 8 = 51
validation.

The chain is confirmed at its tightest point. Taking the authors' own `BetaValue_Normalized.txt`,
converting to M-values and counting probes with SD > 0.4 across all 255 samples gives **48,452** — the
paper's number to the digit. So the filter is M-value SD, the cutoff is 0.4, the scope is all 255
samples, and the matrix it was applied to is the deposited normalised one.

That also measures what each upstream step contributes to the filter. The same count is **203,358** on
the raw matrix, **151,947** after plain quantile normalisation over all 255 samples, and **48,452**
after the authors' normalisation and Slide correction. Roughly a hundred thousand probes owe their
apparent variability to the Slide batch effect.

## The step that cannot be audited

`ComBat` needs the Slide. S-BSST831 contains the two beta matrices and no sample sheet; Table S5 gives
Sample, Hypertension_type, Sex, Age and Enrolling center, and no array or slide identifier. Reason code
**LABEL_MISSING**. The audit therefore runs on two tracks:

* **A_pub / B_pub** on the authors' deposited normalised matrix. Both carry the quantile normalisation
  and the Slide correction over all 255 samples; A_pub applies the probe filter over all 255 as
  published, B_pub fits it on the 204 training samples. **This is the pair the published 0.74 belongs
  to**, and the one step that can still be moved is moved.
* **A / B / C / K** from the raw matrix, with my own quantile normalisation and the probe filter, which
  separates the two movable steps but is missing the Slide correction. Its A − B is a lower bound on
  the full published pipeline's leak.

My `QuantileNorm` is a plain quantile normalisation; minfi's `preprocessQuantile` is stratified by probe
type and genomic region and needs the raw intensities and manifest, which the deposit does not carry.
The two agree to a mean absolute difference of **0.020** beta (median 0.008), and per-probe M-value
standard deviations correlate at **0.82**. The visible difference is that mine forces every sample onto
one distribution exactly, while the authors' leaves a residual spread across samples (0.0061 in the
median, down from 0.0205 raw). Fidelity **F2** for A_pub / B_pub, **F3** for the raw track.

## Results

5 repetitions of the 80/20 split, balanced accuracy as the paper's metric.

| condition | matrix | normalisation | probe filter | bal. acc. | AUROC | sens. | spec. | probes kept |
|---|---|---|---|---|---|---|---|---|
| **A_pub** (published order) | authors' | all 255 (theirs) | all 255 | **0.7490** | 0.9119 | 0.981 | 0.517 | 99 |
| **B_pub** | authors' | all 255 (theirs) | training | **0.7889** | 0.9416 | 0.986 | 0.592 | 98 |
| A | raw | all 255 (mine) | all 255 | 0.6504 | 0.7049 | 0.934 | 0.367 | 55 |
| B | raw | training | training | 0.6200 | 0.6624 | 0.920 | 0.319 | 46 |
| C_qnorm (= K_sdfilter) | raw | training | all 255 | 0.6608 | 0.6763 | 0.930 | 0.392 | 49 |
| C_sdfilter (= K_qnorm) | raw | all 255 | training | 0.6622 | 0.6330 | 0.958 | 0.367 | 48 |
| D (age and sex) | — | — | — | 0.5000 | 0.7272 | 1.000 | 0.000 | — |

**Reproduction.** A_pub gives **0.7490** against the published **0.74**: 0.9 pp, **reproduced** (plan §7).

**The leak, measured where the published number lives.** A_pub − B_pub = **−0.0399 balanced accuracy,
paired bootstrap 95 % interval [−0.3000, +0.0250]**; AUROC −0.0297 [−0.1668, +0.0584]. The point
estimate has the opposite sign to a leak: fitting the probe filter on the training 204 gives a *better*
validation score than fitting it on all 255. Nothing here is inflated by the step the paper states.

**Per-step, on the raw track.** A − B = +0.0305 [−0.1367, +0.2144]. A − C_qnorm = −0.0103
[−0.1916, +0.1778]; A − C_sdfilter = −0.0118 [−0.1587, +0.1144]. Both single-step corrections land on
the wrong side of zero as well, and every interval is some 30 pp wide: with 51 validation samples, 8 of
them PHT, one misclassified control moves balanced accuracy by 6 pp. Interaction
(A − B) − Σ(A − C_i) = +0.0526, which is noise of the same size. The honest statement is that neither
movable step has a detectable effect, in either direction, at this sample size.

**What does matter is the step that cannot be moved.** A_pub (0.7490) against A (0.6504) is 10 pp of
balanced accuracy and 21 pp of AUROC, and the only differences between them are the Slide ComBat
correction and stratified-versus-plain quantile normalisation. The discriminative signal in this dataset
sits behind a correction whose batch labels were never deposited, so whether *that* step leaks cannot be
tested at all. It is fitted over all 255 samples in the paper, which makes it an L2 path by the same
argument as the other two; it is classified, quoted and left unmeasured.

**Baseline.** Age and sex (condition D) give balanced accuracy 0.500 — they call every sample EHT — but
AUROC 0.727, slightly above A's 0.705. On the raw track the methylome adds nothing to age and sex by
AUROC; on the authors' normalised matrix it adds 18 pp.

## Boruta

Table S8 points at scikit-learn-contrib/boruta_py with `RandomForestClassifier(n_jobs=-1,
class_weight='balanced', max_depth=5, bootstrap=True, criterion='gini')`, `n_estimator='auto'`,
`max_iter=5000`, `random_state=0`, and the paper reports **135** pre-selected probes for EHT vs PHT.
Two departures, both for compute and both identical in every condition:

* `n_estimator='auto'` resolves through BorutaPy's rule `int(100 · 2p / (√(2p) · max_depth))` to **6,225**
  trees on 48,452 probes and **11,013** on the 151,619 the raw track leaves; a fixed **500** is used.
* `max_iter` is **20**, not 5,000. BorutaPy stops early only when every probe is decided, and with 204
  samples against 48,452 probes almost all stay tentative, so the search would not terminate within this
  audit's budget. After 20 rounds fold 1 of A_pub has 0 confirmed and 99 tentative probes, and those 99
  are what the model receives.

The selection is therefore weaker than the authors': 99 probes against 135. It still lands in the right
place — **6 of the 11 probes Table S4 lists for "EHT vs PHT LR"** (cg00276040, cg07219314, cg10864924,
cg11334870, cg21839504, cg25901000) are among the 99, and all 11 are present in the matrix.

## Not done, and why

* **LABEL_MISSING.** The ComBat Slide correction: no sample sheet, no Slide. A_pub / B_pub inherit it
  from the authors' matrix; A / B / C / K do without it.
* **METHOD_UNDERSPECIFIED.** The Methods describe the published classifier as "Logistic Regression (LR)
  with Fast Correlation-Based Filter (FCBF) using the orange toolbox"; Table S9 parameterises only the
  regularisation (Ridge L2) and C = 1.0, and gives nothing for the FCBF. The model here is
  `LogisticRegression(penalty="l2", C=1.0)` on Boruta's output, without the FCBF stage.
* **COMPUTE.** 5 repetitions rather than 20, and the two Boruta departures above. One repetition of the
  four raw-track condition sets took 20-55 minutes of wall time at 4 workers on a machine at load
  100-250.
* **Data integrity.** The BioStudies FIRE endpoint spliced a `ConnectionClosedException` document into
  the middle of three data lines of `BetaValue_Normalized.txt`, on two independent downloads, with a
  byte count that still matched Content-Length. `prepare.py` drops those three probes and counts them,
  so the normalised matrix carries 731,632 of 731,635. `BetaValue_Raw.txt` contains none.
* Only the EHT-vs-PHT comparison is audited, the one the brief names. CS, PA and PPGL versus PHT (0.95,
  0.88, 0.83) use the same order of operations and are not rerun.
* The up- and down-sampling experiments of Fig. S3 are not reproduced.

## Conclusion verdict

**Inconclusive**, by plan §9 applied from the top. A_pub reproduces the published value to 0.9 pp, so
the first branch of the Inconclusive clause does not fire — but the second does: the A_pub − B_pub
interval for balanced accuracy is [−0.3000, +0.0250], **32.5 pp wide and containing zero**, against the
plan's 20 pp limit. The audit cannot say what the stated leak was worth here, in either direction.

That is the honest reading of this dataset rather than a technicality. The validation set is 51 samples,
8 of them PHT, so one misclassified control moves balanced accuracy by 6 pp, and bootstrapping each
condition on its own (`studies/N0272/chance.py`) puts **A_pub itself at 0.7485 [0.4894, 1.0000]** — the
published condition's interval contains 0.5. B_pub is 0.7885 [0.5509, 1.0000]. What can be said is
narrower than a verdict: the published 0.74 reproduces, the point estimate moves *up* when the probe
filter is fitted on the training samples only, and nothing in the comparison is resolved at this sample
size.

What the audit cannot reach at all is the ComBat correction by Slide. It is fitted over all 255 samples,
it is worth about 10 pp of balanced accuracy here (A_pub 0.7490 against A 0.6504), and the labels needed
to refit it inside a fold were never deposited.

## Paths

`studies/N0272/prepare.py`, `studies/N0272/pipeline.py`, `studies/N0272/run.py`,
`studies/N0272/results.json`, `studies/N0272/downloads.tsv`, `tests/test_N0272.py`,
`studies/N0272/chance.py`, `studies/N0272/chance.json`, `results/reproduction/N0272_metrics.tsv`,
`results/predictions/N0272.tsv.gz`, and the intermediates
under `/data/rba4/processed/N0272/`.
