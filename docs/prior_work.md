# Prior work: what is already known, and what would remain novel

Compiled 2026-12-31 for the RBA4 manuscript. Every bibliographic detail below was checked at first hand:
each DOI was resolved through the Crossref works API and the returned title, authors, journal, volume,
issue and pages or article number were compared with the entry; content claims come from the abstract or
full text read through Europe PMC, NCBI efetch (`db=pmc`), arXiv, or the publisher's own page.
BibTeX for everything cited here is in `manuscript/references.bib`; the machine-readable comparison table
is `results/tables/prior_work.tsv` (42 rows, 15 columns). Where a source could not be read in full, this
document says so instead of asserting a number.

Three sources are deliberately **cited for their existence only**, because their text could not be
retrieved: @robertsd2017 (Ecography; Wiley, not indexed in PubMed or Europe PMC; the deposited abstract
contains no numbers), @stock2023 (Nature Ecology & Evolution; no abstract deposited), and @ludwig2023
(Global Ecology and Biogeography). No quantitative claim is attributed to any of them.

---

## 1. The verdict, stated plainly

**No equivalent study exists.** No published work in the life sciences has taken a body of published
machine-learning papers, reproduced each paper's reported performance, then refitted that paper's own
preprocessing, feature selection and dimension reduction inside the cross-validation and reported what
happened to the performance, the method ranking and the paper's conclusion. That exact design has not
been done in biology, medicine, neuroimaging, chemistry, agriculture or ecology.

**But the components all exist, several of them at larger scale than this project has so far achieved,
and the headline finding is not news.** That leakage of this kind inflates reported performance is
established beyond dispute and has been since @ambroise2002 and @simon2003; that it is widespread in
published life-science work has been documented repeatedly and at scale [@kriegeskorte2009; @dupuy2007;
@wen2020; @roberts2021; @young2025; @tegenaw2026]; that correcting it can reverse a field's ranking
claims has been shown in political science [@kapoor2023], in recommender systems [@dacrema2019], in
protein–protein interaction prediction [@bernett2024ppi], in virtual screening [@chen2019], in NMR
structure elucidation [@zhang2026nmr], and in preterm-birth prediction from biosignals [@vandewiele2021].
The manuscript cannot claim to discover any of that. What is unclaimed is the specific measurement.

The five nearest existing studies, in order of closeness, are set out in §4. The honest statement of
contribution is in §5, and §6 lists the conditions under which this project would stop being novel.

---

## 2. The classics, verified at first hand

### Ambroise & McLachlan 2002
**Selection bias in gene extraction on the basis of microarray gene-expression data.** Christophe Ambroise
and Geoffrey J. McLachlan. *Proceedings of the National Academy of Sciences* **99**(10):6562–6566, 2002.
doi:10.1073/pnas.102102699 (PMID 11983868, PMC124442). [@ambroise2002]

Not a survey. It is a methods demonstration on **two published microarray datasets** — the colon data of
Alon et al. and the leukaemia data of Golub et al. — plus a no-information control built by randomly
permuting the colon class labels 20 times. Two pipelines: a linear-kernel SVM with recursive feature
elimination, and Fisher's linear discriminant with sequential forward selection. The paper shows that the
error estimate collapses when gene selection is performed *inside* the resampling rather than once on all
samples: on the colon data the internal leave-one-out error is optimised at 6.5% for three genes while the
external 10-fold error is about 15% beyond seven genes; on the leukaemia data the internal LOOCV error is
zero for three selected genes while the external 10-fold and bootstrap estimates are about 5%; and on the
permuted-label colon data, where no signal exists, the internal estimate is close to zero for a subset of
128 genes while the corrected `CV10E` and `B.632+` estimates lie between 0.40 and 0.45. The
recommendations — 10-fold rather than leave-one-out, and the `.632+` bootstrap for overfitted rules — are
the paper's practical output. No published pipeline was rerun and no paper's conclusion was re-derived;
the target is a claim then circulating in the literature, that a handful of genes can give negligible
error. (The PMC record is PDF-only; the full text was read through the PMC article page.)

### Varma & Simon 2006
**Bias in error estimation when using cross-validation for model selection.** Sudhir Varma and Richard
Simon. *BMC Bioinformatics* **7**:91 (article number 91), 2006. doi:10.1186/1471-2105-7-91
(PMID 16504092, PMC1397873). [@varma2006]

**Pure simulation. No real data, no published papers.** At least 1000 datasets of 40 samples (20 per
class) by 6000 synthetic gene expressions were generated, in a "null" version with no differential
expression and a "non-null" version with 10 of 6000 genes shifted by one unit. Two classifiers: shrunken
centroids tuned by 10-fold CV, and an SVM tuned by LOOCV. The result is that using the cross-validated
error of a classifier *that was itself tuned by cross-validation* is substantially biased: on null data,
where the true error is 50%, the CV error estimate of the tuned shrunken centroid was below 30% in 18.5%
of datasets and that of the tuned SVM in 38%, and the mean CV error estimate was 37.8% against a mean true
error of 50%; performance on independent test data was no better than chance. A nested CV procedure, with
tuning in an inner loop, brought the estimate close to the independent test estimate for both classifiers
and both data distributions. This is the canonical reference for *model-selection* leakage specifically —
condition B's inner loop in `docs/analysis_plan.md` §2 exists because of this paper.

### Kriegeskorte, Simmons, Bellgowan & Baker 2009
**Circular analysis in systems neuroscience: the dangers of double dipping.** *Nature Neuroscience*
**12**(5):535–540, 2009. doi:10.1038/nn.2303 (PMID 19396166, PMC2841687). [@kriegeskorte2009]

Two things in one paper. First, a **survey**: the authors examined every fMRI study published in 2008 in
*Nature*, *Science*, *Nature Neuroscience*, *Neuron* and the *Journal of Neuroscience* — "Of these 134
fMRI papers, 42% (57 papers) contained at least one nonindependent selective analysis", with a further
14% (20 papers) giving insufficient methodological detail to judge. Second, a **demonstration**: widely
used univariate activation analyses and multivariate pattern-information analyses were applied to noise
data known not to contain the effects in question, and produced spurious effects in both. Nothing was
reanalysed — the surveyed papers' reported numbers were tabulated, not recomputed. The contribution is the
general principle (selection and selective analysis on the same data distort descriptive statistics and
invalidate inference whenever the result statistic is not independent of the selection criterion under the
null) and a policy for avoiding it.

### Moscovich & Rosset 2022
**On the cross-validation bias due to unsupervised preprocessing.** Amit Moscovich and Saharon Rosset.
*Journal of the Royal Statistical Society Series B: Statistical Methodology* **84**(4):1474–1502, 2022.
doi:10.1111/rssb.12537. Preprint arXiv:1901.08974, which carries this DOI and journal reference.
[@moscovich2022]

**Theory plus simulation; one real dataset used only as a resampling source.** Three preprocessing
procedures applied before a regression analysis: variance-based feature selection, grouping of rare
categorical features, and feature rescaling. The paper's point is precisely the one this project tests on
published pipelines — that preprocessing which uses no labels is *not* safe to perform before
cross-validation. The bias can be positive or negative, its magnitude depends on all the problem
parameters in an intricate manner, it vanishes as the sample size grows with the dimension fixed, and it
grows on the order of p/n as the dimension grows with n and the validation size fixed. Downstream
estimators are unpenalised linear regression on the selected features, the lasso (including a
soft-threshold simplification), and a per-category mean predictor. The single real dataset is the UCI
superconductivity data (n = 21,263, p = 82), resampled in simulation; on the unstandardised version the
bias is near zero, which the authors attribute to stable feature selection. **No published paper was
reanalysed.** The closing sentence of the abstract is worth quoting in the manuscript, because it is this
project's premise: "Further research is needed to understand the real-world impact of this bias across
different application domains, particularly when dealing with small sample sizes and high-dimensional
data."

### Kapoor & Narayanan 2023 — and the preprint question
**Leakage and the reproducibility crisis in machine-learning-based science.** Sayash Kapoor and Arvind
Narayanan. *Patterns* **4**(9):100804, 2023. doi:10.1016/j.patter.2023.100804 (PMID 37720327,
PMC10499856). [@kapoor2023]

**Yes, a peer-reviewed version exists and it is distinct from the preprint.** The preprint is
arXiv:2207.07048, *Leakage and the Reproducibility Crisis in ML-based Science*, posted 14 July 2022, with
no DOI [@kapoor2022preprint]. The two are not interchangeable on the headline number: the preprint states
that leakage affects "329 papers" across 17 fields, the published version "294 papers". **Cite the
published 294.** A separate, later work by the same first author — *REFORMS: Consensus-based
Recommendations for Machine-learning-based Science*, Kapoor et al., *Science Advances* **10**(18):eadk3452,
2024, doi:10.1126/sciadv.adk3452 — is a 32-question checklist agreed by 19 researchers, not an empirical
study, and the 294/17 statistic does not belong to it [@kapoor2024reforms]. Note the author order:
Kapoor is first and Narayanan last on REFORMS, and its arXiv preprint (arXiv:2308.07832) carries a
different title.

What the *Patterns* paper actually did, in three parts. (i) A **survey of other people's reviews**: "we
find 22 papers across 17 fields where leakage has been found, collectively affecting 294 papers". The 294
is an assembled count, not a set of papers these authors examined. (ii) A **taxonomy of eight leakage
types** and the model info sheet, a 21-question instrument. (iii) A **reproducibility study in civil war
prediction**: a systematic search yielded 124 papers, narrowed to "the 12 papers that focused on
predicting civil war, evaluated performance using a train-test split, and shared the complete code and
data"; the authors reviewed that code, "found errors in 4 of the 12 papers—exactly the 4 papers that
claimed superior performance of complex ML models over baseline LR models", and reanalysed the data with
the errors corrected. The four errors were imputing training and test data together (Muchlinski et al.),
reusing an imputed dataset (Colaresi & Mahmood; Wang), and using proxies for the target variable (Kaufman
et al.). After correction the complex models performed no better than logistic regression in every case
except Wang, "where the difference between the area under the curve (AUC) of the complex ML models and LR
models drops from 0.14 to 0.01". They also found that 9 of the 12 reported no significance test or
uncertainty quantification at all.

This is the closest published work in *intent* to the present project. It differs in field (political
science for the reanalysis), in scale of reanalysis (4 papers), and in what is corrected — imputation,
dataset reuse and target proxies, not the fitted preprocessing, feature selection and dimension reduction
that this project moves inside the folds.

---

## 3. The comparison table

Full machine-readable version with all cell text: `results/tables/prior_work.tsv`. The table below is
abridged for reading; `R` = reanalysed, `code` = original authors' released code executed, `sim` =
simulations used, `orig` = performance difference measured on the original data, `concl` = method
rankings or the original conclusions re-evaluated.

| Study | Field | Screened | R | code | sim | Preprocessing steps covered | Downstream models | orig | concl |
|---|---|---|---|---|---|---|---|---|---|
| @ambroise2002 | transcriptomics | 0 | 0 pipelines; 2 datasets | no | permuted labels | supervised gene selection (SVM-RFE, forward selection) | linear SVM, Fisher LDA | yes | field claim only |
| @simon2003 | transcriptomics | 0 | 0 | no | 2000 null sets, 20×6000 | selection inside vs outside CV; resubstitution | weighted expression rule | no | no |
| @ntzani2003 | transcriptomics | 84 (30 clinical) | 0 | no | no | whether CV was done and complete | not re-fitted | no | field only |
| @michiels2005 | transcriptomics | 7 largest studies | **7** | no (own pipeline) | repeated random splits | selection re-derived per training set; training-set size | signature classifiers | **yes** | **yes (5/7 no better than chance)** |
| @varma2006 | methodological | 0 | 0 | no | ≥1000 sets, 40×6000 | hyperparameter tuning; nested CV | shrunken centroids, SVM | no | no |
| @dupuy2007 | transcriptomics | 90 (42 reviewed) | 0 | no | 500 null sets | selection, incomplete CV, clustering on selected genes | not re-fitted | no | no |
| @kriegeskorte2009 | fMRI | **134** | 0 | no | noise data | double dipping in activation and pattern analysis | activation, pattern-information | no | field only |
| @krstajic2014 | QSAR | 0 (7 datasets) | 0 | no | no | repeated grid-search CV; nested CV; selection+tuning | PLS, ridge, ridge logistic | yes | no |
| @bernau2014 | transcriptomics | 0 (8 datasets) | 0 | no | yes | validation design: within-study CV vs cross-study | lasso, ridge, CoxBoost, SuperPC, Unicox, Plusminus | yes | **yes (rankings)** |
| @hornung2015 | high-dim biomedical | 0 | 0 (12+20+4 datasets) | no | yes | **normalisation, PCA**, tuning, variance filter, imputation | NSC, PLS-LDA, LDA, RF | yes | no |
| @mendelson2017 | structural MRI | — | 0 | no | 2000 resamples | choosing among 264 pipelines on CV; standardisation | 6 classifiers × 48 feature sets | yes | yes (ranking reliability) |
| @robertsd2017 | ecology | — | 0 | no | yes | CV blocking in space, time, hierarchy, phylogeny | GLS, mixed, autoregressive | not verified | method choice |
| @wallach2018 | virtual screening | 0 (7 benchmarks) | 0 pipelines | no | no | train/validation redundancy (AVE bias); de-biasing schemes | RF, SVM, LR, 1-NN | yes | benchmarks ranked |
| @chen2019 | virtual screening | 0 | **2 released models** | **yes** | no | DUD-E analogue and decoy bias; receptor ablation | 3 CNNs, kNN, Gnina, Pafnucy, Vina | yes | **yes (deep ≤ docking)** |
| @pulini2019 | ADHD neuroimaging | 95 (69 reviewed) | 0 | no | no | circular analysis; independence of selection | not re-fitted | no | field only |
| @runcie2019 | plant breeding | 0 | 0 | no | 500×42 settings | predictand choice in multi-trait CV2; BLUP from full data | single/multi-trait mixed models | no | **yes (model choice)** |
| @wen2020 | AD MRI / CNN | **406→71→32** | 0 (4 families re-implemented) | no | synthetic + deliberate leak | subject vs slice/patch split, late split, transfer learning | 4 CNN families + SVM | no | **yes (CNN ≤ SVM)** |
| @ploton2020 | ecology | 0 | 1 external dataset | no | no | random vs spatial vs buffered LOO CV | RF, RF on coordinates, null, kriging | yes (that dataset) | partly, cautiously |
| @demircioglu2021 | radiomics | 0 (10 datasets) | 0 pipelines | no | no | **feature selection before vs inside folds**; imputation | 7 selectors × 7 classifiers | yes | combinations ranked |
| @yagis2021 | AD/PD MRI | tabulated | 0 | no | random labels | **record vs subject split**; augmentation timing | 3 2D CNNs | yes | no |
| @shim2021 | EEG biomarkers | 0 | 0 | no | yes | selection inside vs outside CV | not specified | yes | no |
| @roberts2021 | COVID CXR/CT | **2212→415→62** | 0 (by design) | no | no | cohort bias, reassembled datasets, imbalance, holdout, EPV | not re-fitted | no | **yes (none usable)** |
| @vandewiele2021 | preterm birth EHG | 82 of 160 citations → 24 | **11** | no (re-implemented) | noise control | **SMOTE placement**; oversampler tuning | SVM, AdaBoost, RF, NN, QDA | **yes** | **yes (all 11 collapse)** |
| @whalen2022 | genomics | 0 | 0 | no | 5 notebooks | batch, dependence, confounding, **standardisation/PCA/selection**, imbalance | RF and others | no | no |
| @varoquaux2022 | medical imaging | 478 via 6 reviews; 8 challenges | 0 | no | no | narrative: evaluation, small samples, benchmark overfitting | none re-fitted | no | **yes (leaderboard ranks)** |
| @kapoor2023 | 17 fields; civil war | 22 reviews → 294; 124→12 | **4** | **yes** | no | 8-type taxonomy; imputation, dataset reuse, target proxies | complex ML vs logistic regression | **yes** | **yes (AUC gap 0.14→0.01)** |
| @maleki2023 | medical imaging | 0 | 0 | no | no | oversampling/selection/augmentation before split; patient vs image; batch | radiomics RF, CNNs | yes | no |
| @bernett2024ppi | PPI prediction | — | several published models | **yes** | no | random splits with overlap; sequence similarity, node degree | deep models vs simple baselines | **yes** | **yes (performance becomes random)** |
| @rosenblatt2024 | connectomes | 0 | 0 | no | injected leakage, >400 pipelines | **selection, covariate regression, ComBat, subject and family leakage** | ridge, SVR, CPM | yes | leakage forms ranked |
| @vandemortel2025 | MDD neuroimaging | meta-analysis set; 20 MRI (45%) + 5 clinical (38%) flagged | 0 (meta-analysis re-pooled) | no | no | selecting on group differences then predicting them; LOOCV | not re-fitted | no | **yes (logDOR 2.53→2.02)** |
| @young2025 | AD deep learning | **2368→44** | 0 | no | no | subject vs slice split, external validation, confounders | not re-fitted | no | field aggregate |
| @asiaee2026 | drug response | **32 methods** | 0 (code inspected, not run) | **no** | no | **supervised screening on all samples before CV**; 5 modes | own elastic net, 265 drugs × 1462 lines | own pipeline only | argued, not measured |
| @demircioglu2026 | radiomics + UCI | 0 (32 + 110 datasets) | 0 pipelines | no | no | k-fold vs holdout vs nested CV; selection; tuning | NB, LR, RF, SVM | yes | **yes (overturns Wainer & Cawley)** |
| @garciahidalgo2026 | radiomics | 0 (**50 datasets**) | 0 pipelines | 456-specification multiverse | no | **global vs nested for SMOTE, normalisation, correlation filter, PCA** | 4 classifiers | **yes (pooled)** | model multiplicity |
| @idrees2026 | tabular clinical | 0 (9 datasets) | 0 | no | no | **SMOTE placement**; imputation and scaling arm; tuning | RF, LR, XGBoost | yes | no |
| @koleiev2026 | ADMET / TDC | **66 entries, 22 boards** | all screened; 3 reproduced | **yes** | overfitted controls | environment, leakage, tuning verification, re-evaluation | the leaderboard models | partly | **yes (ranks meaningless)** |
| @racz2026 | EEG schizophrenia | literature (~65% flawed) | 0 | no | no | epoch vs subject split; ranking features before partitioning | gold-standard classifiers | yes | field claim |
| @tegenaw2026 | neonatal EEG | **48 studies / 145 observations** | 0 | no | no | partitioning strategy; subject vs record; code availability | not re-fitted | no | field relationship |
| @zhang2026nmr | NMR elucidation | — | released models | **yes** | no | pretraining-corpus/test-database overlap; exact-match removal | sequence models | **yes** | **yes (rankings distorted)** |
| @dacrema2019 | *recommender systems* | 18 (26 extended) | **7 (12 extended)** | **yes** | no | evaluation protocol, baseline tuning, artifact reproducibility | neural CF vs simple baselines | **yes** | **yes (6/7, 11/12 beaten)** |
| **RBA4 (this project)** | **life sciences, multi-field** | 18,509 → 17,454 → 13,027 → 3,271 | **22 in ledger, 5 with metrics** | as condition A0 where possible | yes, complementary | **every fitted step L1–L6, individually (C, K) and jointly (B)** | the paper's own model | **yes, after reproducing P** | **yes, explicit per-paper verdict** |

---

## 4. The five nearest existing studies, and exactly how each falls short

**1. Vandewiele et al. 2021** — *Overly optimistic prediction results on imbalanced data: a case study of
flaws and benefits when applying over-sampling*, *Artificial Intelligence in Medicine* **111**:101987.
doi:10.1016/j.artmed.2020.101987 [@vandewiele2021]. **This is the closest existing study by design.** The
authors screened 82 of the 160 citations to the term/preterm electrohysterography dataset paper, found 24
using machine learning, and **re-implemented the methodologies of 11** that reported near-perfect results
and used oversampling. They could approximate the published numbers only by applying SMOTE before the
split; moving it after the split collapsed reported AUCs of 92–99 to 46.79–62.36, and on pure noise SMOTE
before splitting still reached AUC 0.95 against 0.49 and 0.48 for no SMOTE and SMOTE after splitting.
Only three of the 160 citing studies were judged methodologically sound. **Falls short of this project in
three ways:** one dataset and one clinical task; one leakage mechanism (resampling, condition L5 only); and
re-implementation rather than execution of released code. It does not reproduce-then-correct across
preprocessing, selection and dimension reduction, and it covers no unsupervised step. (Content figures
were read from arXiv:2001.06296v2, the linked open-access version, not the version of record.)

**2. Kapoor & Narayanan 2023** [@kapoor2023], described in §2. Closest in *intent* and the source of the
field's vocabulary. Four papers reanalysed, in political science, correcting imputation and dataset reuse.

**3. García-Hidalgo, Consentino Hernández & Cayuela Espí 2026** — *Lifting the radiomics performance
ceiling: how preprocessing leakage amplifies model multiplicity*, *European Radiology*, advance online
publication, doi:10.1007/s00330-026-12932-7 (PMID 42844394) [@garciahidalgo2026]. **This is the closest
existing study by measurement, and it is the most uncomfortable comparison for this manuscript.** Across
**50 radiomics datasets** from radMLBench (13 anatomical sites; CT, MRI, PET/CT; median 147 patients), the
authors enumerated 456 pipeline specifications and assessed "feature-level preprocessing leakage ... by
paired global-versus-nested comparison for the synthetic minority oversampling technique (SMOTE),
normalisation, correlation filtering and principal component analysis (PCA), pooled by DerSimonian-Laird
meta-analysis". That paired global-versus-nested comparison **is** this project's A-versus-B contrast, run
over four preprocessing steps at a scale of 50 datasets. SMOTE leakage inflated AUC by a pooled 0.09
(95% CI 0.07–0.11), exceeding 0.05 in 64% of datasets, and quadrupled the Rashomon set from 0.06 to 0.23,
79% of that mediated by inflation of the best AUC. **Falls short in exactly the places where this project
is unusual:** the units are curated benchmark *datasets*, not published *papers*; no paper's reported
performance is reproduced; nothing is checked against a published value; the original pipelines are never
reconstructed; and no paper's conclusion is re-evaluated. It is also confined to radiomics tabular
features, so it says nothing about representation learning, decompositions, or batch correction. But it
already supplies, for radiomics, the distributional answer to "how much does the correction cost".

**4. Koleiev et al. 2026** — *An end-user audit of reproducibility, data leakage, and overfitting of the
top-ranked ADMET prediction models in TDC leaderboards*, *Journal of Chemical Information and Modeling*
**66**(14):8045–8058, doi:10.1021/acs.jcim.6c00819 (PMC13417885) [@koleiev2026]. **The only work found
that actually executed the released artifacts of well over ten published models.** The top three models on
each of all 22 TDC ADMET leaderboards (66 entries) were put through a unified protocol: environment
reproducibility check, data-leakage assessment, verification of hyperparameter optimisation, and
re-evaluation against the current leaderboard. "Only three models (CaliciBoost, MapLight, and MapLight +
GNN) passed all stages and reproduced their reported performance", with direct or indirect leakage traced
in MiniMol, GradientBoost and XGBoost. **Falls short because most entries failed before leakage could be
assessed** — unavailable code, non-reproducible environments, runtime incompatibilities — so there is no
leakage-corrected performance delta for the majority, and because the units are leaderboard submissions,
not papers with substantive scientific conclusions.

**5. Asiaee et al. 2026 (preprint, not peer reviewed)** — *Widespread data leakage inflates accuracy and
corrupts biomarker discovery in cancer drug response prediction*, bioRxiv,
doi:10.64898/2026.02.05.704016, version 2 posted 5 April 2026 [@asiaee2026]. **The closest in scale and
subject matter.** "A code-level audit of 32 published methods (2017–2024) confirms leakage in 23 (72%),
spanning five distinct modes and cited over 3,000 times", the dominant mode being supervised feature
screening on all samples before CV — the same L1 mechanism this project measures. Separately, on the
authors' own elastic-net pipeline over GDSC drug response and CCLE features (265 drugs, 1,462 cell lines,
86,546 features), "leakage-free CV raises mean squared error by 16.6% on average" (median 14.0%), with
mean Jaccard feature overlap of 0.18 between leaked and corrected pipelines and 36.2% of drugs sharing no
features at all. **Falls short in a way that matters:** the audit is *inspection*, not execution — the
Table 1 caption states that "Status reflects direct inspection of released source code" — and **none of
the 32 methods had its own reported performance re-measured**. The 16.6% figure comes from the authors'
own pipeline, not from any of the 32. The audited set also grew from 12 to 32 between versions, and the
work is not peer reviewed. If a peer-reviewed version appears that *reruns* the 32 methods, this project's
claim to novelty in oncology pharmacogenomics evaporates; that should be re-checked before submission.

### Two near-misses worth naming for the record

**Hornung et al. 2015** — *A measure of the impact of CV incompleteness on prediction error estimation with
application to PCA and normalization*, *BMC Medical Research Methodology* **15**:95,
doi:10.1186/s12874-015-0088-9 (PMC4634762) [@hornung2015] — is the closest prior measurement of this
project's **unsupervised** steps on real high-dimensional biomedical data. Normalisation (RMA, RMA+VSN) was
applied before CV on 12 microarray datasets and PCA on 20, with nearest shrunken centroids, PLS-LDA, LDA
and random forest downstream. The conclusion, verbatim from the abstract: "Performing normalization on the
entire dataset before CV did not result in a noteworthy optimistic bias in any of the investigated cases.
In contrast, when performing PCA before CV, medium to strong underestimates of the prediction error were
observed in multiple settings." Global CVIIM values reached 0.0974 (LDA, 2 components) and 0.1117 (random
forest, 15 components) against at most 0.0064 for normalisation. Preliminary results are also reported for
hyperparameter tuning (weak but non-negligible bias), variance filtering and imputation (negligible) —
exactly the gradation this project's C and K conditions are designed to measure. CVIIM is a *relative*
error measure and must not be converted to percentage points. The gap: datasets, not papers; no published
value reproduced; the authors themselves recommend at least ten datasets per preparation step, a bar that
this project's per-step cell counts must be checked against.

**Bernau et al. 2014** — *Cross-study validation for the assessment of prediction algorithms*,
*Bioinformatics* **30**(12):i105–i112, doi:10.1093/bioinformatics/btu279 (PMC4058929) [@bernau2014] — is the
clearest prior demonstration that a change of validation regime reorders which method looks best.
Cross-validated C-index estimates were "∼0.06 higher than" cross-study estimates on eight published breast
cancer microarray datasets with six survival learners, and the rankings produced by the two regimes
diverged (Kendall correlations 0.6 and 0.07 for two aggregations; median ≈0.4 in their simulation). The
subject is validation design rather than preprocessing leakage, but the manuscript's ranking-reversal
analysis has a direct ancestor here.

### Guidance, taxonomies and adjacent mechanisms

These are not competing studies but they fix the vocabulary a reviewer will expect the manuscript to use,
and two of them describe mechanisms that must be distinguished from the one measured here.

- **@bernett2024guiding** — *Guiding questions to avoid data leakage in biological machine learning
  applications*, Bernett, Blumenthal, Grimm, Haselbeck, Joeres, Kalinina & List, *Nature Methods*
  **21**(8):1444–1453, doi:10.1038/s41592-024-02362-y. The field-specific counterpart to the model info
  sheets of @kapoor2023, written for biological data.
- **@kapoor2024reforms** — the REFORMS 32-question checklist, *Science Advances* **10**(18):eadk3452.
  Reporting standards, not an empirical study.
- **@khang2026** — *The evaluation crisis in artificial intelligence-driven computational biology:
  pitfalls and solutions*, Khang, Ho, Hou, Song & Wong, *Quantitative Biology* **14**(4):e70058,
  doi:10.1002/qub2.70058. A perspective proposing the VALID principles, one of which is "inspectable
  preprocessing".
- **@wang2022doppel** — *Doppelgänger spotting in biomedical gene expression data*, Wang, Choy & Goh,
  *iScience* **25**(8):104788, doi:10.1016/j.isci.2022.104788. A **different mechanism**: chance
  similarity between samples split across training and validation inflates performance without any
  preprocessing being fitted on all samples. It is not what this project manipulates and must not be
  conflated with it.
- **@mendelson2017** and **@dacrema2021** are the two clearest statements of a third distinct mechanism,
  selection bias from shopping among pipelines or baselines on the same validation data. The extended
  recommender-systems analysis [@dacrema2021] reports that 11 of 12 reproducible neural methods were
  outperformed by conceptually simple baselines, which is a baseline-tuning failure rather than a leak.
- **@meyer2022** and **@ludwig2023** (ecology) and **@stock2023** sit in the same space for spatial data;
  see the caveats at the head of this document on what could be read.

---

## 5. What would remain novel

Setting aside the things that are plainly not novel — the mechanism, the taxonomy, the direction of the
effect, the observation that leakage is widespread, and the observation that it can flip rankings — five
elements of this project appear to be unclaimed in the life-science literature.

1. **Reproduce the published value first, then correct it.** Every study above either measures the
   correction on curated datasets without reference to any published number (@hornung2015,
   @demircioglu2021, @demircioglu2026, @garciahidalgo2026, @idrees2026, @bernau2014) or reproduces
   published numbers without separating the reproduction from the correction (@vandewiele2021). The
   A0-against-P reproduction verdict in `docs/analysis_plan.md` §7, reported separately from the A-minus-B
   correction, is not something any of these papers does. It is also the part most likely to fail
   gracefully and informatively.
2. **Per-step decomposition with interaction.** The C conditions (move one step inside) and K conditions
   (return one step to all-data fitting) with the explicit non-additivity check
   `interaction = (A−B) − Σ(A−C_i)` have no precedent found here. @rosenblatt2024 compares five leakage
   forms but against a single gold standard, not in a factorial decomposition; @garciahidalgo2026 reports
   four steps independently without an interaction term.
3. **Unsupervised preprocessing and representation learning on published pipelines, with honest
   out-of-sample extensions.** @moscovich2022 gives the theory and @hornung2015 the PCA measurement on
   datasets; nobody has done this on published papers' own decompositions. The requirement in
   `docs/subagent_brief.md` to state how a held-out sample enters the training space — fixed factors plus
   least squares or non-negative least squares for PCA, NMF, CP and Tucker, and `NO_OOS_EXTENSION`
   recorded as a finding where no honest extension exists — is, as far as this search found, new.
4. **Cross-field scope within the life sciences.** @kapoor2023 spans 17 fields but only by counting other
   people's reviews, and its own reanalysis is single-field. Every reanalysis in the table above is
   single-field. Whether the magnitude of the correction travels across transcriptomics, imaging,
   chemistry and ecology is an open question that nobody has addressed with a common protocol.
5. **A conclusion-level verdict per paper.** The five-level verdict in `docs/analysis_plan.md` §9 —
   Maintained, Attenuated, Reversed, Inconclusive, Not assessable — fixed before the result is known,
   applied uniformly, and explicitly limited to the prediction claim rather than the paper's biology, is
   not matched by any of the reviews, which judge risk of bias (@roberts2021, @young2025, @tegenaw2026)
   rather than the fate of the claim.

---

## 6. When this project would stop being novel — state this in the manuscript

The contribution above is conditional, and the conditions should be written down rather than discovered at
review.

- **Scale.** At the time of writing the study ledger holds 22 papers, 5 have metrics files, and 1 is
  aggregated into `results/tables/studies.tsv`. Against @garciahidalgo2026 (50 datasets),
  @demircioglu2026 (32 datasets), @asiaee2026 (32 audited methods) and @roberts2021 (62 reviewed papers),
  a final count in the single digits would make "at scale" indefensible. If the final paper count is
  small, the claim must be the *design* — reproduce, decompose, verdict — and not the scale, and the
  comparison table in this document should be shown to the reader so they can see that.
- **The preprint risk.** @asiaee2026 is the live threat. If a peer-reviewed version appears that reruns
  the 32 methods rather than inspecting them, the oncology-pharmacogenomics component of this project is
  superseded. Re-check before submission.
- **Per-step cell counts.** @hornung2015 recommends at least ten datasets per preparation step for this
  kind of measurement. If a C condition is supported by two or three papers, report it as a description of
  those papers and not as an estimate for the step.
- **The direction of the effect is not the finding.** Null and negative results must be reported as
  prominently as drops (`docs/subagent_brief.md`). @hornung2015 found normalisation harmless;
  @idrees2026 found "preprocessing leakage had no measurable effect" on imputation and scaling;
  @rosenblatt2024 found leaky covariate regression consistently *deflated* performance. A manuscript that
  reports only drops would be contradicting prior work without engaging it.
- **Terminology.** @kapoor2023 warns that "different fields often use different terms to describe pitfalls
  and errors", which "makes it difficult to conduct a systematic search". The absence claims in §1 and §4
  rest on searches of Europe PMC, PubMed, Crossref, arXiv, bioRxiv and the open web, plus forward citation
  sweeps on the five classics (546 citing records for @kapoor2023 alone) and the 309 candidates in
  `literature/prior_work_candidates.tsv`. They are a lower bound on what exists, not a proof of absence,
  and should be phrased that way: "we are aware of no such study".

### A note on the repository's own candidate list

`literature/prior_work_candidates.tsv` (309 papers) proved to be mostly false positives: a keyword filter
for methodological vocabulary retained 59 titles, and on inspection the great majority of the remaining 250
are ordinary applied machine-learning papers that happen to use words like "reproducible" or
"leakage-free". The genuinely relevant items it did surface — @idrees2026, @demircioglu2021,
@hornung2015, @mendelson2017, @maleki2023, @yagis2021, @pulini2019, @krstajic2014, @runcie2019,
@tegenaw2026, @young2025 — are all in the table. Most of the closest work in §4 (@vandewiele2021,
@michiels2005, @garciahidalgo2026, @koleiev2026, @asiaee2026, @bernett2024ppi) was **not** in that list and
was found only by direct searching and citation following. The screen's recall for prior work, as opposed
to its recall for papers containing leakage, should be reported as a limitation.

---

## 7. Corrections made during verification

Recorded because each was wrong in a form that would have survived into the manuscript.

- Roberts et al. 2021 (*Nature Machine Intelligence*): the DOI is **10.1038/s42256-021-00307-0**, not
  `-00307-1`, which returns 404 from Crossref; the title ends "chest radiographs and **CT scans**".
- Ntzani & Ioannidis 2003: the DOI is **10.1016/S0140-6736(03)14686-7**;
  `10.1016/S0140-6736(03)12122-0` does not resolve.
- The ACS Environmental Au tutorial: the DOI is **10.1021/acsenvironau.6c00025**;
  `10.1021/acsenvironau.5c00118` does not exist [@yan2026].
- @rosenblatt2024: the preprint and published titles differ ("The effects of data leakage on
  connectome-based machine learning models" vs "Data leakage inflates prediction performance in
  connectome-based machine learning models"); cite them separately [@rosenblatt2023preprint].
- @mendelson2017 is about **selection bias from choosing among pipelines**, not data leakage. Do not
  group it with the leakage papers without that qualifier.
- The widely repeated "94% → 66%" Alzheimer's figure originates in @yagis2021 (Table 4, OASIS-200/VGG16);
  @young2025 quotes it rather than producing it. Attribute it to Yagis.
- @dupuy2007: the "57 (63%)" supervised-prediction count is for the whole 90-study corpus. The 2004
  critical-review denominator is **28**, and the biased-accuracy flaw rate is **12 of 28**.
- @idrees2026 is **single-authored**; do not write "Idrees et al."
- @simon2003 is a Commentary and has **no abstract**; do not cite one.
- @ploton2020 is **not** a reanalysis of several published models. It replicates a generic mapping
  approach on the authors' own 191,563-plot dataset and reanalyses exactly one external public dataset
  with its own random forest; it explicitly declines to call the two reference biomass maps wrong.
- @whalen2022 is a Review whose original computations are notebooks on synthetic and public epigenomic
  data; it reanalyses no published paper's pipeline. Its publication year is 2022 (volume 23, issue 3)
  although Crossref records the online date as 2021.
- @michiels2005 diagnoses validation instability and inadequate single-split validation, not
  feature-selection-inside-CV leakage; the signature-instability counts quoted in §4 come from the same
  authors' later account [@michiels2007], because the Lancet full text could not be retrieved. Per-study
  misclassification rates from that paper are **not verified** and must not be quoted from secondary
  summaries.
- @wallach2018: the journal author order is Wallach then Heifets (the arXiv PDF prints Heifets first).
  Most content figures were read from arXiv:1706.06619v2 because the publisher's page is gated; they are
  not verified against the typeset pages.

## Addition, 2026-12-31 — a self-correction precedent

**Mirghayed et al. 2026**, *Biochem Biophys Rep* 48:102824 (PMC13720817), came out of the triage of candidates
281-360 marked as prior work rather than as a target, and the mark is right. The paper says of itself:

> "The prior version of this analysis contained precisely this form of leakage, which inflated apparent
> classification accuracy to near-perfect levels. The present manuscript constitutes a corrective reanalysis
> designed to eliminate leakage entirely, provide transparent and reproducible methodology, and frame all
> findings explicitly as hypothesis-generating pilot results."

It is therefore the closest thing in this corpus to what this audit does — except that the authors correct their
own earlier work rather than someone else's, and they do not report the two arms side by side. Checked against
the full text, the words "leaky", "naive pipeline" and "leakage-prone" do not occur anywhere in it, and no table
or figure gives the uncorrected estimate, so there is no A versus B contrast to read off. What it does give is a
useful datum in the same direction as several of the papers rebuilt here: after the leakage is removed, the
pooled out-of-fold AUC is still 0.987 for Gaussian naive Bayes (percentile bootstrap interval 0.949-1.000) on 46
rectal-cancer samples. Removing the leakage did not collapse the result.

It does not affect the novelty position recorded above. It is a single prospective analysis of one dataset by the
authors of that analysis, not a retrospective reproduce-then-correct comparison across published papers, and it
postdates the design of this audit. It is cited in the manuscript as a precedent for self-correction.
