# P0172 — what could and could not be established

**Outcome: `RAW_MISSING`.** The leak is identified and documented with quotations from the paper, from the
paper's own supplementary file and from the released code, but no condition of `docs/analysis_plan.md` could be
evaluated, because the matrix that enters the step under test is not public and cannot be regenerated here.

## What the paper does

996 subjects from 11 ABIDE I and ABIDE II sites (ABIDE-I: LEU, NYU, UCL, UOM, USM; ABIDE-II: BNI, GU, KKI1,
NYU1, SDSU, OHSU; Supplementary Table S1) are preprocessed in DPARSFA, decomposed by spatially constrained ICA
with the NeuroMark template into 28 components in GIFT, summarised as voxel-wise z-scores or component-mean
intensities, harmonised with ComBat, reduced by PCA and LDA, and classified with an RBF support vector machine.
The headline figure is 83.23% accuracy and 87.90% AUC for the Visual Sensory Network on the combined sites.

## The leak, from the text

Methods 2.5 is explicit and argues the point rather than hiding it:

> The whole dataset (n = 996) was subjected to ComBat harmonization following ICA feature extraction but before
> cross-validation.

> The parameters obtained from all the sites were used to harmonize the reserved test site for leave-one-site-out
> cross-validation. Although the test site is included in parameter estimations, this does not constitute
> information leakage in the traditional sense because the harmonization is only informed by site-level
> technical factors instead of individual subject data.

That is condition A in this project's terms, stated by the authors. The defence offered — that only site-level
technical factors are used — would be reasonable if the ComBat design contained site, age and sex, as Methods
2.5 says it does. The released code says otherwise (below). Separately, the group-level PCA of the sICA
pipeline is fitted on the temporally concatenated data of all subjects (Methods 2.3), which is a representation
learnt across the held-out subjects as well.

## The leak, from the released code — and where it contradicts the text

`Combat_code/doCombat.m` builds the ComBat design as

```matlab
mod = [age_all gender_all label];                                   % line 253
[gamma_star, delta_star, combat_combat] = combat(data', batch, mod, 1);   % line 273
```

with the header comment

```matlab
% The official website did not include the subject's label information,
% but we found that adding this information had a better effect
```

`label` is the ASD/HC diagnosis. ComBat subtracts `y'beta` before rescaling and adds it back afterwards, so the
harmonised value of any subject keeps its own class term with coefficient `beta_v (1 - 1/delta*_iv)`, and
`beta_v` is a least-squares fit over all 996 labels. The harmonisation is therefore a **supervised** step
fitted on every subject, which the Methods text does not say — although the paper's own Supplementary S1 does,
in passing: "beta_u represents the covariate effects on measurements and also shows whether ASD and HC have any
effects on brain measurements".

The SVM scripts go further. `SVC_code/svc3_PL_code_iterations.py` reads a matrix whose variable is already
`combat_result`, and then, **before** cross-validation:

```python
lda = LDA(n_components=None)
X_lda = lda.fit_transform(X_noisy, y)        # all 996 rows, all 996 labels
X_scaled = Sc.fit_transform(X_lda)
X_combined = pca.fit_transform(X_scaled)
...
for train_index, test_index in loo.split(X_combined):
```

A linear discriminant fitted on every row and every label, reduced to a single component, is handed to a
support vector machine that is then "cross-validated" by leave-one-out. Methods 2.6 states the opposite —
"PCA was only applied to training folds (not to test data) to avoid data leakage" — and Methods 2.7 asserts
"Dimensionality reduction steps were repeated independently for each site and network, confirming that no data
leakage occurred." No released script does that. `svc2_code_iterations.py` additionally sweeps the PCA
retained variance over 99 settings and writes out all of them, and both iteration scripts print
`Max Accuracy ... (Iteration %d)`, the maximum over 100 repetitions of the same leave-one-out evaluation, not
its mean. Finally, every released script splits with `LeaveOneOut()` over pooled subjects, not
leave-one-site-out as the text describes, so subjects from the same site sit on both sides of the split; that
is recorded separately, as the instructions require.

Classification: **L1 + L2 + L3 + L6, i.e. L7.** Evidence **E1** for the harmonisation path, which the text
states; **E3** for the supervised ComBat design, for the global LDA/PCA and for the maximisation over
repetitions, which only the code shows and which the text contradicts. Where text and code disagree the plan
says to record both and to suspend judgement about which version produced the published numbers; that is done
in `meta.yaml`, and it cannot be resolved from public material. One concrete reason to doubt that the released
ComBat script is the published one: it harmonises 26 site blocks, with the lines that load GU, KKI and LEU —
three of the paper's eleven sites — commented out, while several of its block sizes (BNI 55, NYU 172, NYU1 74,
OHSU 88, SDSU 52, UCL 84, UOM 104, USM 78) do match Table S1 exactly.

## Why no condition could be run

The step under test takes as input the per-subject spatially constrained ICA feature vector *before*
harmonisation. Checked, and recorded in `availability.json`:

1. The data availability statement releases the raw ABIDE imaging and the scripts, nothing else. The GitHub
   README states "Data files are **not** included due to privacy / size / ethical restrictions." The
   `Scripts.zip` archive contains no data file of any kind.
2. The released ComBat script reads per-site `<SITE>_Comp_<NN>.mat` files holding `icomponent = [label | ICA
   features]`, and per-site `<SITE>_Variables.mat` holding age and sex. None is published. The released SVM
   scripts read files whose variable is `combat_result` — the *output* of the step under test — so even if they
   were available they could not test it.
3. Raw ABIDE I and ABIDE II imaging **is** openly downloadable without any application or login: the public
   `fcp-indi` S3 bucket lists `data/Projects/ABIDE/RawData/`, `.../RawDataBIDS/` and
   `data/Projects/ABIDE2/RawData/` with all of the ABIDE II sites the paper used. So this is not a
   `DATA_NONPUBLIC` case. What is missing is everything between the images and ComBat.
4. Regenerating that intermediate needs the authors' DPARSFA (SPM, MATLAB) preprocessing and GIFT's spatially
   constrained ICA with the NeuroMark template, on 996 subjects. Neither MATLAB nor Octave is installed on this
   machine and GIFT has no equivalent implementation in the available environment, so the ICA feature
   extraction cannot be rerun; it is also far outside the one-hour-per-condition budget. (`ENV_FAIL`, `COMPUTE`
   as secondary reasons.)
5. The published derivatives do not close the gap either. The Preprocessed Connectomes outputs (cpac, dparsf,
   ccs, niak, …) exist for ABIDE I only; ABIDE II publishes RawData plus fmriprep, mriqc and denoise outputs.
   The cohort spans both releases, and in any case none of those derivatives is the ICA feature matrix.
6. Substituting a different cohort, or a feature matrix built by a different pipeline, is not a reproduction
   (`docs/subagent_brief.md`, step 3), so no such substitute was built.

The MDPI supplementary (Zenodo record 18440864, downloaded and listed in `downloads.tsv`) is a single PDF of
tables and figures; it contains no feature matrix.

## What is reported instead of a measurement

`run.py` records the reason code and, because the real input is unavailable, demonstrates that the two
mechanisms above are real rather than asserted. On synthetic data of the paper's shape — 996 subjects, 11
sites, site-specific shifts and scales and **no difference whatsoever between the classes**, so that the only
honest answer is 50 % — it applies, in turn, ComBat without the label in the design, ComBat with the label in
the design (`doCombat.m:253`), and the released order (`LDA(...).fit_transform(X, y)` on all rows, then
scaling, then a one-component PCA, `svc3_PL_code_iterations.py:51-58`), and scores each with the released
script's own classifier, `SVC(C=1, class_weight='balanced')`. It does this at two feature counts: 28, the
component-mean representation of the paper's multi-site table, and 3500, the width implied by the released
script's own input path (`.../Combat_Component_13/10_Features_3500/Combat_VSN_Comp_13.mat`). Five seeds each,
five-fold cross-validation for the comparison and additionally the script's own `LeaveOneOut`:

| | p = 28 | p = 3500 |
|---|---|---|
| ComBat, site only, fitted on all rows | 0.504 | 0.518 |
| ComBat with the diagnosis in the design | 0.490 | **0.300** |
| the released order (projection on all rows), 5-fold | **0.550** | **0.717** |
| the same order fitted inside each training fold | 0.495 | 0.445 |
| the released order with `LeaveOneOut`, as the script runs it | 0.538 | 0.717 |

Two things follow, and only one of them is what I expected. The global supervised projection is the dominant
mechanism and it is severe: on data with no class signal at all it manufactures 55 % accuracy at 28 features
and **71.7 % at 3500**, against 44–50 % for the identical pipeline fitted inside the folds. Harmonising with
the diagnosis in the design matrix, on the other hand, does **not** inflate accuracy here — at 28 features it
does nothing, and at 3500 it drives accuracy to 0.300, far *below* chance, because the per-site class
coefficient is fitted on ~90 subjects per site across 3500 features, is therefore mostly noise, and is
subtracted from the training rows and the held-out rows alike in a way the classifier then inverts. Putting
the label in the ComBat design is still a leak — a held-out subject's features are a function of every
subject's diagnosis — but on this evidence it is a corrupting one rather than a flattering one, and the
reported 83.23 % should be attributed to the projection, not to the harmonisation.

This is not a reproduction of the paper, it is not any condition of the plan, and no real sample enters it; it
exists only so that the classification above rests on a demonstrated mechanism instead of an argument, and so
that the two mechanisms are told apart rather than lumped together.

## What this does and does not say about the paper

It says that the reported 83.23% cannot be read as an estimate of out-of-sample accuracy: the released pipeline
fits a supervised projection on every subject before the cross-validation that is meant to hold subjects out —
a step worth up to 27 accuracy points on data containing nothing to find — reports a maximum over repetitions,
and splits subjects rather than sites despite describing the opposite. It
does not say what the honest accuracy would be — that question needs the pre-harmonisation feature matrix, and
only the authors can release it.
