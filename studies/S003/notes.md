# S003 — a paper that did it properly (negative control, E5)

doi:10.1016/j.celrep.2021.108927, *Cell Reports* 34(13):108927. Reason code **LEAK_ABSENT**, evidence level
**E5**. No conditions were run and none are needed: there is nothing to move inside the fold, because it is
already there.

## What the tensor is, and what the cross-validation actually refits

DeCET builds an order-4 tensor indexed by condition (healthy or tumour, 2), patient (21), ChIP-seq assay
(H3K27ac, H3K4me3, H3K4me1) and genomic location (fixed 2000 bp bins of the reference genome, all of them).
Unlike the tensor of S001 in this audit, the patient mode is a genuine sample mode: a patient can be removed
from it and the array stays rectangular. The paper then does exactly that. STAR Methods, *Classification
cross-validation*:

> "Leave-one-out cross-validation was used to verify the robustness of the classification. For each of the 21
> patients in the full tensor dataset, the tensor scaling and HOSVD were applied to the subtensor with that
> patient's data removed. The SVM or STM classifier was then trained using the projections from the HOSVD with
> the 20 remaining patients. After training, the classifier was tested on the patient that was removed and the
> additional leiomyoma datasets not included in the full training tensor."

The released script `DeCET_downstream_analysis/classification_cross_validation.py` does what that sentence says,
line for line:

* **line 229** `t = torch.tensor(t_full[:,tr_set,:,:])` — the held-out patient's slice is dropped from the
  patient mode before anything is fitted;
* **lines 230–237** the cross-sample scaling function is applied to `t`, the 20-patient sub-tensor, not to
  `t_full`;
* **line 248** `U, S = HOSVD(t)` — the decomposition is refitted on that sub-tensor;
* **lines 254–262** training features are the first `n_proj` projections of that decomposition, l2-normalised
  per sample and assay;
* **lines 276–283** the out-of-sample extension —
  `test_data = torch.tensor(t_full[:,test_pt,:,:]); test_proj = torch.matmul(test_data, U[-1])` — the held-out
  patient's own vector dotted with the **training** location-vector matrix, truncated and l2-normalised with its
  own norm;
* **lines 305–308, 356, 374, 397, 416** the STM and the LinearSVC are fitted on the training projections only.

So the representation, the scaling that produces it and the classifier are all fitted on 20 patients, and the
21st is projected in. That is the honest construction the rest of this audit keeps asking for.

## What else could have used all 21 patients, and does not

**Component count.** The classifier's features are the projections onto the *first* 10 location vectors — a
truncation by singular-value order, not by any label-based criterion, and not re-chosen inside the loop
(`n_proj` is a command-line argument). Its value was picked per dataset by the authors with the whole dataset in
view (10 here, 13 for the REMC adult tissues, 9 for the T cells, 20 for prostate cancer), and nothing in the
text or the code picks it by classification accuracy. Recorded as an assumption, not as an L4 leak.

**Hyperparameters.** Every one is a literal in the script: C = 1, squared hinge, l2, `class_weight='balanced'`
for the SVC; learning rate 1e-4, λ = 0.0005, 400 × 250 alternating gradient steps for the STM. There is no grid
search anywhere, so no tuning can see the held-out patient.

**Feature filtering.** None. `DeCET_get_data_tensor.py` fills every bin of the chosen genome
(`pt_hist = [[0.0 for i in range(math.ceil(chr_length[chro]/bin_size) + 1)] for chro in chr_list]`, then
`fill_tensor`); there is no abundance, variance or coverage cut at any point.

**Normalisation.** Step 1, the Signal Extraction Scaling of the matched control against the signal
(`compute_scale`), reads only one sample's own two vectors — a per-sample transform. Steps 2 and 3, the
median-of-ratios scaling across patients and conditions and the per-assay total, are cross-sample and are
refitted on the sub-tensor (line 230–237), as the text says. One loose end is worth stating because it looks
like a problem and is not: the held-out patient's vector at line 276 comes from `t_full` and is never passed
through `scale_function`. In `MOR_scaling_ChIPseq.py` both steps are scalar divisions of a sample's location
vector (`t[i,j,k,:] /= s[i,j,k]` at line 29; `t[:,:,k,:] /= assay_weight` at line 36), and the projection vector
is l2-normalised per sample and assay immediately after (lines 281–282), so the scalars cancel exactly. They
are positive because `DeCET_get_data_tensor.py` line 410 clamps the tensor at zero ("Set resulting negative
entries to zero"). `projection_check.py` checks this rather than asserting it: calling the authors' own
`scale_function`, multiplying the held-out slice by arbitrary positive per-(condition, assay) scalars moves the
normalised projection by at most 3.3e-16 over five random tensors. The features are unaffected.

**The ANOVA selection of the 4th location vector.** This *does* use all 42 samples and both condition labels,
and the 99.9th-percentile cut for a vector entry is likewise set on the full data. It is used to identify the
genomic regions with altered histone modifications — Figures S3B–S3F and the biology that follows — and it does
not enter the classifier. The classifier takes the first 10 vectors by rank; the discriminatory 4th vector is
among them because it is 4th, not because it was chosen. The ANOVA lives in a separate notebook
(`analysis_of_HOSVD_projections.ipynb`, cell 5) working from the full-tensor decomposition.

**The 7 additional leiomyoma samples.** They are never in any training tensor in any split, so they cannot leak
into fitting. They are, though, the same seven samples scored by every classifier in every CV step, which makes
them a repeatedly consulted test set rather than an untouched one. The paper reports their misclassifications
openly ("the classifier using H3K27ac misclassified the same additional test sample in two CV steps"), so this
is visible rather than hidden, and it concerns a held-out set's reuse, not the fit scope.

## Two sentences whose literal reading would be wrong (E3)

Both are about the MED12 subtype classifier, and in both cases the code settles the matter in the paper's
favour.

> STAR Methods: "For classifying subpopulations of leiomyoma samples, the full set of patient data (including
> matched healthy tissue) was included in the HOSVD. The classifier was then trained and tested using only the
> projections for leiomyoma samples."

Out of context this says the MED12 classification used a 21-patient decomposition. It means that both
*conditions* were kept in the tensor — the parenthetical is doing that work. Lines 266 and 269 take
`norm_proj[1,:,:,:]`, the leiomyoma condition of the 20 **training** patients, from the same per-split
decomposition, and line 342 tests on `X_test[1]`, the held-out patient's own leiomyoma sample projected out of
sample. The Results agree: "correctly predicted the MED12 mutation status of the 20 training, 1 left-out
validation, and 7 additional test samples; for one CV step, only one test sample was misclassified". The
separate full-tensor sentence, "correctly predicted the MED12 mutation status of the 21 training and 7 test
samples", is the non-cross-validated fit and says 21, which is the distinction the code keeps.

> Results: "We next examined the classification ability of a single histone modification projected onto the
> HOSVD location vectors obtained from the full data tensor (STAR Methods)."

"Full data tensor" here contrasts the complete three-assay tensor with a single-assay one, not 21 patients with
20. The per-assay MED12 classifiers at lines 415–432 sit inside the same leave-one-patient-out loop and use
`norm_proj` from the training decomposition.

These are the two places where a reader with only the text might classify this paper as L3, and where the
released code is what prevents that. They are the reason this study carries E3 annotations alongside its E5
verdict.

## Caveats that do not bear on the judgement

The script calls `torch.symeig`, removed after PyTorch 1.8, so it cannot run unmodified on a current
environment; and the STM's initial weights come from an unseeded `np.random.rand` (lines 301–303, 329–331), so
an exact rerun would not be bit-reproducible. Neither touches the question asked of this paper. The reported
100% leave-one-out accuracy also rests on 21 patients and 42 tissue samples, so its confidence interval is wide
whatever the fit scope — "100% in 21 of 21 splits" is compatible with a true accuracy well below 1. That is a
sample-size limitation of the original study, not a leak, and this audit makes no claim about it.

## Why this is a result

The project needs papers that handle a refit-per-split decomposition correctly, as a calibration for the ones
that do not. This is one. The same construction that is undefinable in S001 — because its tensor has no sample
mode — is here carried out exactly: patient mode removed, scaling and HOSVD refitted on the remainder, held-out
patient projected onto the training location vectors, fixed hyperparameters, no filtering.
