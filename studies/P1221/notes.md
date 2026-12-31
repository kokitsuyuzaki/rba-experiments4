# P1221 — what the reproduction shows

This is the second of the two experiments the brief names by hand: a Tucker decomposition of GC-MS data, where
the question is not only whether the decomposition was fitted on all samples but whether a held-out sample can
be placed in the fitted space at all.

## The paper's order, and why it is a leak

The released notebook (`wine_dataset.ipynb`, cell 38) cuts the chromatogram into retention-time segments, forms
one three-way tensor per segment, decomposes it with Tucker over **all 39 samples**, and then cross-validates
XGBoost on the sample-mode loadings. The decomposition therefore sees every sample's own data before any
sample is held out: **L3**, and the evidence is the code itself, **E1**. There is a second step on top of it.
All 77 segments are decomposed and cross-validated, the whole set is ranked by micro-averaged area under the
ROC curve and the maximum-class average precision, and the top of that ranking is what the paper reports. A
maximum over 77 candidates, taken on the same cross-validation that is reported, is **L6**.

## How a held-out sample is placed

The non-sample factors and the core are frozen at their training-fold values and the held-out sample's
loadings are obtained by least squares on the sample-mode unfolding of the core, so its own slice never
contributes to the basis. This is the extension the brief asks to be stated explicitly, and it is implemented
in `rba4.steps.Tucker`. Recovery of the training coordinates was checked: refitting and re-placing a training
sample returns its own loadings. Condition B refits the decomposition on each fold's 38 training samples and
places the held-out sample this way; condition A is the published order.

## What the correction changes

Across all 77 segments the two conditions are indistinguishable. The median micro-averaged area under the ROC
curve is **0.7327** under the published order and **0.7331** with the decomposition confined to the training
fold, over a range from 0.391 to 0.986. At the segment the published ranking puts first, segment 32, the
values are **0.9855 (A)** and **0.9862 (B)**: the difference is **−0.07 points**, with the corrected arm
slightly ahead.

The choice of segment is worth almost as little, and the reason is measurable. Applying the published
selection rule inside the loop — for each held-out sample, choosing the segment on the other 38 samples alone
— picks **segment 32 in 38 of the 39 folds under A and in all 39 under B**, and gives **0.9806 (A)** and
**0.9862 (B)**. One retention-time window carries the discrimination unambiguously, so selecting on all the
data and selecting inside the fold select the same thing. That nested figure is an approximation and is
labelled as one in `segment_choice.py`: the 38 predictions it chooses on come from models whose training sets
contained the held-out sample, so it leaks at second order, and the direction of that bias is towards the
published number.

## Claims

The claim under test is that the segmented Tucker approach discriminates the three yeast products. The paper
prints no single figure for the wine dataset — it reports the segment ranking — so there is no published value
to reproduce against and the reproduction verdict is recorded as `no_published_value` rather than claimed.
With the decomposition inside the fold and the segment chosen inside the fold the discrimination is still
0.986, so the verdict is **Maintained**.

The result should not be generalised into a claim that fitting a tensor decomposition on all samples is safe.
What this dataset shows is that when one window carries a strong, localised signal, neither the all-sample
decomposition nor the maximum over 77 candidates adds anything to it. Both steps remain capable of
manufacturing a result where the signal is weaker: the same selection rule applied to the 77 segments of a
dataset with no such window would return the maximum of 77 noisy estimates, and the simulations in this audit
measure exactly that mechanism.

## What could not be done

- The 39 CDF files do not share an m/z range; they were truncated to 35–346, which drops a fraction
  2.92e-07 of the recorded intensity. Recorded, not worked around.
- The released `peakdetect.py` does not run under the current SciPy and NumPy. The patch is in
  `patches/P1221/`; it changes only the deprecated call signatures.
- Only the wine dataset of the Results section is audited. The second dataset is out of scope (`SCOPE`).
- Ranks are fixed at the released (11, 11, 11) in every mode. Choosing the rank inside the fold is a further
  condition that was not run (`COMPUTE`); the median explained variance is 0.9997, so the rank is far above
  what the data require and the choice is unlikely to be load-bearing, but this is an argument, not a
  measurement.
