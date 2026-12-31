# P1291 — what the reproduction shows

## Reproduction of the published numbers
Reading the 19 CHP files with the probe-set order they actually follow, standardising each sample over the
22,283 probes, and applying the paper's chi-square rule to the second gene-space singular vector selects
**101 probes**, the number the paper reports. The second sample-side loading separates the groups with
**p = 9.44e-7** (paper: 9.4e-7), and leave-one-out with linear discriminant analysis on that loading gives
**18 of 19 correct**, with all 10 controls and 8 of 9 patients correct — the confusion table of the paper.

## Moving the fitted steps inside the loop
Accuracy is 18 of 19 under every condition, including the one where the probe selection, both principal
component analyses and the choice of component are all recomputed from the 18 training samples of each fold.
The area under the ROC curve from the pooled held-out posteriors is 1.00 throughout. The number of probes
selected inside a fold ranges from 85 to 115 (median 103) and such a fold-specific set shares a Jaccard index
of 0.89 with the 101 probes of the full data, so the probe list is somewhat, but not very, unstable.
The separation this dataset carries is strong enough that the leak costs nothing here.

## Probe identities in the supplementary table
The CHP files carry no probe-set names; a name vector has to be attached by the analyst. Labelling the 101
selected positions with the chip-definition order the CHP entries follow yields accessions that do not appear
in Supplementary Table S1. Labelling the same 101 positions with the alphabetically sorted names reproduces
**91 of the 101 accessions of Table S1 with no extras**; the remaining 10 are positions whose probe set has no
GenBank accession in the current platform annotation, so they cannot be checked either way. The selection
itself therefore agrees completely, and the accessions of Table S1 — and the gene symbols, survival
associations and enrichments derived from them in Tables S2 to S5 — belong to a different set of probes from
those the analysis selected. This concerns gene identity, not the reported classification accuracy.
