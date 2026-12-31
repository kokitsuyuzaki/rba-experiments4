# 解析計画の変更記録

（なし。v1.0 は 2026-12-30 に固定）

## 2026-12-31 — framing after the prior-work review (no change to the analysis plan)

`docs/prior_work.md` establishes that the mechanism, the prevalence and the possibility of ranking
reversals are all already published, and that two studies measure the preprocessing effect at a larger
scale than this project: García-Hidalgo et al. (2026) over 50 radiomics datasets with an explicit
global-versus-nested comparison, and Asiaee et al. (2026, not peer reviewed) over 32 drug-response
methods by code inspection without re-measuring performance. The claim of this manuscript is therefore the
design and not the size: each paper's own reported value is reproduced first, so that failure to
reproduce is separated from the effect of the correction; the correction is decomposed step by step with
an interaction term; unsupervised decompositions are corrected with stated out-of-sample extensions; and
the verdict on each paper's conclusion follows a rule fixed before the results were seen. Nothing in the
conditions, the metrics or the selection rules changes. The word "first" is not to be used of the
mechanism, the taxonomy or the prevalence.

Also recorded as a limitation: the automatic screen's list of papers that study leakage rather than
contain it (`literature/prior_work_candidates.tsv`) missed most of the closest prior work, which was found
by citation following instead.
