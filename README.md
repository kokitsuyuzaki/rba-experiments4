# rba-experiments4

Retrospective audit of what happens to published predictive performance in the life sciences when preprocessing,
feature selection and dimension reduction that were fitted on all samples are refitted inside the cross-validation.

Each audited paper is reproduced as closely as its text and released code allow (condition A, and A0 where the
authors' own code and split can be rerun), and then rerun with every fitted step confined to the training part of
each outer fold (condition B), keeping the samples, folds, seeds, model, search budget and metric identical.
Intermediate conditions correct or reintroduce one step at a time.

- `docs/analysis_plan.md` — the conditions, metrics, reproduction verdicts and stopping rules, fixed before the results
- `scripts/rba4/` — the evaluation library and the preprocessing steps with their out-of-sample extensions
- `studies/<ID>/` — one audited paper: metadata with quoted evidence, data preparation, pipeline, notes
- `literature/` — search log, screening, candidate ledgers
- `results/` — per-condition metrics, out-of-fold predictions, aggregate tables and figures
- `tests/` — checks that the corrected arm cannot see held-out samples

Large data are kept outside the repository under `/data/rba4/`.
