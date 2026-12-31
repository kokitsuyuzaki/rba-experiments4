# Brief for a study agent (RBA4)

You audit **one published paper**. Everything you write must be checkable by someone who has only the paper,
the public data and this repository. Read `docs/analysis_plan.md` first; it fixes the conditions, the metrics
and the stopping rules, and it must not be changed to fit a result.

## What you deliver
```
studies/<ID>/meta.yaml        paper, data, leakage classification with quoted evidence, primary target, reproduction fidelity
studies/<ID>/prepare.py       download/parse -> a matrix (or tensor) plus labels under /data/rba4/processed/<ID>/
studies/<ID>/run.py           the conditions, via scripts/rba4; writes results/reproduction/<ID>_metrics.tsv and predictions
studies/<ID>/notes.md         prose: what reproduced, what the correction changed, what could not be done
studies/<ID>/downloads.tsv    written by scripts/download/fetch.py (url, bytes, sha256, time)
```
Large files live in `/data/rba4/{raw,processed}/<ID>/`, never in the repository.

## Order of work
1. **Read the paper.** Full text is usually at `/data/rba4/raw/fulltext/<PMCID>.xml.gz`; otherwise fetch it.
   Quote, in `meta.yaml`, the sentences that fix the order of operations, with their section titles. If the text
   is ambiguous and released code settles it, record both and mark the evidence level E3.
2. **Classify the leak** (L1 supervised selection, L2 unsupervised preprocessing, L3 representation learning,
   L4 component selection, L5 resampling, L6 selection on the reporting CV) and the evidence level E1-E6.
   A per-sample transform that uses nothing from other samples is **not** a leak: per-sample scaling,
   log transforms, fixed external references, visualisation-only projections. Say which information crossed from
   the held-out samples to the fitted steps. If the answer is "none", record E5 and stop; that is a result.
3. **Get the data.** Use `scripts/download/fetch.py <ID> <manifest.tsv>`. Success means the file parses, the
   sample count and the labels match the paper, and the matrix is the one that goes **into** the step in question.
   A matrix that is already feature-selected cannot test selection leakage: record `RAW_MISSING` and stop.
   Never apply for access, never write to authors, never log in anywhere, never use a different cohort.
4. **Write the pipeline** with `rba4.Pipe` and `rba4.Stage`. Each fitted step is one `Stage` with a `leak` label;
   per-sample transforms get `leak=""`. Then `run_conditions(...)` gives A (every labelled stage fitted on all
   samples, i.e. the paper's order), B (all of them fitted inside the fold), and one C and K condition per stage.
   Use the paper's cross-validation scheme, its model, its hyperparameters and its metric.
5. **Check A against the paper** (condition A0 if the authors' own code and split can be rerun). Record the
   published value and the reproduction verdict by the rule in the plan. Do not tune anything to close a gap;
   an unexplained gap is reported, not fixed.
6. **Run `python -m pytest -q tests`** and add a study-specific test if the pipeline has a custom step.

## Rules that decide whether the work counts
- A and B must evaluate **the same real samples** with the same folds, seeds, model and search budget. Synthetic
  samples are never evaluated; if the paper evaluated them, that is condition A0 and is reported separately.
- When the paper chooses a feature count, a rank or a model, condition B selects it by an inner cross-validation
  inside each outer training set. If the paper fixed them, do not add an inner loop.
- For a decomposition, state how a held-out sample enters the training space: fixed factors for the other modes
  and least squares, or non-negative least squares, for its own coordinates. `rba4.steps` has these for PCA, NMF,
  CP and Tucker. If no honest out-of-sample extension exists, record `NO_OOS_EXTENSION` and report the structure
  as the finding instead of inventing a substitute.
- 20 seeds for k-fold or hold-out, 1 for leave-one-out (10 if the model is stochastic). Keep runtime per condition
  under about an hour; if it will not fit, reduce seeds and record it.
- Report improvements and null results exactly as you report drops. Nothing here is expected to get worse.
- Never invent a number, a quotation, an accession or a reference. "Not determined, because ..." is a valid entry.

## Worked example
`studies/P1291/` is the model to copy: a paper whose feature selection, both principal component analyses and the
choice of component all used every sample and all their labels, reproduced to the reported probe count, p-value
and confusion table, and whose accuracy does not move when all of that is recomputed inside the folds.

## Recording how many features the selection step kept

If the analysis has a selection step, record in `studies/<ID>/results.json` the number of features it keeps
under the authors' order of operations, under the key `n_selected_all_samples` (or `n_selected_A`), and the
number it keeps inside each fold if you measure that too. The aggregation reads only those key names, because a
key like `n_genes` usually holds the size of the input matrix and reading it as a selection count would put a
wrong number on Figure 4. A study that records neither is counted as not reporting it, and the figure panel
says so rather than guessing.

## Two defects found in finished studies, which you must not repeat

**The arm named `B` is the one the audit reports.** `scripts/statistics/aggregate.py` reads the conditions
named exactly `A` and `B` and reports their difference as the correction effect, and your verdict is checked
against that difference. One study was found with a preprocessing-only arm named `B` while the plan's fully
corrected arm was named `B_nested`; the table would have carried a 2.7-point difference beside a verdict
derived from 8.4 points, and re-running it cost hours. If you run more than one corrected arm, the plan's
B — every step that learns from data fitted inside the training part of each outer fold, with nothing left
outside — wears the name `B`, and each extra arm is named and explained in `meta.yaml`, `notes.md` or the
script that builds it. `tests/test_arms.py` refuses an arm that is explained nowhere.

**`primary.metric` is a key, not a description.** It must be the exact string the metrics file uses
(`auroc`, `balanced_accuracy`, `cindex`, …), not `AUC`, not the paper's own name for the quantity, and not a
sentence describing it. Four studies in a row failed `tests/test_studies.py` on this. Where the paper calls
the quantity something else, put its own words in `metric_note` beside the key — `studies/N0089` and
`studies/N0350` show the pattern — so that both the paper's name and the audit's key are on the record.
