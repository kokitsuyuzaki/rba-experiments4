# Environment (give this to every study agent)

- Repository: `/home/ubuntu/rba-experiments4` (branch `rba4-audit`). **Do not run any git command**; the coordinator commits.
- Python: `/data/conda/envs/rba4-py/bin/python` (numpy, scipy, pandas, scikit-learn, statsmodels, xgboost, lightgbm,
  imbalanced-learn, lifelines, scikit-survival, tensorly, umap-learn, boruta_py, skrebate, rdkit, nibabel, h5py, lxml, pytest).
  R: `/data/conda/envs/rba4-r/bin/Rscript` (data.table, survival, glmnet, ranger, randomForestSRC, caret, e1071, pROC,
  xgboost, Boruta, limma, edgeR, DESeq2, sva, affy, affxparser, GEOquery). Add a package with
  `exec 9>/data/rba/locks/conda.lock; flock 9; /data/conda/miniforge3/bin/mamba install -y -n rba4-py <pkg>`.
- Run study code as `cd /home/ubuntu/rba-experiments4 && PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python studies/<ID>/run.py`.
- Large data: `/data/rba4/raw/<ID>/`, `/data/rba4/processed/<ID>/`, released code clones in `/data/rba4/src/<ID>/`
  (clone read-only, copy before running). Scratch: `/data/rba4/tmp`. Never put data files in the repository.
- Full text already fetched: `/data/rba4/raw/fulltext/<PMCID>.xml.gz` (JATS XML). Seed paper metadata:
  `literature/seed_metadata.tsv`. 32 cores, one L40S GPU shared with other work: keep to CPU unless the paper needs a GPU.
- Downloads: `/data/conda/envs/rba4-py/bin/python scripts/download/fetch.py <ID> <manifest.tsv>` with a TSV of
  `name url [size]`. It is resumable and records sizes and SHA256 in `studies/<ID>/downloads.tsv`.
- The evaluation library is `scripts/rba4/` (`core.py` conditions and folds, `steps.py` fittable preprocessing with
  out-of-sample extensions, `metrics.py` metrics, paired bootstrap, result files). Read it before writing a pipeline.
  `tests/test_core.py` is the contract it satisfies; run `PYTHONPATH=scripts /data/conda/envs/rba4-py/bin/python -m pytest -q tests`.
