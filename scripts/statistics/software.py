#!/usr/bin/env python3
"""Record the software the audit ran on, for Supplementary Table S10.

The versions are read from the environments themselves rather than from the specification files, so the table
describes what actually ran. Package lists are long, so only the packages the analysis imports are reported,
plus the interpreter and the operating system.
"""
import json, platform, subprocess
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[2]
ENVS = {"rba4-py": "/data/conda/envs/rba4-py", "rba4-r": "/data/conda/envs/rba4-r",
        "rba4-doc": "/data/conda/envs/rba4-doc"}
PY_WANT = ["python", "numpy", "scipy", "pandas", "scikit-learn", "statsmodels", "xgboost", "lightgbm",
           "catboost", "imbalanced-learn", "tensorly", "matplotlib", "pyyaml", "joblib", "lifelines",
           "scikit-survival", "neurocombat-sklearn", "h5py", "pyarrow", "pytest"]
R_WANT = ["r-base", "bioconductor-affy", "bioconductor-affxparser", "bioconductor-limma",
          "bioconductor-sva", "bioconductor-oligo", "bioconductor-biobase", "r-mass", "r-glmnet",
          "r-randomforest", "r-survival"]
DOC_WANT = ["pandoc", "typst", "texlive-core"]


def packages(prefix: str, want: list[str]) -> list[dict]:
    meta = Path(prefix) / "conda-meta"
    if not meta.is_dir():
        return []
    rows = []
    for f in sorted(meta.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get("name") in want:
            rows.append(dict(package=d["name"], version=d.get("version", ""), build=d.get("build", ""),
                             channel=d.get("channel", "").rsplit("/", 1)[-1]))
    return rows


def main():
    rows = []
    for env, prefix in ENVS.items():
        want = PY_WANT if env.endswith("py") else R_WANT if env.endswith("r") else DOC_WANT
        for p in packages(prefix, want):
            rows.append(dict(environment=env, **p))
    uname = platform.uname()
    rows.append(dict(environment="host", package="operating system",
                     version=f"{uname.system} {uname.release}", build=uname.machine, channel=""))
    try:
        cores = int(subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip())
        rows.append(dict(environment="host", package="logical cores", version=str(cores), build="", channel=""))
    except Exception:
        pass
    head = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rows.append(dict(environment="host", package="analysis commit", version=head, build="", channel=""))
    out = R / "results/tables/software.tsv"
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"{len(rows)} rows -> {out}")


main()
