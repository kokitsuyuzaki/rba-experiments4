"""N0203 (doi:10.3390/genes15030312) -> the KnowSeq expression matrices and the per-fold recomputations.

Three steps:
  1. prepare.R   the authors' preprocessing rerun with KnowSeq 1.24.0: class assignment from their GDC
                 sample sheet, the same set.seed(3) undersampling to 300 + 300 + 25, CQN expression
                 values, RNAseqQA outlier removal, and batchEffectRemoval(method = "sva") over every
                 quality sample.  STAR counts come from the UCSC Xena GDC mirrors of the same files.
  2. this file   the outer folds: stratified 5-fold, as many seeds as SEEDS, written for R to read.
  3. folds.R     per fold, the SVA correction refitted on the training samples (frozen SVA for the
                 held-out ones) and the fold's own DEG + MRMR signature.

Run with no argument to do all three; "matrix" or "folds" to do one.
"""
import subprocess, sys, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts")]
from rba4 import splits

OUT = Path("/data/rba4/processed/N0203")
RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"
HERE = Path(__file__).parent
SEEDS = range(5)      # 5 of the paper's 20 repetitions: one SVA refit per fold is minutes on this
K = 5                 # machine, so 20 seeds would not fit the budget.  Recorded in notes.md.
NWORK = 4             # the machine is heavily loaded; four parallel R processes at most


def load_matrices():
    genes = (OUT / "genes.txt").read_text().split()
    samples = (OUT / "samples.txt").read_text().split()
    labels = np.array((OUT / "labels.txt").read_text().split())
    shape = (len(genes), len(samples))
    def rd(name):
        return np.fromfile(OUT / name, dtype=np.float32).reshape(shape, order="F").T   # samples x genes
    return genes, samples, labels, rd


def write_folds():
    genes, samples, labels, _ = load_matrices()
    rows = []
    for seed in SEEDS:
        for f, (tr, te) in enumerate(splits(labels, "stratified", K, seed), start=1):
            rows.append(dict(seed=seed, fold=f, n_train=len(tr), n_test=len(te),
                             train=",".join(map(str, tr))))
    pd.DataFrame(rows).to_csv(OUT / "folds.tsv", sep="\t", index=False)
    print(f"folds.tsv: {len(rows)} folds over {len(samples)} samples; classes "
          f"{dict(zip(*np.unique(labels, return_counts=True)))}")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "matrix"):
        subprocess.run([RSCRIPT, str(HERE / "prepare.R")], check=True)
    if what in ("all", "folds"):
        write_folds()
        # one SVA refit per fold is several minutes, so the folds are shared over NWORK processes;
        # the first chunk also computes the all-sample DEG and MRMR reference
        n = len(pd.read_csv(OUT / "folds.tsv", sep="\t"))
        edges = np.linspace(1, n + 1, NWORK + 1).astype(int)
        procs = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a:
                log = open(OUT / f"folds_{a}_{b - 1}.log", "w")
                procs.append(subprocess.Popen([RSCRIPT, str(HERE / "folds.R"), str(a), str(b - 1)],
                                              stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        assert all(c == 0 for c in codes), codes
    genes, samples, labels, rd = load_matrices()
    Q, B = rd("quality_matrix.f32"), rd("batch_matrix.f32")
    rep = dict(n_genes=len(genes), n_quality_samples=len(samples),
               class_counts={k: int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
               paper_quality_samples=dict(CERVIX_TUMOR=295, CORPUS_TUMOR=284, HEALTHY=21),
               n_sv=int((OUT / "n_sv.txt").read_text().strip()),
               sva_shift_rms=float(np.sqrt(np.mean((Q - B) ** 2))),
               degs_all_samples=(OUT / "degs_all_samples.txt").read_text().split()
               if (OUT / "degs_all_samples.txt").exists() else [],
               mrmr_top3_all_samples=(OUT / "mrmr_top3_all_samples.txt").read_text().split()
               if (OUT / "mrmr_top3_all_samples.txt").exists() else [],
               published_signature=["VWCE", "CLDN15", "ADCYAP1R1"],
               seeds=list(SEEDS), k=K)
    for k, v in rep.items():
        print(f"{k}: {v if not isinstance(v, list) or len(v) < 25 else str(v[:25]) + ' ...'}")
    (OUT / "prepare_report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
