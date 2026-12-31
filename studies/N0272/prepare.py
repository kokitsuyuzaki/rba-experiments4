"""N0272 (doi:10.1186/s13148-022-01347-y) -> the raw beta matrix and the hypertension labels.

BioStudies S-BSST831 holds two matrices.  BetaValue_Raw.txt is the per-probe beta value before the
"preprocessQuantile" normalisation, for the 731,635 CpG sites that passed the ChAMP probe filter, and
is therefore the input of the first step under audit.  BetaValue_Normalized.txt is the authors'
normalised matrix and is not used here.

Labels come from Additional file 1: Table S5 (publisher's static content), whose Sample column S1-S255
maps one-to-one onto the matrix columns S_1-S_255.  Hypertension_type gives PA / CS / PPGL (endocrine
hypertension, EHT) and PHT (primary hypertension); the primary comparison is EHT (n = 213) against
PHT (n = 42).

The submission contains no sample sheet, so the Slide (Sentrix barcode) used for the paper's ComBat
correction is not public; see notes.md.
"""
import json, subprocess
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0272")
DROPPED = {}
OUT = Path("/data/rba4/processed/N0272"); OUT.mkdir(parents=True, exist_ok=True)


def main():
    s5 = pd.read_excel(RAW / "TableS5_sample_characteristics.xlsx")
    assert len(s5) == 255, len(s5)
    s5["col"] = "S_" + s5.Sample.str.replace("S", "", regex=False)
    s5["eht"] = (s5.Hypertension_type != "PHT").astype(int)

    def parse(src, dst, probefile):
        """Read one matrix.  The BioStudies FIRE endpoint serves BetaValue_Normalized.txt with an
        error document spliced into the middle of three data lines -- twice, on two independent
        downloads, with a byte count that still matches Content-Length -- so those lines are dropped
        here and counted.  BetaValue_Raw.txt contains none."""
        if (OUT / dst).exists():
            return
        head = pd.read_csv(RAW / src, sep="\t", nrows=1)
        n_lines = int(subprocess.run(["wc", "-l", str(RAW / src)], capture_output=True, text=True,
                                     check=True).stdout.split()[0])
        pr = subprocess.Popen(["grep", "-v", "<Error>", str(RAW / src)], stdout=subprocess.PIPE)
        B = pd.read_csv(pr.stdout, sep="\t", index_col=0, dtype={c: np.float32 for c in head.columns})
        assert pr.wait() in (0, 1)
        assert list(B.columns) == list(s5.col), (B.columns[:3], s5.col[:3])
        DROPPED[src] = n_lines - 1 - len(B)
        np.save(OUT / dst, B.to_numpy(np.float32).T)                  # samples x probes
        (OUT / probefile).write_text("\n".join(B.index))

    parse("BetaValue_Raw.txt", "beta_raw.npy", "probes.txt")
    # the authors' own matrix, after preprocessQuantile and the ComBat correction of the Slide batch
    # effect; the only route to the paper's pipeline, whose Slide variable is not public
    if (RAW / "BetaValue_Normalized.txt").exists():
        parse("BetaValue_Normalized.txt", "beta_norm.npy", "probes_norm.txt")
    X = np.load(OUT / "beta_raw.npy", mmap_mode="r")
    probes = (OUT / "probes.txt").read_text().split()
    s5.to_pickle(OUT / "samples.pkl")

    def msd(A):
        b = np.clip(np.asarray(A, np.float32), 1e-4, 1 - 1e-4)
        return np.log2(b / (1 - b)).std(0, ddof=1)

    sd = msd(X)
    norm = {}
    if (OUT / "beta_norm.npy").exists():
        N = np.load(OUT / "beta_norm.npy", mmap_mode="r")
        pn = (OUT / "probes_norm.txt").read_text().split()
        sdn = msd(N)
        norm = dict(norm_shape=[int(v) for v in N.shape],
                    norm_probes_same_as_raw=bool(pn == probes),
                    norm_n_probes_mvalue_sd_gt_0p4=int((sdn > 0.4).sum()))
    rep = dict(n_samples=int(X.shape[0]), n_probes=int(X.shape[1]),
               probes_reported_by_paper=731635,
               hypertension_type=s5.Hypertension_type.value_counts().to_dict(),
               n_eht=int(s5.eht.sum()), n_pht=int((s5.eht == 0).sum()),
               beta_min=float(np.asarray(X).min()), beta_max=float(np.asarray(X).max()),
               n_probes_mvalue_sd_gt_0p4_all_samples=int((sd > 0.4).sum()),
               probes_reported_after_sd_filter=48452,
               slide_batch_available=False, corrupt_lines_dropped=DROPPED, **norm)
    for k, v in rep.items():
        print(f"{k}: {v}")
    (OUT / "prepare_report.json").write_text(json.dumps(rep, indent=1))
    print("probe[0]", probes[0], "sample[0]", s5.col.iloc[0])


if __name__ == "__main__":
    main()
