"""N0223 — build the TCGA-THCA matrices this audit needs.

Inputs (already fetched, see studies/N0223/downloads.tsv):
  /data/rba4/raw/N0223/TCGA-THCA.star_counts.tsv.gz   log2(STAR count + 1), 60660 genes x 572 samples, Xena GDC hub
  /data/rba4/raw/N0223/TCGA-THCA.survival.tsv.gz      OS.time (days) and OS event per sample barcode
  /data/rba4/raw/N0223/TCGA-THCA.clinical.tsv.gz      age / gender / stage, for the Table 1 cross-check
  /data/rba4/raw/N0223/gencode.v36.annotation.gtf.gene.probemap   Ensembl gene id -> symbol (Xena)

Outputs under /data/rba4/processed/N0223/:
  expr.npy        float32, samples x genes, log2(count+1) exactly as deposited
  genes.tsv       ensembl id, symbol
  samples.tsv     barcode, patient, sample_type (tumour/normal/metastatic), in_deg, in_surv, OS.time, OS
  prepare_check.json  the counts this script reproduced, against the paper's own

The paper's two sample sets are different and this script keeps them apart:
  * the differential-expression set: "we identified 3451 DEGs from 510 THCA samples and 58 normal samples"
  * the survival cohort: Table 1 totals 502 patients (251 training + 251 test)
"""
import gzip, json
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0223")
OUT = Path("/data/rba4/processed/N0223")
OUT.mkdir(parents=True, exist_ok=True)


def sample_type(barcode: str) -> str:
    """TCGA barcode position 4 is the sample type: 01/03..09 tumour, 06 metastatic, 10..19 normal."""
    code = int(barcode.split("-")[3][:2])
    if code == 6:
        return "metastatic"
    if code < 10:
        return "tumour"
    return "normal"


def main() -> None:
    probe = pd.read_csv(RAW / "gencode.v36.annotation.gtf.gene.probemap", sep="\t")
    sym = dict(zip(probe["id"], probe["gene"]))

    with gzip.open(RAW / "TCGA-THCA.star_counts.tsv.gz", "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        barcodes = header[1:]
        ids, rows = [], []
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            ids.append(parts[0])
            rows.append(parts[1:])
    expr = np.asarray(rows, dtype=np.float32).T          # samples x genes
    ids = np.asarray(ids)
    symbols = np.asarray([sym.get(i, i) for i in ids])

    surv = pd.read_csv(RAW / "TCGA-THCA.survival.tsv.gz", sep="\t").set_index("sample")
    s = pd.DataFrame({"barcode": barcodes})
    s["patient"] = s.barcode.str.slice(0, 12)
    s["sample_type"] = s.barcode.map(sample_type)
    s["OS.time"] = s.barcode.map(surv["OS.time"])
    s["OS"] = s.barcode.map(surv["OS"])

    # the differential-expression set: every tumour (primary or metastatic) against every normal
    s["in_deg"] = s.sample_type.isin(["tumour", "metastatic"]) | (s.sample_type == "normal")

    # the survival cohort: primary tumours with complete OS, one sample per patient (lowest barcode wins,
    # which is the vial-A sample where a patient has both an A and a B vial)
    elig = (s.sample_type == "tumour") & s["OS.time"].notna() & s["OS"].notna() & (s["OS.time"] > 0)
    first = s[elig].sort_values("barcode").groupby("patient").head(1).index
    s["in_surv"] = False
    s.loc[first, "in_surv"] = True

    np.save(OUT / "expr.npy", expr)
    pd.DataFrame({"ensembl": ids, "symbol": symbols}).to_csv(OUT / "genes.tsv", sep="\t", index=False)
    s.to_csv(OUT / "samples.tsv", sep="\t", index=False)

    check = {
        "n_samples_deposited": int(len(s)),
        "n_genes": int(len(ids)),
        "n_tumour_primary": int((s.sample_type == "tumour").sum()),
        "n_metastatic": int((s.sample_type == "metastatic").sum()),
        "n_normal": int((s.sample_type == "normal").sum()),
        "n_deg_tumour_all": int(s.sample_type.isin(["tumour", "metastatic"]).sum()),
        "n_surv_cohort": int(s.in_surv.sum()),
        "paper_deg_set": "510 THCA samples and 58 normal samples (Discussion)",
        "paper_surv_cohort": "502 patients, 251 training + 251 test (Table 1)",
        "nine_published_genes": {
            g: (ids[symbols == g].tolist() or None) for g in
            ["FAAHP1", "TP73-AS1", "WDFY3-AS2", "LINC01184", "AL365259.1",
             "TMEM184A", "AC007255.1", "IQANK1", "AC084375.1"]
        },
    }
    (OUT / "prepare_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
