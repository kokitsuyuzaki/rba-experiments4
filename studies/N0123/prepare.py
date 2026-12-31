"""N0123 - GSE175699 (65 ICI-treated stage IV melanoma cutaneous metastases, Illumina EPIC).

Builds, under /data/rba4/processed/N0123/:

  beta_ici.npy       866,895 x 65 float32, the deposited beta values, as GEO serves them
  cpgs_ici.npy       the 866,895 probe ids, in file order
  samples_ici.npy    the 65 sample titles (FFM_1..39, B_1..14, WUE_1..12), in file order
  epic_anno.tsv      probe -> chromosome and annotated-SNP flags (written by the R step, see notes.md)
  beta_filt.npy      the filtered matrix the 5000-most-variable selection runs on
  cpgs_filt.npy      its probe ids
  pheno.tsv          sample metadata parsed from the series matrix, including the iRECIST response

The probe filters below stand in for the paper's "CpGs were filtered according to detection p-values, and
annotated single nucleotide polymorphisms, sites on the sex chromosomes and potentially cross-reactive sites
were discarded".  They sit UPSTREAM of every condition and are identical in all of them, so they cannot move
the A-versus-B contrast; they only affect how faithfully the authors' 5000-CpG set is reproduced.  Each
departure is recorded in meta.yaml under reproduction.assumptions.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np

RAW = Path("/data/rba4/raw/N0123")
OUT = Path("/data/rba4/processed/N0123")
OUT.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- beta values
def load_beta() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deposited beta values -> (cpgs x samples) float32, probe ids, sample titles. Cached as .npy."""
    fb, fc, fs = OUT / "beta_ici.npy", OUT / "cpgs_ici.npy", OUT / "samples_ici.npy"
    if fb.exists() and fc.exists() and fs.exists():
        return np.load(fb), np.load(fc), np.load(fs)
    with gzip.open(RAW / "GSE175699_beta_values.csv.gz", "rt") as fh:
        r = csv.reader(fh)
        samples = next(r)[1:]
        cpgs, rows = [], []
        for row in r:
            cpgs.append(row[0])
            rows.append(np.array([np.nan if v in ("NA", "") else float(v) for v in row[1:]], dtype=np.float32))
    B = np.vstack(rows)
    np.save(fb, B)
    np.save(fc, np.array(cpgs))
    np.save(fs, np.array(samples))
    return B, np.array(cpgs), np.array(samples)


# ----------------------------------------------------------------------------- phenotype
_KEYMAP = {
    "tissue": "tissue",
    "gender": "sex",
    "age": "age",
    "brafmut (1 yes, 0 no)": "braf",
    "nrasmut (1 yes, 0 no)": "nras",
    "localization": "localization",
    "brain metastasis (1 yes, 0 no)": "brain_met",
    "tissue in relation to ici treatment": "ici_timing",
    "ici response (dc disease control, pd progressive disease, unk unknown)": "ici_response",
}


def load_pheno(samples: np.ndarray) -> list[dict]:
    """Parse !Sample_characteristics_ch1 lines of the series matrix into one record per sample."""
    fields: dict[str, list[str]] = {}
    titles: list[str] = []
    with gzip.open(RAW / "GSE175699_series_matrix.txt.gz", "rt") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            parts = [p.strip('"') for p in line.rstrip("\n").split("\t")]
            tag, vals = parts[0], parts[1:]
            if tag == "!Sample_title":
                titles = vals
            elif tag == "!Sample_geo_accession":
                fields["gsm"] = vals
            elif tag == "!Sample_characteristics_ch1":
                key = vals[0].split(":")[0].strip()
                if key in _KEYMAP:
                    fields[_KEYMAP[key]] = [v.split(":", 1)[1].strip() if ":" in v else "" for v in vals]
    assert titles == list(samples), "series-matrix sample order differs from the beta-value column order"
    recs = []
    for i, t in enumerate(titles):
        r = {"sample": t, "site": re.match(r"[A-Z]+", t).group(0)}
        for k, v in fields.items():
            r[k] = v[i]
        recs.append(r)
    return recs


# ----------------------------------------------------------------------------- probe filtering
def filter_probes(B: np.ndarray, cpgs: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    anno_f = OUT / "epic_anno.tsv"
    if not anno_f.exists():
        raise SystemExit(
            f"{anno_f} is missing. Produce it once with studies/N0123/prepare_anno.R under the isolated\n"
            "annotation environment; see notes.md for the command."
        )
    chrom, snp = {}, {}
    with open(anno_f) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            chrom[row["probe"]] = row["chr"]
            snp[row["probe"]] = row["snp_cpg_sbe"] == "TRUE"

    rep: dict[str, int] = {"deposited": int(len(cpgs))}
    keep = np.array([c.startswith("cg") for c in cpgs])
    rep["after_cg_only"] = int(keep.sum())
    keep &= np.array([c in chrom for c in cpgs])
    rep["after_in_epic_annotation"] = int(keep.sum())
    keep &= np.array([chrom.get(c) not in ("chrX", "chrY") for c in cpgs])
    rep["after_drop_sex_chromosomes"] = int(keep.sum())
    keep &= np.array([not snp.get(c, False) for c in cpgs])
    rep["after_drop_snp_at_cpg_or_sbe"] = int(keep.sum())
    keep &= ~np.isnan(B).any(axis=1)
    rep["after_drop_any_missing"] = int(keep.sum())
    return B[keep], cpgs[keep], rep


def main() -> None:
    B, cpgs, samples = load_beta()
    pheno = load_pheno(samples)
    Bf, cf, rep = filter_probes(B, cpgs)
    np.save(OUT / "beta_filt.npy", Bf.astype(np.float32))
    np.save(OUT / "cpgs_filt.npy", cf)
    with open(OUT / "pheno.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pheno[0]), delimiter="\t")
        w.writeheader()
        w.writerows(pheno)

    resp = [p["ici_response"] for p in pheno]
    rep.update(
        n_samples=int(len(samples)),
        sites={s: sum(p["site"] == s for p in pheno) for s in sorted({p["site"] for p in pheno})},
        ici_response={v: resp.count(v) for v in sorted(set(resp))},
        n_irecist_evaluable=int(sum(v in ("DC", "PD") for v in resp)),
    )
    (OUT / "prepare_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
