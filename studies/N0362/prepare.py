"""N0362: rebuild the two inputs of the Precily CCLE/GDSC analysis.

1. The gene-symbol log2(TPM + 1) matrix the GSVA step reads. Source: CCLE_RNAseq_rsem_genes_tpm_20180929,
   57,820 Ensembl gene ids x 1,019 cell lines. The paper's gene sets are MSigDB c2.CP v6.1 symbol sets, so the
   Ensembl ids are mapped to HGNC symbols with the HGNC complete set, and TPM is summed within a symbol before
   the log. The 550 cell lines are the ones the released CCLE_GSVA_SCORES.RData carries, matched on the CCLE
   column name with the tissue suffix stripped; six of them are deposited under a different spelling and are
   mapped by hand (see ALIAS), including the two "TT" lines that the stripped name cannot tell apart.

2. The (cell line, drug) pairs with their LN IC50 and their 100 drug-descriptor columns, read out of the
   released Data/CCLE_GDSC_Training_data.zip. The 1,329 pathway columns of that file are *not* read: they are
   the artefact of the step under test and are recomputed here. The drug descriptors are SMILESVec embeddings
   of PubChem SMILES, produced by an external pretrained model that cannot be rerun, so the released columns
   are used as the fixed external drug representation they are.

Outputs under /data/rba4/processed/N0362/:
   ccle_log2tpm.tsv.gz    39,859 symbols x 550 cell lines
   pairs_gdsc.parquet     80,056 rows: cell_line, drug, d0..d99, ln_ic50
"""
import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/data/rba4/raw/N0362")
SRC = Path("/data/rba4/src/N0362")
OUT = Path("/data/rba4/processed/N0362")

#: cell lines whose CCLE column name, with the tissue suffix stripped, is not the name the released GSVA score
#: matrix uses. TT_OESOPHAGUS and TT_THYROID both strip to "TT"; the deposit distinguishes them by cancer code.
ALIAS = {"786O": "7860", "EOL1": "EOL1CELL", "RH30": "SJRH30", "U266B1": "U266"}
EXPLICIT = {"TT_OESOPHAGUS": "TT_ESCA", "TT_THYROID": "TT_THCA"}


def ccle_name(col):
    if col in EXPLICIT:
        return EXPLICIT[col]
    s = col.split("_")[0]
    return ALIAS.get(s, s)


def expression(cell_order):
    tpm = pd.read_csv(RAW / "CCLE_RNAseq_rsem_genes_tpm.txt.gz", sep="\t", low_memory=False)
    tpm["ens"] = tpm.gene_id.str.split(".").str[0]
    h = pd.read_csv(RAW / "hgnc_complete_set.txt", sep="\t", low_memory=False,
                    usecols=["symbol", "ensembl_gene_id"])
    h = h[h.ensembl_gene_id.notna()]
    tpm["symbol"] = tpm.ens.map(dict(zip(h.ensembl_gene_id, h.symbol)))
    cells = [c for c in tpm.columns if c not in ("gene_id", "transcript_ids", "ens", "symbol")]
    inv = {ccle_name(c): c for c in cells}
    missing = [w for w in cell_order if w not in inv]
    assert not missing, f"cell lines absent from the CCLE matrix: {missing}"
    cols = [inv[w] for w in cell_order]
    G = tpm[tpm.symbol.notna()][["symbol"] + cols].groupby("symbol").sum()
    M = pd.DataFrame(np.log2(G.to_numpy(float) + 1.0), index=G.index, columns=cell_order)
    print(f"expression: {M.shape[0]} symbols x {M.shape[1]} cell lines "
          f"({tpm.symbol.notna().sum()} of {len(tpm)} Ensembl ids mapped)")
    return M


def pairs():
    z = zipfile.ZipFile(SRC / "Data/CCLE_GDSC_Training_data.zip")
    name = z.infolist()[0].filename
    r = csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8"))
    hdr = next(r)
    assert len(hdr) == 1432, len(hdr)
    assert hdr[0].endswith("CELL_LINE_NAME") and hdr[1].endswith("DRUG_NAME"), hdr[:2]
    assert hdr[1331:1334] == ["X1", "X2", "X3"] and hdr[1431] == "LN_IC50", (hdr[1331:1334], hdr[1431])
    rows = [[x[0], x[1]] + x[1331:1431] + [x[1431]] for x in r]
    cols = ["cell_line", "drug"] + [f"d{i}" for i in range(100)] + ["ln_ic50"]
    d = pd.DataFrame(rows, columns=cols)
    for c in cols[2:]:
        d[c] = d[c].astype(float)
    print(f"pairs: {len(d)} rows, {d.cell_line.nunique()} cell lines, {d.drug.nunique()} drugs")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pairs()
    cell_order = sorted(d.cell_line.unique())
    assert len(cell_order) == 550, len(cell_order)
    d.to_parquet(OUT / "pairs_gdsc.parquet")
    M = expression(cell_order)
    M.to_csv(OUT / "ccle_log2tpm.tsv.gz", sep="\t", float_format="%.6g")
    print(f"wrote {OUT / 'ccle_log2tpm.tsv.gz'} and {OUT / 'pairs_gdsc.parquet'}")
    print(f"published counts: 550 cell lines, 173 drugs, 80,056 pairs -> "
          f"{len(cell_order)}, {d.drug.nunique()}, {len(d)}")


if __name__ == "__main__":
    main()
