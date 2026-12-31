"""N0080: TCGA-CESC HiSeqV2 + clinical matrix -> 290 patients x 187 VM-related genes, log2 RSEM, unstandardised.

The gene-wise z-score is a fitted step and is therefore NOT applied here; it is a Stage in run.py.
The cohort is assembled exactly as the authors' released scripts do it (建模_01, 建模_03):
  - sample barcodes truncated to the first three fields (TCGA-XX-YYYY);
  - DECEASED with a positive days_to_death -> (days/30.4375, 1); LIVING with a positive
    days_to_last_followup -> (days/30.4375, 0); everyone else dropped;
  - the 190 symbols of Supplementary Table S1 intersected with the expression matrix.
"""
import csv, gzip, re
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0080")
OUT = Path("/data/rba4/processed/N0080"); OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent

# ---- the 190 VM-related gene symbols of Supplementary Table S1 (pdftotext -layout of the supplement) ----
def vmrg_symbols():
    import subprocess
    txt = subprocess.run(["pdftotext", "-layout", str(RAW / "supp/manuscript-supplementary.pdf"), "-"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    i = next(k for k, l in enumerate(txt) if l.strip().startswith("symbol") and "relevance_score" in l)
    pat = re.compile(r"^\s*([A-Z0-9][A-Za-z0-9._-]*)\s+([0-9]+\.?[0-9]*)\s+(npj_\S+)\s*$")
    out = []
    for l in txt[i + 1:]:
        if l.strip().startswith("Table S2"): break
        m = pat.match(l)
        if m: out.append(m.group(1))
    return out

# ---- published Table S10: univariable HR and p of all 187 analysable genes, for verification ----
def table_s10():
    import subprocess
    txt = subprocess.run(["pdftotext", "-layout", str(RAW / "supp/manuscript-supplementary.pdf"), "-"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    i = next(k for k, l in enumerate(txt) if l.strip().startswith("gene") and "FDR_BH" in l)
    pat = re.compile(r"^\s*([A-Z0-9][A-Za-z0-9._-]*)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(yes|no)\s+(yes|no)\s*$")
    rows = []
    for l in txt[i + 1:]:
        if l.strip().startswith("Table S11"): break
        m = pat.match(l)
        if m: rows.append((m.group(1), float(m.group(2)), float(m.group(3)), m.group(5) == "yes"))
    return pd.DataFrame(rows, columns=["gene", "HR", "p", "selected_nominal"])

sid = lambda s: "-".join(s.split("-")[:3])

# ---- expression ----
expr = {}
with gzip.open(RAW / "HiSeqV2.gz", "rt", errors="replace") as f:
    hdr = f.readline().rstrip("\n").split("\t"); samples = hdr[1:]
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == len(hdr) and p[0]:
            try: expr[p[0]] = np.array([float(x) for x in p[1:]])
            except ValueError: pass
sm = {sid(s): i for i, s in enumerate(samples)}
print(f"HiSeqV2: {len(expr)} genes x {len(samples)} samples")

# ---- clinical / survival ----
clin = {}
with open(RAW / "CESC_clinicalMatrix", encoding="utf-8", errors="replace") as f:
    r = csv.reader(f, delimiter="\t"); h = next(r); ix = {k: i for i, k in enumerate(h)}
    def num(x):
        try: v = float(x); return v if v > 0 else np.nan
        except ValueError: return np.nan
    for row in r:
        k = sid(row[ix["sampleID"]])
        vs = row[ix["vital_status"]].strip().upper()
        td, tf = num(row[ix["days_to_death"]]), num(row[ix["days_to_last_followup"]])
        rec = None
        if vs == "DECEASED" and td == td: rec = (td / 30.4375, 1)
        elif vs == "LIVING" and tf == tf: rec = (tf / 30.4375, 0)
        if rec is not None:
            clin[k] = dict(OS_months=rec[0], event=rec[1],
                           age=num(row[ix["age_at_initial_pathologic_diagnosis"]]),
                           stage=row[ix["clinical_stage"]].strip(),
                           radiotherapy=row[ix["radiation_therapy"]].strip().upper())

common = [k for k in clin if k in sm]
idx = [sm[k] for k in common]
S = pd.DataFrame([clin[k] for k in common], index=common)
print(f"cohort: {len(common)} patients, {int(S.event.sum())} deaths, "
      f"radiotherapy YES {int((S.radiotherapy == 'YES').sum())} NO {int((S.radiotherapy == 'NO').sum())}")

# ---- the VM-related genes present in the matrix ----
vm = vmrg_symbols()
assert len(vm) == 190, len(vm)
genes = [g for g in vm if g in expr]
print(f"VMRGs listed {len(vm)}, analysable in the matrix {len(genes)}")
X = pd.DataFrame(np.column_stack([expr[g][idx] for g in genes]), index=common, columns=genes)
print("NaNs in the expression block:", int(np.isnan(X.values).sum()))

X.to_pickle(OUT / "expr.pkl")
S.to_pickle(OUT / "surv.pkl")
table_s10().to_csv(HERE / "published_table_s10.csv", index=False)
(HERE / "published_vmrg_symbols.txt").write_text("\n".join(vm) + "\n")
print("wrote", OUT / "expr.pkl", OUT / "surv.pkl")
