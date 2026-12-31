"""P0798 (doi:10.17179/excli2022-5602): the 2018 curated PARP-1 compounds -> the 881-bit PaDEL PubChem fingerprint.

The released repository deposits the curated bioactivity table (SMILES + active/inactive) and the fingerprint
matrix *after* the variance filter, but not the fingerprint matrix that goes into that filter. The 881 PubChem
(CACTVS) substructure keys are a fixed published definition computed per molecule, so they are recomputed here
with the same program the paper used (PaDEL-Descriptor, PubchemFingerprinter, -removesalt -standardizenitro),
and the result is checked column-by-column against the deposited post-filter matrix.

Outputs in /data/rba4/processed/P0798/:
  pubchem_fp.pkl   2018 x 881 DataFrame (index = ChEMBL id, in the paper's row order), uint8
  labels.pkl       Series, 1 = active (IC50 <= 1 uM), 0 = inactive (IC50 >= 10 uM)
  internal.npy     the row positions of the 1614 compounds the released code puts in the internal set
"""
import os, shutil, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]   # PaDEL needs `java`

RAW = Path("/data/rba4/raw/P0798")
OUT = Path("/data/rba4/processed/P0798"); OUT.mkdir(parents=True, exist_ok=True)
WORK = Path("/data/rba4/tmp/P0798"); WORK.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- curated bioactivity table
with zipfile.ZipFile(RAW / "Biological_activity.zip") as z:
    with z.open("PARP1_05_bioactivity_data_2class_pIC50.csv") as f:
        df = pd.read_csv(f)
assert df.shape[0] == 2018, df.shape
assert df["class"].value_counts().to_dict() == {"active": 1720, "inactive": 298}
# notebook cell 79: df.sort_values(by='class', ascending=True) before writing the .smi handed to PaDEL
df = df.sort_values(by="class", ascending=True, kind="stable").reset_index(drop=True)
assert df.molecule_chembl_id.is_unique

# ---------------------------------------------------------------- PubChem fingerprint (PaDEL)
fp_file = OUT / "pubchem_fp.pkl"
if not fp_file.exists():
    import padelpy
    from padelpy import padeldescriptor
    pd_dir = Path(padelpy.__file__).parent / "PaDEL-Descriptor"
    smi = WORK / "mols" / "molecule_pos_neg_sort.smi"; smi.parent.mkdir(exist_ok=True)
    df[["canonical_smiles", "molecule_chembl_id"]].to_csv(smi, sep="\t", index=False, header=False)
    xml = WORK / "PubchemFingerprinter.xml"
    names = [l.split('name="')[1].split('"')[0] for l in (pd_dir / "descriptors.xml").read_text().splitlines() if 'name="' in l]
    xml.write_text('<?xml version="1.0" ?>\n<Root>\n' + "\n".join(
        f'  <Group name=""><Descriptor name="{n}" value="{str(n == "PubchemFingerprinter").lower()}"/></Group>'
        for n in names) + "\n</Root>\n")
    out = WORK / "descriptors_output_PubchemFingerprinter.csv"
    if out.exists(): out.unlink()
    padeldescriptor(mol_dir=str(smi), d_file=str(out), descriptortypes=str(xml),
                    fingerprints=True, removesalt=True, standardizenitro=True,
                    retainorder=True, threads=8, maxruntime=-1)
    F = pd.read_csv(out).set_index("Name")
    F = F.reindex(df.molecule_chembl_id)                       # PaDEL may reorder; restore the paper's order
    assert F.shape[1] == 881, F.shape
    assert not F.isna().any().any(), F.isna().sum().sum()
    F = F.astype("uint8")
    F.to_pickle(fp_file)
F = pd.read_pickle(fp_file)

y = (df.set_index("molecule_chembl_id")["class"] == "active").astype(int)
y = y.reindex(F.index)
y.to_pickle(OUT / "labels.pkl")

# ---------------------------------------------------------------- the released code's internal/external split
# notebook cell 112: X2 = remove_low_variance(X, 0.01); train_test_split(X2, y, test_size=0.2, random_state=42)
from sklearn.model_selection import train_test_split
tr, te = train_test_split(np.arange(len(F)), test_size=0.2, random_state=42)
np.save(OUT / "internal.npy", np.sort(tr)); np.save(OUT / "external.npy", np.sort(te))

# ---------------------------------------------------------------- check against the deposited post-filter matrix
with zipfile.ZipFile(RAW / "PARP1_oversampling_lowvarianceremoved_datasplit.zip") as z:
    with z.open("oversampling_PubChem_removed_low_variance_0.1.csv") as f:
        D = pd.read_csv(f)
D.index = F.index                       # row order verified below against the deposited X_train / X_test
D.astype("uint8").to_pickle(OUT / "pubchem_fp_deposited_filtered.pkl")
with zipfile.ZipFile(RAW / "PARP1_oversampling_lowvarianceremoved_datasplit.zip") as z:
    Xt = pd.read_csv(z.open("oversampling_PubChem_X_train.csv")); yt = pd.read_csv(z.open("oversampling_PubChem_y_train.csv"))
    Xe = pd.read_csv(z.open("oversampling_PubChem_X_test.csv"))
split_ok = bool(np.array_equal(D.values[tr], Xt.values) and np.array_equal(D.values[te], Xe.values)
                and np.array_equal(y.values[tr], yt.values.ravel()))

keep = (F.values.var(0) > 0.01)
mine = set(F.columns[keep]); theirs = set(D.columns)
agree = int(np.array_equal(F.loc[:, sorted(theirs)].values, D[sorted(theirs)].values))
report = dict(n_compounds=len(F), n_bits=F.shape[1],
              deposited_kept_bits=len(theirs), my_kept_bits=len(mine),
              kept_bits_identical=sorted(mine) == sorted(theirs),
              values_identical_on_kept_bits=bool(agree),
              cellwise_agreement_on_deposited_bits=float((F[sorted(theirs)].values == D[sorted(theirs)].values).mean()),
              deposited_split_reproduced=split_ok,
              n_internal=len(tr), internal_active=int(y.values[np.sort(tr)].sum()),
              internal_inactive=int((1 - y.values[np.sort(tr)]).sum()),
              n_external=len(te), external_active=int(y.values[np.sort(te)].sum()))
(Path(__file__).parent / "prepare_check.json").write_text(__import__("json").dumps(report, indent=1))
print(report)
