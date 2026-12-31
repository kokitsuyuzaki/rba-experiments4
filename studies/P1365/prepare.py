"""P1365 (doi:10.1186/s13321-025-01066-5): the PKSmart human PK dataset -> the matrix that goes *into* the
feature selection and the standardisation, plus the nine predicted-animal-PK columns.

Inputs (all public, see downloads.tsv):
  data/Human_PK_data.csv, data/Animal_PK_data.csv   github.com/srijitseal/PKSmart
  PKSmart_local_implementation.zip                  zenodo 10.5281/zenodo.14212606 (the record the paper cites,
                                                    10.5281/zenodo.10611606, redirects to 14212662)
The Zenodo archive holds the authors' own selected-feature list, their fitted animal models and animal scalers,
which lets the predicted-animal-PK block be reproduced exactly rather than re-derived.

Steps
  1. log10 the four endpoints that the paper log-transforms (all but human_fup).
  2. Mordred (ignore_3D) and 2048-bit Morgan radius 2 from the standardised SMILES, exactly as notebook
     01_Predict_human_data_Morgan_Mordred.ipynb cells 7-14 do, for the human and the animal datasets.
  3. the nine animal PK predictions for all 1,283 human compounds, through the authors' released
     log_<endpoint>_model_FINAL.sav + scaler_<animal>.pkl + features_mfp_mordred_columns_<animal>_model.txt,
     i.e. notebook 03_..._mfp_mrd.ipynb cell 12 `predict_animal`.
  4. check the reproduction of the authors' unsupervised feature selection against their released
     features_mfp_mordred_columns_human.txt (504 names: 352 Mordred + 152 Morgan).

Outputs in /data/rba4/processed/P1365/:
  human_raw_features.pkl   1283 x (Mordred kept-after-dropna | Mfp0..Mfp2047), the input to the selection
  human_animal_pred.pkl    1283 x 9 predicted animal PK columns
  human_y.pkl              1283 x 5 endpoints (log10 except human_fup)
"""
import json, pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
RAW = Path("/data/rba4/raw/P1365")
ZEN = RAW / "zenodo/PKSmart_local_implementation/data"
SRC = Path("/data/rba4/src/P1365/data")
OUT = Path("/data/rba4/processed/P1365"); OUT.mkdir(parents=True, exist_ok=True)
ENDPOINTS = ["human_VDss_L_kg", "human_CL_mL_min_kg", "human_fup", "human_mrt", "human_thalf"]
LOGGED = ["human_VDss_L_kg", "human_CL_mL_min_kg", "human_mrt", "human_thalf"]
ANIMAL_COLS = ["dog_VDss_L_kg", "dog_CL_mL_min_kg", "dog_fup", "monkey_VDss_L_kg", "monkey_CL_mL_min_kg",
               "monkey_fup", "rat_VDss_L_kg", "rat_CL_mL_min_kg", "rat_fup"]


def descriptors(smiles):
    """Mordred (ignore_3D) and 2048-bit Morgan radius 2, as the released notebooks compute them."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
    from mordred import Calculator, descriptors as mdesc
    RDLogger.DisableLog("rdApp.*")
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    assert all(m is not None for m in mols)
    M = Calculator(mdesc, ignore_3D=True).pandas(mols, nproc=16, quiet=False).astype(float)
    fp = np.stack([np.array(GetMorganFingerprintAsBitVect(m, 2, 2048)) for m in mols])
    F = pd.DataFrame(fp, columns=[f"Mfp{i}" for i in range(2048)])
    M.index = F.index = pd.Index(smiles, name="smiles_r")
    return M, F


# ---------------------------------------------------------------- human dataset
human = pd.read_csv(SRC / "Human_PK_data.csv")
human = human[human.smiles_r != "Cannot_do"].reset_index(drop=True)
assert len(human) == 1283, len(human)
for e in LOGGED:
    human[e] = np.log10(human[e])
human[["smiles_r"] + ENDPOINTS].set_index("smiles_r").to_pickle(OUT / "human_y.pkl")

if not (OUT / "human_mordred.pkl").exists():
    M, F = descriptors(human.smiles_r.tolist())
    M.to_pickle(OUT / "human_mordred.pkl"); F.to_pickle(OUT / "human_morgan.pkl")
Mh = pd.read_pickle(OUT / "human_mordred.pkl"); Fh = pd.read_pickle(OUT / "human_morgan.pkl")

# notebook cell 11: Mordred_table.dropna(axis='columns') before any selection -- a column-wise filter that uses
# every compound, but one that only removes descriptors rdkit/mordred could not compute at all.
Mh_ok = Mh.dropna(axis="columns")
raw = pd.concat([Mh_ok, Fh], axis=1)
raw.to_pickle(OUT / "human_raw_features.pkl")

# ---------------------------------------------------------------- animal dataset (for the 9 predicted columns)
animal = pd.read_csv(SRC / "Animal_PK_data.csv")
animal = animal[animal.smiles_r != "Cannot_do"].reset_index(drop=True)
assert len(animal) == 371, len(animal)
if not (OUT / "animal_mordred.pkl").exists():
    Ma, Fa = descriptors(animal.smiles_r.tolist())
    Ma.to_pickle(OUT / "animal_mordred.pkl"); Fa.to_pickle(OUT / "animal_morgan.pkl")

# ---------------------------------------------------------------- the authors' own animal PK predictions
# released sklearn pickles predate the 'missing_go_to_left' tree field; load them through a shim
def load_old(path):
    import io
    import sklearn.tree._tree as _t
    NEW = np.dtype([("left_child", "<i8"), ("right_child", "<i8"), ("feature", "<i8"), ("threshold", "<f8"),
                    ("impurity", "<f8"), ("n_node_samples", "<i8"), ("weighted_n_node_samples", "<f8"),
                    ("missing_go_to_left", "u1")])

    class Tree(_t.Tree):
        def __setstate__(self, state):
            n = state["nodes"]
            if "missing_go_to_left" not in (n.dtype.names or ()):
                m = np.zeros(n.shape, dtype=NEW)
                for f in n.dtype.names: m[f] = n[f]
                state["nodes"] = m
            _t.Tree.__setstate__(self, state)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("sklearn.tree._tree", "Tree"): return Tree
            return super().find_class(mod, name)
    obj = U(io.BytesIO(Path(path).read_bytes())).load()
    if hasattr(obj, "estimators_"):          # pre-1.2 forests carry base_estimator, not estimator
        from sklearn.tree import DecisionTreeRegressor
        if not hasattr(obj, "estimator"): obj.estimator = DecisionTreeRegressor()
        for t in obj.estimators_:
            if not hasattr(t, "monotonic_cst"): t.monotonic_cst = None
            if not hasattr(t, "estimator"): t.estimator = None
    return obj


pred_file = OUT / "human_animal_pred.pkl"
if not pred_file.exists():
    from sklearn.impute import SimpleImputer
    Ma = pd.read_pickle(OUT / "animal_mordred.pkl"); Fa = pd.read_pickle(OUT / "animal_morgan.pkl")
    pool = pd.concat([Mh, Fh], axis=1)                       # notebook merges the *undropped* Mordred table
    preds = {}
    for animal_name, cols in [("dog", ANIMAL_COLS[:3]), ("monkey", ANIMAL_COLS[3:6]), ("rat", ANIMAL_COLS[6:])]:
        feats = (ZEN / f"features_mfp_mordred_columns_{animal_name}_model.txt").read_text().split("\n")[:-1]
        X = pool[feats]
        imp = SimpleImputer(missing_values=np.nan, strategy="median")   # cell 12: fitted on all 1283 rows
        Xn = pd.DataFrame(imp.fit_transform(X), columns=feats, index=X.index)
        scaler = load_old(ZEN / f"scaler_{animal_name}.pkl")
        Xs = scaler.transform(Xn)
        for c in cols:
            preds[c] = load_old(ZEN / f"log_{c}_model_FINAL.sav").predict(Xs)
    P = pd.DataFrame(preds, index=pool.index)[ANIMAL_COLS]
    P.to_pickle(pred_file)
P = pd.read_pickle(pred_file)

# ---------------------------------------------------------------- reproduce the authors' feature selection
sys.path[:0] = [str(Path(__file__).parent)]
from pipeline import select_features

released = (ZEN / "features_mfp_mordred_columns_human.txt").read_text().split("\n")[:-1]
mine = select_features(Mh_ok.values, Fh.values, Mh_ok.columns.to_numpy(), Fh.columns.to_numpy())
rep = dict(n_compounds=len(human), n_mordred_computed=Mh.shape[1], n_mordred_after_dropna=Mh_ok.shape[1],
           n_morgan=Fh.shape[1],
           released_n_features=len(released),
           released_n_mordred=sum(not c.startswith("Mfp") for c in released),
           released_n_morgan=sum(c.startswith("Mfp") for c in released),
           mine_n_features=len(mine), mine_n_mordred=sum(not c.startswith("Mfp") for c in mine),
           mine_n_morgan=sum(c.startswith("Mfp") for c in mine),
           jaccard=len(set(mine) & set(released)) / len(set(mine) | set(released)),
           identical=sorted(mine) == sorted(released),
           in_released_not_mine=sorted(set(released) - set(mine))[:40],
           in_mine_not_released=sorted(set(mine) - set(released))[:40],
           animal_pred_describe=json.loads(P.describe().to_json()),
           endpoint_counts={e: int(human[e].notna().sum()) for e in ENDPOINTS})
(Path(__file__).parent / "prepare_check.json").write_text(json.dumps(rep, indent=1))
print(json.dumps({k: v for k, v in rep.items() if k != "animal_pred_describe"}, indent=1))
