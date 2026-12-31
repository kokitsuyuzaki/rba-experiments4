"""N0362 (doi:10.1038/s41467-022-33291-z): the Precily feature pipeline and its deep network.

The fitted step under test is GSVA. Its *only* cross-sample component is the per-gene kernel estimate of that
gene's expression CDF across the samples it is handed; the gene ranking inside a sample and the random walk
over each gene set are computed one sample at a time and cannot carry information between samples. The fit
scope of GSVA is therefore exactly the set of cell lines entering that density estimate, and `gsva.R` is where
it is varied: condition A hands it all 550 cell lines (which is what `gsva()` does and what the paper did),
condition B hands it the 495 training cell lines of the split and evaluates the fixed CDF on all 550.

`gsva.R check` verifies the extension the way section 9 asks: scoring the training cell lines through the
training-fitted CDF reproduces `gsva()` run on the training submatrix alone to 0, and perturbing the other
held-out cell lines leaves a held-out cell line's own scores unchanged under B while moving them under A.

Everything downstream is identical in both arms:

  features   1,329 GSVA pathway scores of the cell line, then the 100 SMILESVec descriptor dimensions of the
             drug. "Our final CCLE cell line training dataset constituted 80056 cell line-drug combinations in
             rows and 1429 features entailing 1329 pathways and drug features of vector size 100 for each
             molecular compound as the explanatory variable and LN IC50 as the response variable in columns."
             The descriptors are a fixed external representation (SMILESVec embeddings of PubChem SMILES,
             trained on PubChem by a third party) and are read from the released training file unchanged.
  model      the Precily network: Dense(1429, relu) -> Dense(512, relu) -> Dropout -> 2..6 Dense(relu) each
             followed by Dropout -> Dense(1), Adam on mean squared error, 50 epochs, batch 128. The five
             architectures and their dropout rates and learning rates are read out of the five released
             Model*.hdf5 files rather than re-searched (see ARCHS); "Finally, five models were trained on the
             entire dataset with fold-specific tuned hyper-parameters for 50 epochs with a batch size of 128.
             These models were used for reporting performance on independent test data." The five
             predictions are averaged, as Fig1d.R does.
  split      90/10 on cell lines: "we split the dataset based on the cell lines so that no cell line is
             common among the training, validation, and test sets."

ARCHS is read off the released weights, so the hyperparameter search is not repeated. It is the same in both
arms and therefore cannot favour either; what it does mean is recorded in meta.yaml - the architectures were
selected by the authors on features that came from the all-sample GSVA, a dependency this audit inherits
rather than removes.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

PROC = Path("/data/rba4/processed/N0362")
GSVA_R = Path(__file__).parent / "gsva.R"
RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"

#: the five released Precily models, as (hidden layer sizes after the fixed 1429 and 512, dropout, lr).
#: Read from Fig1/Fig1c/Fig1c_Precily_pathways/Model{1..5}.hdf5 (model_config and training_config).
ARCHS = [
    dict(units=[140, 200], dropout=0.1, lr=1e-4),
    dict(units=[196, 196, 200, 148, 144], dropout=0.1, lr=1e-4),
    dict(units=[204, 204], dropout=0.2, lr=1e-4),
    dict(units=[156, 156, 168], dropout=0.1, lr=1e-4),
    dict(units=[160, 152, 212, 200], dropout=0.1, lr=1e-3),
]
EPOCHS = 50
BATCH = 128


def cell_line_split(cells, seed, test_frac=0.1):
    """A 90/10 split of the cell lines. No cell line is in both parts, which is the paper's own rule."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.asarray(cells))
    n_test = int(round(test_frac * len(order)))
    return np.sort(order[n_test:]), np.sort(order[:n_test])


def gsva_for(train_cells, tag):
    """Run gsva.R with the per-gene CDF fitted on `train_cells`; return the path of the score matrix."""
    out = PROC / f"gsva_{tag}.tsv.gz"
    if out.exists():
        return out
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(map(str, train_cells)) + "\n")
        path = f.name
    r = subprocess.run([RSCRIPT, str(GSVA_R), "train", path, tag], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gsva.R failed for {tag}:\n{r.stdout}\n{r.stderr}")
    print(r.stdout.strip(), flush=True)
    return out


def read_scores(path):
    """Read a GSVA score matrix written by gsva.R: returns (pathways, cell_lines, pathways x cell lines)."""
    import pandas as pd
    df = pd.read_csv(path, sep="\t", index_col=0)
    return np.array(df.index, str), np.array(df.columns, str), df.to_numpy(np.float32)


def features(scores, path_cells, pairs, desc):
    """Assemble the 1429-column design matrix: the cell line's pathway scores then the drug's descriptors."""
    ix = {c: i for i, c in enumerate(path_cells)}
    rows = np.array([ix[c] for c in pairs.cell_line.to_numpy()], dtype=np.int64)
    return np.hstack([scores.T[rows], desc]).astype(np.float32)


def build(arch, p_in=1429, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    layers = [nn.Linear(p_in, 1429), nn.ReLU(), nn.Linear(1429, 512), nn.ReLU(), nn.Dropout(arch["dropout"])]
    prev = 512
    for u in arch["units"]:
        layers += [nn.Linear(prev, u), nn.ReLU(), nn.Dropout(arch["dropout"])]
        prev = u
    layers += [nn.Linear(prev, 1)]
    return nn.Sequential(*layers)


def fit_predict(Xtr, ytr, Xte, arch, seed=0, epochs=EPOCHS, batch=BATCH, threads=2):
    """Train one Precily network and return its predictions on Xte."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(threads)
    m = build(arch, Xtr.shape[1], seed)
    opt = torch.optim.Adam(m.parameters(), lr=arch["lr"], betas=(0.9, 0.999), eps=1e-7)
    lossf = nn.MSELoss()
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr))
    yt = torch.from_numpy(np.ascontiguousarray(ytr.reshape(-1, 1).astype(np.float32)))
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            lossf(m(Xt[j]), yt[j]).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        p = m(torch.from_numpy(np.ascontiguousarray(Xte))).numpy().reshape(-1)
    return p


def drug_mean_baseline(pairs, train_mask):
    """Condition D: each pair predicted by its drug's mean LN IC50 over the training cell lines."""
    y = pairs.ln_ic50.to_numpy(float)
    drug = pairs.drug.to_numpy()
    overall = y[train_mask].mean()
    mu = {}
    for d in np.unique(drug):
        m = train_mask & (drug == d)
        mu[d] = y[m].mean() if m.sum() else overall
    return np.array([mu[d] for d in drug])
