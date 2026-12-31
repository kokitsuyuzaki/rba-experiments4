"""N0119: how much of condition A depends on the exact reading of team 1's per-batch standardisation.

Condition A standardises each gene within each microarray batch over all 735 arrays at once. The eleven
batches are split very unevenly between the challenge's two halves (batch 10 is 38 training / 6 test,
batch 5 is 7 / 67, batch 32 is 32 / 0), so that reading puts a batch-specific offset into the training
rows and the opposite, differently scaled offset into the test rows. Two milder readings of the same
sentence do not:

  split  each gene standardised within each (batch, challenge half) cell. Still a leak - the test arrays'
         own location and scale are used - but the training and test rows of a batch are each centred on
         themselves, so no offset is carried across the split.
  train  the corrected version, the location and scale of the training rows of each batch (condition B's
         zbatch), for reference.

  PYTHONPATH=scripts python studies/N0119/sensitivity.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
from scipy import stats                                                  # noqa: E402
from sklearn.linear_model import Ridge                                   # noqa: E402
from rba4 import evaluate                                                # noqa: E402
from pipeline import RemoveBatch, SvdRank, N_GENES_TEAM1                 # noqa: E402

D = Path("/data/rba4/processed/N0119")
S = pd.read_csv(D / "samples.csv")
y = S.gestational_age.values.astype(float)
batch = S.batch.values.astype(float)
tr = np.flatnonzero(S.train.values == 1)
te = np.flatnonzero(S.train.values == 0)


def zscore(E, groups, fit_rows):
    """Standardise each gene within each group, from the rows of `fit_rows` that fall in that group."""
    Z = E.copy()
    for k in np.unique(groups):
        m = groups == k
        f = m & fit_rows
        assert f.sum() > 1, f"group {k} has {f.sum()} fitting rows"
        mu, sd = Z[f].mean(0), Z[f].std(0)
        Z[m] = (Z[m] - mu) / np.where(sd < 1e-9, 1.0, sd)
    return Z


def fit_predict(Z):
    r = SvdRank(k=N_GENES_TEAM1).fit(np.column_stack([batch, Z])[tr])
    g = r.get_support()
    m = Ridge().fit(Z[tr][:, g], y[tr])
    return m.predict(Z[te][:, g]), m.predict(Z[tr][:, g])


if __name__ == "__main__":
    E = np.load(D / "expr_all.npy").T.astype(float)                       # arrays x genes, leaky RMA
    E = RemoveBatch().fit(np.column_stack([batch, E])).transform(np.column_stack([batch, E]))[:, 1:]
    allrows = np.ones(len(y), bool)
    trainrows = S.train.values == 1
    split_key = batch * 2 + (S.train.values == 0)
    out = {}
    for tag, groups, fit_rows in (("all", batch, allrows),             # condition A's reading
                                  ("split", split_key, allrows),       # standardised within each half
                                  ("train", batch, trainrows)):        # condition B's reading
        p, ptr = fit_predict(zscore(E, groups, fit_rows))
        e = evaluate(y[te], p, p, "regression")
        bias = {int(k): round(float((p[batch[te] == k] - y[te][batch[te] == k]).mean()), 2)
                for k in np.unique(batch[te])}
        out[tag] = dict({k: float(v) for k, v in e.items()},
                        train_rmse=float(np.sqrt(((ptr - y[tr]) ** 2).mean())),
                        test_prediction_range=[float(p.min()), float(p.max())],
                        per_batch_mean_error=bias)
        print(f"{tag:6s} r={e['pearson']:.4f} RMSE={e['rmse']:.3f} train RMSE={out[tag]['train_rmse']:.3f}",
              flush=True)
    out["batch_composition"] = {int(k): dict(train=int(((batch == k) & trainrows).sum()),
                                             test=int(((batch == k) & ~trainrows).sum()))
                                for k in np.unique(batch)}
    out["note"] = ("'all' is condition A's reading of the per-batch standardisation, 'train' is condition "
                   "B's, and 'split' is a leaky but non-pathological middle reading in which each half of "
                   "a batch is standardised on itself. The published value is r = 0.83, RMSE 4.5 weeks.")
    (Path(__file__).parent / "sensitivity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
