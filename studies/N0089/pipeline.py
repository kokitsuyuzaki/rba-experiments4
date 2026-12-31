"""N0089 (doi:10.1371/journal.pone.0359656): the cohort-wide low-expression filter and the graph attention network.

Two steps of the paper are fitted outside the evaluation split.

* The low-expression filter. "low-expression genes were removed (expression > 1.0 in at least 20% of samples)"
  and, in the same section, "Preprocessing ... is therefore computed exactly once on the full 76-participant
  cohort before any cross-validation split exists" (Methods - Analysis pipeline overview). `LowExpression`
  evaluates that criterion on whichever rows it is fitted on.

* The training epoch. "retaining the best-performing epoch by validation AUC on that fold's own held-out
  validation partition; this same partition was used both for epoch selection and for the fold's reported
  performance" (Methods - Model architectures and training). That choice cannot be moved inside the fold by
  refitting anything: it is a choice read off the evaluation set. The corrected form keeps the same trained
  model and reads the epoch off an inner validation partition carved out of the fold's own training
  participants, so the two conditions differ only in which curve the epoch is taken from.

Everything the paper already does inside the fold - the variance ranking to 300 nodes, the z-scoring, the
co-expression edges - is implemented here as fold-wise steps and never leaks in any condition. The Y-linked
gene panel is a fixed list and the STRING edges are a fixed external reference.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# "a fixed panel of Y-chromosome-encoded genes (including UTY, KDM5D, EIF1AY, RPS4Y1, and related Y-linked
# genes) was excluded prior to variance ranking" - the five named plus the remaining protein-coding Y genes.
Y_GENES = ["UTY", "KDM5D", "EIF1AY", "RPS4Y1", "RPS4Y2", "DDX3Y", "USP9Y", "NLGN4Y", "TMSB4Y", "ZFY",
           "TXLNGY", "PRKY", "AMELY", "SRY", "TSPY1", "TSPY2", "TSPY3", "TSPY4", "TSPY8", "TBL1Y",
           "XIST", "KDM5D-AS1", "UTY-AS1"]


class LowExpression(BaseEstimator, TransformerMixin):
    """Keep a gene when its value exceeds `threshold` in at least `frac` of the fitted samples."""

    def __init__(self, threshold=1.0, frac=0.2):
        self.threshold, self.frac = threshold, frac

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mask_ = (X > self.threshold).mean(0) >= self.frac
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class Log2(BaseEstimator, TransformerMixin):
    """log2(x + 1); a per-value transform."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log2(np.asarray(X, float) + 1.0)


class DropGenes(BaseEstimator, TransformerMixin):
    """Remove a fixed, externally given set of columns. Learns nothing."""

    def __init__(self, drop=None):
        self.drop = drop

    def fit(self, X, y=None):
        self.mask_ = ~np.asarray(self.drop, bool)
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class TopVariance(BaseEstimator, TransformerMixin):
    """The k most variable genes of the fitted samples."""

    def __init__(self, k=300):
        self.k = k

    def fit(self, X, y=None):
        v = np.asarray(X, float).var(0, ddof=1)
        o = np.argsort(-v, kind="stable")[: self.k]
        self.mask_ = np.zeros(X.shape[1], bool)
        self.mask_[np.sort(o)] = True
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, float)[:, self.mask_]


class ZScore(BaseEstimator, TransformerMixin):
    """Per-gene standardisation with the mean and standard deviation of the fitted samples."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mu_, s = X.mean(0), X.std(0, ddof=1)
        self.sd_ = np.where(s > 0, s, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mu_) / self.sd_


def build_graph(Xtr, genes, string_pairs, coexpr_cut=0.6):
    """Fold-specific graph: |Pearson| >= cut from the training participants, plus STRING at confidence >= 0.4.

    Returns (edge_index, edge_weight) of an undirected graph with both directions listed. Where a pair has both
    kinds of edge the larger weight is kept (the paper does not say; recorded as an assumption)."""
    C = np.corrcoef(np.asarray(Xtr, float), rowvar=False)
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0.0)
    a, b = np.where(np.triu(np.abs(C) >= coexpr_cut, 1))
    w = {}
    for i, j in zip(a, b):
        w[(int(i), int(j))] = abs(float(C[i, j]))
    pos = {g: i for i, g in enumerate(genes)}
    for g1, g2, conf in string_pairs:
        i, j = pos.get(g1), pos.get(g2)
        if i is None or j is None or i == j:
            continue
        k = (min(i, j), max(i, j))
        w[k] = max(w.get(k, 0.0), float(conf))
    if not w:
        return np.zeros((2, 0), np.int64), np.zeros(0, np.float32)
    ij = np.array(list(w.keys()), np.int64).T
    val = np.array(list(w.values()), np.float32)
    ei = np.hstack([ij, ij[::-1]])
    ew = np.hstack([val, val])
    return ei, ew


def make_gat(in_dim=1, hidden=64, out=32, heads=2, dropout=0.4, kind="gat"):
    import torch
    from torch import nn
    from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "gat":
                self.c1 = GATConv(in_dim, hidden, heads=heads, concat=True, dropout=dropout, edge_dim=1)
                self.c2 = GATConv(hidden * heads, out, heads=1, concat=False, dropout=dropout, edge_dim=1)
            else:
                self.c1 = GCNConv(in_dim, hidden * heads)
                self.c2 = GCNConv(hidden * heads, out)
            self.head = nn.Sequential(nn.Linear(out, 16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 2))
            self.drop = nn.Dropout(dropout)

        def forward(self, x, edge_index, edge_weight, batch):
            if kind == "gat":
                h = torch.nn.functional.elu(self.c1(x, edge_index, edge_attr=edge_weight[:, None]))
                h = self.drop(h)
                h = torch.nn.functional.elu(self.c2(h, edge_index, edge_attr=edge_weight[:, None]))
            else:
                h = torch.nn.functional.elu(self.c1(x, edge_index, edge_weight))
                h = self.drop(h)
                h = torch.nn.functional.elu(self.c2(h, edge_index, edge_weight))
            h = self.drop(h)
            return self.head(global_mean_pool(h, batch))

    return Net()


def train_epochs(Xtr, ytr, evals, edge_index, edge_weight, epochs=150, lr=1e-3, wd=1e-4, seed=0, kind="gat"):
    """Train on (Xtr, ytr) for `epochs` epochs; after every epoch score each matrix in `evals`.

    Returns a list, one entry per epoch, of the positive-class probabilities for each evaluation matrix.
    All participants of a fold share the fold's graph, so a batch is one block-diagonal graph."""
    import os
    import torch
    dev = torch.device(os.environ.get("N0089_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    net = make_gat(kind=kind).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = torch.nn.CrossEntropyLoss()
    n_nodes = Xtr.shape[1]

    def pack(X):
        m = len(X)
        x = torch.tensor(np.asarray(X, np.float32).reshape(-1, 1), device=dev)
        ei = torch.tensor(np.hstack([edge_index + k * n_nodes for k in range(m)]), device=dev)
        ew = torch.tensor(np.tile(edge_weight, m), device=dev)
        b = torch.tensor(np.repeat(np.arange(m), n_nodes), device=dev)
        return x, ei, ew, b

    tr = pack(Xtr)
    ev = [pack(X) for X in evals]
    yt = torch.tensor(np.asarray(ytr, np.int64), device=dev)
    out = []
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = lossf(net(*tr), yt)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            out.append([torch.softmax(net(*e), 1)[:, 1].cpu().numpy() for e in ev])
    return out
