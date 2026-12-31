"""N0203: the two fitted pieces of the authors' kNN pipeline, as functions that take the rows they
may be fitted on.

minmax is KnowSeq's knn_test rescaling.  The released code does it on rbind(train, test), which the
paper states in as many words; passing the training rows instead is the corrected form.
best_k is knn_trn: caret::train(method = "knn", trControl = repeatedcv 10 x 3, preProcess =
c("center", "scale"), tuneLength = 10), which searches k = 5, 7, ..., 23 and keeps the first k with
the highest mean accuracy.  It is fitted on the training rows in every condition.

The third step, the SVA correction, cannot live here: it is refitted in R per fold by folds.R,
because sva has no out-of-sample extension other than fsva.
"""
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

KGRID = list(range(5, 25, 2))


def minmax(V, rows):
    """KnowSeq's rescaling to [-1, 1], with the minimum and maximum taken over `rows`."""
    lo, hi = V[rows].min(0), V[rows].max(0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    return np.where(hi > lo, (V - lo) / rng * 2 - 1, V)


def best_k(V, y, tr, seed):
    """knn_trn: min-max on the training rows, centre and scale, repeated 10-fold CV, 3 repeats."""
    Z = minmax(V, tr)[tr]
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    yt = y[tr]
    cv = list(RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=seed).split(Z, yt))
    best = (-1.0, KGRID[0])
    for k in KGRID:
        acc = []
        for a, b in cv:
            m = KNeighborsClassifier(n_neighbors=min(k, len(a))).fit(Z[a], yt[a])
            acc.append((m.predict(Z[b]) == yt[b]).mean())
        v = float(np.mean(acc))
        if v > best[0] + 1e-12:
            best = (v, k)
    return best[1]
