"""N0453 (doi:10.1155/2019/7294582): the K-means border undersampling and the boosted C5.0 classifier.

What the paper does, in its own words (Materials and Methods 2.1):

    "This proposed clustering-based undersampling method has three stages: firstly, clustering the overall
     samples via K-means algorithm. Secondly, compute the distance from each point to the cluster centroid.
     Finally, the sample whose distance to the central point is greater than the cluster average distance is
     merged, resulting in a modified balanced data set. The remaining samples are used as the testing subset."

So the clustering does not merely precede the evaluation split: it **is** the split. Every sample's own
feature vector enters the K-means centroids, and the centroids then decide which samples are far enough from
them to be training data and which are left over to be tested on. A step fitted on all the samples is the
ordinary leak of this audit; a *split* built out of all the samples is not correctable by moving the step
inside the fold, because there is no fold until the step has run. `KMeansBorder` therefore exposes the fit and
the selection separately, so that the one path which can be varied on fixed samples - whether the centroids and
the average distance were estimated with the held-out rows included - can be measured, and so that the same
selection can also be used honestly inside the folds of an ordinary cross-validation.

Two things in the paper's description of the rule contradict each other and neither is settled by released
code, of which there is none:

* the prose ("greater than the cluster average distance", and in the imbalance fallback "greater than half of
  the average distance of the clusters") keeps the samples FAR from the centroid, which is also what the
  method is for - "select the samples near the boundary", "eliminate the examples from both classes that are
  distant from the cluster border"; but Step 6 of the same section writes "appending the point x_i to X' if
  J(c_k) < eta d_avg", which keeps the samples NEAR the centroid. The prose and the stated purpose agree with
  each other against the one inequality, so `KMeansBorder` keeps the far samples and the disagreement is
  recorded in meta.yaml.
* the prose says "the cluster average distance" (one average per cluster) while Equation (2) divides the sum
  over every cluster by N (one average over all samples). Both are implemented; `scope="cluster"` is the
  primary reading, because it is what the prose says twice, and `scope="global"` is reported beside it.

`BoostedC50` is the paper's classifier, R's C50 with trials = 10, wrapped as a scikit-learn estimator.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import KMeans

__all__ = ["KMeansBorder", "BoostedC50"]

RSCRIPT = "/data/conda/envs/rba4-r/bin/Rscript"
C50_R = str(Path(__file__).resolve().parent / "c50_fit.R")
TMP = Path("/data/rba4/tmp/N0453")


class KMeansBorder(BaseEstimator, TransformerMixin):
    """K-means with k clusters, then the samples whose distance to their centroid exceeds eta * d_avg.

    fit stores the centroids and the average distance(s); `border(X)` answers the question for any rows, so
    the selection can be fitted on one set of samples and applied to another.

    eta:   the paper's selection factor; 0.25 for Wbcd and 1 for Bcwo (Section 3.3).
    scope: "cluster" -> eta times the mean distance inside each cluster (the prose of Section 2.1);
           "global"  -> eta times the mean distance over all fitting samples (Equation (2)).
    init:  Step 1 of Section 2.1 is "randomly select k sample instance from X as the centroids point in the
           cluster", which is one random start and not k-means++ with restarts, so that is the default here.
           The seed-to-seed spread of the partition that it produces is part of the paper's own procedure and
           is reported rather than smoothed away.
    """

    def __init__(self, eta=0.25, n_clusters=2, scope="cluster", random_state=0, init="random", n_init=1):
        self.eta, self.n_clusters, self.scope = eta, n_clusters, scope
        self.random_state, self.init, self.n_init = random_state, init, n_init

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        km = KMeans(self.n_clusters, init=self.init, n_init=self.n_init,
                    random_state=self.random_state).fit(X)
        self.km_ = km
        d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
        if self.scope == "cluster":
            self.d_avg_ = np.array([d[km.labels_ == c].mean() if (km.labels_ == c).any() else d.mean()
                                    for c in range(self.n_clusters)])
        elif self.scope == "global":
            self.d_avg_ = np.full(self.n_clusters, d.mean())
        else:
            raise ValueError(self.scope)
        return self

    def distance(self, X):
        X = np.asarray(X, float)
        lab = self.km_.predict(X)
        return np.linalg.norm(X - self.km_.cluster_centers_[lab], axis=1), lab

    def border(self, X):
        """True for the samples the paper keeps as training data: far from their cluster centroid."""
        d, lab = self.distance(X)
        return d > self.eta * self.d_avg_[lab]

    def transform(self, X):
        return np.asarray(X, float)


class BoostedC50(BaseEstimator, ClassifierMixin):
    """R C50::C5.0 with `trials` boosting iterations, for a binary 0/1 target."""

    def __init__(self, trials=10):
        self.trials = trials

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y, int)
        self.classes_ = np.array([0, 1])
        return self

    def _run(self, Xte):
        Xte = np.asarray(Xte, float)
        # rba4.core.score_of asks for predict() and then predict_proba(); C5.0 is deterministic given the
        # training data, so the second question is answered from the first answer rather than by a second
        # R process.
        key = (Xte.shape, Xte.tobytes())
        if getattr(self, "_cache", (None,))[0] == key:
            return self._cache[1]
        TMP.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=TMP))
        try:
            for n, M in (("xtr", self.X_), ("xte", Xte)):
                M.flatten(order="F").tofile(d / f"{n}.bin")
                (d / f"{n}.dim").write_text(f"{M.shape[0]}\n{M.shape[1]}\n")
            (d / "ytr").write_text("\n".join(map(str, self.y_)) + "\n")
            r = subprocess.run([RSCRIPT, C50_R, str(d), str(int(self.trials))],
                               capture_output=True, text=True)
            assert (d / "pred").exists(), r.stderr[-3000:]
            pred = np.array([int(v) for v in (d / "pred").read_text().split()])
            prob = np.array([float(v) for v in (d / "prob").read_text().split()])
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self._cache = (key, (pred, prob))
        return pred, prob

    def predict(self, X):
        return self._run(X)[0]

    def predict_proba(self, X):
        p = self._run(X)[1]
        return np.column_stack([1 - p, p])
