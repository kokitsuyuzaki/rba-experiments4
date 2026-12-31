"""N0084 (doi:10.1016/j.isci.2023.108558): enONE normalisation and the age-correlation pre-selection.

A row of X is one subject and carries that subject's two libraries end to end:
    X[i] = [row number, Enrich counts (G genes), Input counts (G genes)]
so a step fitted on a set of subjects sees exactly those subjects' libraries.

`EnONENorm` reproduces the procedure the paper reports as top-ranked, "DESeq scaling followed by RUVg
adjustment for the first 4 factors of unwanted variation" (Results / The feasibility of enONE), which the
released code confirms (`top.norm # [1] "DESeq_RUVg_k4"`, Analysis/03_enONE.R):

  * the gene filter, the 1000-gene Drosophila anchor set and the NAD-RNA list come from `genesets.R`,
    which runs edgeR on the fitting libraries only;
  * DESeq (RLE) size factors are `edgeR::calcNormFactors(method="RLE")` applied separately to the non-spike-in
    and the spike-in matrices (enONE `normDESeq` / `ApplyNormalization`). The pseudo-reference is the geometric
    mean over the fitting libraries, so a library outside the fit gets its own median ratio to that same
    reference: an exact out-of-sample extension;
  * RUVg with k = 4 (enONE `enRUVg`, drop = 0): Y = log2(x+1) transposed, every gene centred over the fitting
    libraries, W the first 4 left singular vectors of the centred anchor-gene block, alpha = (W'W)^-1 W' Y,
    corrected Y = Y - W alpha, back to 2^. A library outside the fit gets W by projecting its centred anchor
    vector on the stored right singular vectors divided by the singular values, which is the same map the
    singular value decomposition defines for the fitting libraries themselves.

Features follow Analysis/05_NAD-RNA_dynamics.r: the NAD modification level of a subject is
log2(norm+1)[Enrich] - log2(norm+1)[Input] restricted to the NAD-RNA list, and the transcript level is
log2(norm+1)[Input].

`AgeCorrelation` is the pre-selection: "we pre-selected features using the age-correlated NAD-RNAs
(p < 0.05 and |Rs| >= 0.3) and transcripts (p < 0.05 and |Rs| >= 0.5)" (STAR Methods / Age prediction model).
The released code computes those Spearman tests over every subject of the aging cohort.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin

RS = str(Path(__file__).parent / "genesets.R")
TMP = Path("/data/rba4/tmp/N0084")


def gene_sets(counts, genes, assay, agegroup, exclude, cache=None):
    """Run genesets.R on the given libraries; `cache` is a directory keyed by the caller."""
    if cache is not None and (Path(cache) / "nad").exists():
        d = Path(cache)
        return ([x for x in (d / "keep").read_text().split()],
                [x for x in (d / "anchor").read_text().split()],
                [x for x in (d / "nad").read_text().split()])
    TMP.mkdir(parents=True, exist_ok=True)
    d = Path(cache) if cache is not None else Path(tempfile.mkdtemp(dir=TMP))
    d.mkdir(parents=True, exist_ok=True)
    try:
        np.asarray(counts, float).flatten(order="F").tofile(d / "counts.bin")
        (d / "counts.dim").write_text(f"{counts.shape[0]}\n{counts.shape[1]}\n")
        (d / "counts.genes").write_text("\n".join(genes) + "\n")
        (d / "assay").write_text("\n".join(assay) + "\n")
        (d / "agegroup").write_text("\n".join(agegroup) + "\n")
        (d / "exclude").write_text("\n".join(exclude) + "\n")
        p = subprocess.run(["/data/conda/envs/rba4-r/bin/Rscript", RS, str(d)], capture_output=True, text=True)
        assert (d / "nad").exists(), p.stderr[-3000:]
        r = ([x for x in (d / "keep").read_text().split()],
             [x for x in (d / "anchor").read_text().split()],
             [x for x in (d / "nad").read_text().split()])
        for n in ("counts.bin",):
            (d / n).unlink(missing_ok=True)
        return r
    finally:
        if cache is None:
            shutil.rmtree(d, ignore_errors=True)


def rle_factors(M, ref_log=None):
    """edgeR calcNormFactors(method='RLE') combined with enONE's sizeFactor = f * colSums / 1e6.

    M is genes x libraries. Returns the size factors and, when ref_log is None, the reference it built."""
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(M)
    if ref_log is None:
        ok = np.isfinite(L).all(1)
        ref_log = np.where(ok, L.mean(1, where=np.isfinite(L)), np.nan)
        ref_log[~ok] = np.nan
    use = np.isfinite(ref_log)
    f = np.empty(M.shape[1])
    for j in range(M.shape[1]):
        r = L[use, j] - ref_log[use]
        r = r[np.isfinite(r)]
        f[j] = np.exp(np.median(r)) if len(r) else 1.0
    return f, ref_log


class EnONENorm(BaseEstimator, TransformerMixin):
    """DESeq (RLE) scaling then RUVg with k factors, on the libraries of the fitted subjects."""

    def __init__(self, genes=None, assay=None, agegroup=None, exclude=(), k=4, cache=None, n_genes=None):
        self.genes, self.assay, self.agegroup, self.exclude = genes, assay, agegroup, exclude
        self.k, self.cache, self.n_genes = k, cache, n_genes

    def _libs(self, X):
        """(index, genes x libraries) with the Enrich libraries first, then the Input libraries."""
        X = np.asarray(X, float)
        idx = X[:, 0].astype(int)
        g = self.n_genes
        E, I = X[:, 1:1 + g], X[:, 1 + g:1 + 2 * g]
        return idx, np.vstack([E, I]).T

    def fit(self, X, y=None):
        idx, M = self._libs(X)
        n = len(idx)
        assay = np.array(["Enrich"] * n + ["Input"] * n)
        age = np.concatenate([np.asarray(self.agegroup)[idx]] * 2)
        keep, anchor, nad = gene_sets(M, list(self.genes), list(assay), list(age), list(self.exclude),
                                      cache=self.cache)
        self.keep_, self.anchor_, self.nad_ = keep, anchor, nad
        pos = {g: i for i, g in enumerate(self.genes)}
        self.keep_idx_ = np.array([pos[g] for g in keep])
        kg = np.array(keep)
        self.sp_ = np.char.startswith(kg, "FB")
        self.syn_ = np.char.startswith(kg, "Syn")
        self.ctl_ = np.isin(kg, anchor)
        self.hum_ = ~self.sp_ & ~self.syn_
        self.nad_mask_ = np.isin(kg[self.hum_], nad)
        K = M[self.keep_idx_]
        self.f_ns_, self.ref_ns_ = rle_factors(K[~self.sp_])
        self.f_sp_, self.ref_sp_ = rle_factors(K[self.sp_])
        self.gm_ns_ = float(np.exp(np.mean(np.log(self.f_ns_))))
        self.gm_sp_ = float(np.exp(np.mean(np.log(self.f_sp_))))
        self.sum_ns_fit_, self.sum_sp_fit_ = K[~self.sp_].sum(0), K[self.sp_].sum(0)
        self._f_ns, self._f_sp = self.f_ns_ / self.gm_ns_, self.f_sp_ / self.gm_sp_
        Z = self._normalise(K, self.sp_, self.hum_)
        Y = np.log2(Z + 1).T                                   # libraries x genes
        self.mu_ = Y.mean(0)
        Yc = Y - self.mu_
        u, d, vt = np.linalg.svd(Yc[:, self.ctl_], full_matrices=False)
        kk = min(self.k, int((d > 1e-8).sum()))
        self.V_, self.d_ = vt[:kk].T, d[:kk]
        W = u[:, :kk]
        self.alpha_ = np.linalg.solve(W.T @ W, W.T @ Y)
        return self

    def _normalise(self, K, sp, hum):
        out = np.empty_like(K)
        for m, f in ((~sp, self._f_ns), (sp, self._f_sp)):
            s = f * K[m].sum(0) / 1e6
            out[m] = K[m] / np.where(s > 0, s, 1)
        return out

    def transform(self, X):
        idx, M = self._libs(X)
        K = M[self.keep_idx_]
        f_ns, _ = rle_factors(K[~self.sp_], self.ref_ns_)
        f_sp, _ = rle_factors(K[self.sp_], self.ref_sp_)
        self._f_ns, self._f_sp = f_ns / self.gm_ns_, f_sp / self.gm_sp_
        Z = self._normalise(K, self.sp_, self.hum_)
        zero = Z == 0
        Y = np.log2(Z + 1).T
        Yc = Y - self.mu_
        W = (Yc[:, self.ctl_] @ self.V_) / np.where(self.d_ > 0, self.d_, 1)
        Yn = Y - W @ self.alpha_
        Zn = np.power(2.0, Yn).T
        Zn[zero] = 0.0
        H = Zn[self.hum_]                                       # human genes x libraries
        n = len(idx)
        logc = np.log2(H + 1)
        enrich, inp = logc[:, :n], logc[:, n:]
        nad = (enrich - inp)[self.nad_mask_]                    # NAD modification level
        return np.hstack([np.asarray(X, float)[:, :1], nad.T, inp.T])

    def feature_names(self):
        kg = np.array(self.keep_)[self.hum_]
        return ([g + ".nad" for g in kg[self.nad_mask_]] + [g + ".expr" for g in kg])


class AgeCorrelation(BaseEstimator, TransformerMixin):
    """Spearman with age: |Rs| >= nad_rho (NAD features) or expr_rho (transcripts), p < 0.05."""

    def __init__(self, n_nad=None, nad_rho=0.3, expr_rho=0.5, alpha=0.05, min_k=2):
        self.n_nad, self.nad_rho, self.expr_rho, self.alpha, self.min_k = n_nad, nad_rho, expr_rho, alpha, min_k

    def fit(self, X, y=None):
        F = np.asarray(X, float)[:, 1:]
        y = np.asarray(y, float)
        n = len(y)
        # Spearman = Pearson of the ranks; computed column by column to avoid a p x p matrix
        R = np.apply_along_axis(stats.rankdata, 0, F)
        ry = stats.rankdata(y)
        Rc = R - R.mean(0); yc = ry - ry.mean()
        den = np.sqrt((Rc ** 2).sum(0) * (yc ** 2).sum())
        rho = np.divide(Rc.T @ yc, den, out=np.zeros(F.shape[1]), where=den > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = rho * np.sqrt((n - 2) / np.maximum(1 - rho ** 2, 1e-12))
        p = 2 * stats.t.sf(np.abs(t), n - 2)
        cut = np.where(np.arange(F.shape[1]) < self.n_nad, self.nad_rho, self.expr_rho)
        m = (np.abs(rho) >= cut) & (p < self.alpha)
        self.fallback_ = m.sum() < self.min_k
        if self.fallback_:
            m = np.zeros(F.shape[1], bool)
            m[np.argsort(p)[: self.min_k]] = True
        self.rho_, self.p_, self.mask_ = rho, p, m
        return self

    def get_support(self):
        return self.mask_

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([X[:, :1], X[:, 1:][:, self.mask_]])


def enet_grid(Xtr, ytr, Xte, alphas, lambdas):
    """Predictions for every (alpha, lambda) of the authors' grid, by the glmnet-style coordinate-descent path.

    glmnet standardises the columns internally, so the columns are standardised on the training rows and the
    response centred; scikit-learn's `enet_path` then minimises the same objective with `alphas` = lambda and
    `l1_ratio` = glmnet's alpha. Descending lambda with warm starts is what glmnet itself does."""
    from sklearn.linear_model import enet_path
    F = np.asarray(Xtr, float)[:, 1:]
    T = np.asarray(Xte, float)[:, 1:]
    mu, s = F.mean(0), F.std(0)
    sd = np.where(s > 0, s, 1.0)
    Fs, Ts = (F - mu) / sd, (T - mu) / sd
    y = np.asarray(ytr, float)
    y0 = y.mean()
    order = np.argsort(lambdas)[::-1]
    lam = np.asarray(lambdas, float)[order]
    out, nsel = {}, {}
    for a in alphas:
        _, coefs, _ = enet_path(Fs, y - y0, l1_ratio=a, alphas=lam, max_iter=20000, tol=1e-5)
        for j, l in enumerate(lam):
            out[(a, float(lambdas[order[j]]))] = Ts @ coefs[:, j] + y0
            nsel[(a, float(lambdas[order[j]]))] = int((coefs[:, j] != 0).sum())
    return out, nsel


class GlmnetGaussian(BaseEstimator, RegressorMixin):
    """glmnet(family='gaussian', standardize=TRUE) at a fixed (alpha, lambda), as caret/glmnet parameterise it.

    scikit-learn's ElasticNet(alpha=lambda, l1_ratio=alpha) minimises the same objective once the columns are
    standardised, which glmnet does internally."""

    def __init__(self, alpha=0.5, lam=1.0):
        self.alpha, self.lam = alpha, lam

    def fit(self, X, y):
        from sklearn.linear_model import ElasticNet
        F = np.asarray(X, float)[:, 1:]
        self.mu_, s = F.mean(0), F.std(0)
        self.sd_ = np.where(s > 0, s, 1.0)
        self.m_ = ElasticNet(alpha=self.lam, l1_ratio=self.alpha, fit_intercept=True, max_iter=100000)
        self.m_.fit((F - self.mu_) / self.sd_, np.asarray(y, float))
        return self

    def predict(self, X):
        F = np.asarray(X, float)[:, 1:]
        return self.m_.predict((F - self.mu_) / self.sd_)

    def n_selected(self):
        return int((self.m_.coef_ != 0).sum())
