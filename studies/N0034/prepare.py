"""N0034: GSE13015 BeadStudio output -> the Illumina Hu6 V2 signal / detection matrices and the R5 subset.

The 106 per-sample BeadStudio files of GSE13015_RAW.tar carry, for each of the 48,687 Hu6 V2 probes, the
average-normalised signal ("the average normalization recommended by the BeadStudio 2.0 software was used to
rescale the difference in overall intensity to the median average intensity for all samples", Methods:
Normalization) and the detection P-value the variability filter needs. The series matrices carry the signal
but not the detection P-values, so the raw files are used for both and checked against the series matrix.

Region R5 - the 14 training-set septic patients the reported 100%-accuracy leave-one-out cross-validation was
run on - is not listed in the paper. It is recovered exactly from the data: the secondary validation
"generated technical replicates by running the cRNA samples of septic patients in region R5 (n = 14) of our
training set on the new BeadChip platform", and the GPL6947 series matrix contains exactly 14 arrays whose
titles begin with "Rerun_". Their patient codes give 8 melioidosis and 6 other-organism patients, matching
Figure 8a ("eight patients with melioidosis ... and six patients with sepsis caused by other organisms").
"""
import gzip, shutil, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/N0034")
OUT = Path("/data/rba4/processed/N0034"); OUT.mkdir(parents=True, exist_ok=True)
XLS = OUT / "xls"; XLS.mkdir(exist_ok=True)


def series_meta(path, key):
    for line in gzip.open(path, "rt"):
        if line.startswith(key): return [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
    raise KeyError(key)


def series_values(path):
    rows, names = [], None
    for line in gzip.open(path, "rt"):
        if line.startswith("!series_matrix_table_begin"): names = True; continue
        if line.startswith("!series_matrix_table_end"): break
        if names is True: names = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]; continue
        if names: rows.append(line.rstrip("\n").split("\t"))
    idx = [r[0].strip('"') for r in rows]
    V = np.array([[np.nan if x in ("", "null", "NA") else float(x) for x in r[1:]] for r in rows])
    return pd.DataFrame(V, index=idx, columns=names)


def read_xls(args):
    name, dest = args
    if not Path(dest).exists():
        with tarfile.open(RAW / "GSE13015_RAW.tar") as t, gzip.open(t.extractfile(name), "rb") as g, open(dest, "wb") as o:
            shutil.copyfileobj(g, o)
    d = pd.read_excel(dest, "Sheet1", header=None, skiprows=3, usecols=[0, 1, 2, 3, 4],
                      names=["probe", "signal", "det", "search_key", "symbol"])
    return name, d


if __name__ == "__main__":
    A, B = RAW / "GSE13015-GPL6106_series_matrix.txt.gz", RAW / "GSE13015-GPL6947_series_matrix.txt.gz"
    ta, ga = series_meta(A, "!Sample_title"), series_meta(A, "!Sample_geo_accession")
    tb = series_meta(B, "!Sample_title")
    ch = [series_meta(A, k) for k in ["!Sample_characteristics_ch1"]]
    chars = [l for l in gzip.open(A, "rt") if l.startswith("!Sample_characteristics_ch1")]
    def field(pref):
        for l in chars:
            v = [x.strip('"') for x in l.rstrip("\n").split("\t")[1:]]
            if v and v[0].startswith(pref): return [x[len(pref):].strip() for x in v]
        raise KeyError(pref)
    illness, pathogen = field("Illness:"), field("Pathogen:")
    assert len(ta) == 67 and len(tb) == 39, (len(ta), len(tb))

    rerun = sorted(x[len("Rerun_"):] for x in tb if x.startswith("Rerun_"))
    assert len(rerun) == 14, rerun
    r5_mel = [x for x in rerun if x.startswith("M")]; r5_oth = [x for x in rerun if x.startswith("I")]
    assert (len(r5_mel), len(r5_oth)) == (8, 6), (r5_mel, r5_oth)     # Figure 8a: 8 melioidosis, 6 other
    print("R5 (from the GPL6947 technical reruns):", rerun)

    S = pd.DataFrame(dict(title=ta, gsm=ga, illness=illness, pathogen=pathogen))
    S["is_r5"] = S.title.isin(rerun)
    assert int(S.is_r5.sum()) == 14, S.is_r5.sum()
    print(S[S.is_r5][["title", "illness", "pathogen"]].to_string(index=False))
    # R5's non-melioidosis patients, against the paper's region list
    # "R5: 1 Salmonella spp., 1 S. aureus, 1 Streptococcus non group A or B, 1 C. albicans, 2 E. coli, and 8 B. pseudomallei"
    print("R5 pathogens:", sorted(S[S.is_r5].pathogen.tolist()))

    if not (OUT / "signal.pkl").exists():
        with tarfile.open(RAW / "GSE13015_RAW.tar") as t:
            members = {m.name.split("_")[0].replace(".xls.gz", ""): m.name for m in t.getmembers()
                       if m.name.endswith(".xls.gz") and m.name.startswith("GSM")}
        want = [(members[g], str(XLS / f"{t_}.xls")) for g, t_ in zip(ga, ta)]
        assert len(want) == 67
        with ProcessPoolExecutor(8) as ex: res = list(ex.map(read_xls, want))
        order = {n: d for n, d in res}
        probes = order[want[0][0]].probe.to_numpy()
        sig, det = [], []
        for (n, _), title in zip(want, ta):
            d = order[n]; assert (d.probe.to_numpy() == probes).all(), title
            sig.append(d.signal.to_numpy(float)); det.append(d.det.to_numpy(float))
        Sig = pd.DataFrame(np.vstack(sig), index=ta, columns=probes)
        Det = pd.DataFrame(np.vstack(det), index=ta, columns=probes)
        ann = order[want[0][0]][["probe", "search_key", "symbol"]].set_index("probe")
        Sig.to_pickle(OUT / "signal.pkl"); Det.to_pickle(OUT / "det.pkl"); ann.to_pickle(OUT / "annot.pkl")
    Sig = pd.read_pickle(OUT / "signal.pkl"); Det = pd.read_pickle(OUT / "det.pkl")
    ann = pd.read_pickle(OUT / "annot.pkl")
    print("signal", Sig.shape, "detection", Det.shape, "annotation", ann.shape)

    # The GPL6106 series matrix (ID_REF = the BeadStudio ProbeID, i.e. the bead address) holds exactly the
    # per-sample AVG_Signal of the raw files multiplied by one constant per array - the across-array average
    # normalisation of the Methods ("rescale the difference in overall intensity to the median average
    # intensity for all samples across multiple arrays and chips"). The series matrix is therefore the
    # paper's step-1 normalised data and is used as the signal matrix; the detection P-values, which the
    # series matrix does not carry, come from the raw files.
    SM = series_values(A); SM.columns = [dict(zip(ga, ta))[c] for c in SM.columns]
    E = SM.reindex(Sig.columns.astype(str)).T; E.columns = Sig.columns; E = E.loc[Sig.index]
    rat = []
    for i in range(len(E)):
        m = Sig.to_numpy()[i] > 500
        rat.append((float(np.median(E.to_numpy()[i][m] / Sig.to_numpy()[i][m])),
                    float(np.std(E.to_numpy()[i][m] / Sig.to_numpy()[i][m]))))
    print("series matrix / raw AVG_Signal: per-array factor %.4f-%.4f, largest within-array sd %.2e"
          % (min(r for r, _ in rat), max(r for r, _ in rat), max(s for _, s in rat)))
    E.to_pickle(OUT / "expr.pkl")

    S.to_pickle(OUT / "samples.pkl")
    y = S.set_index("title").loc[list(S.title[S.is_r5]), "illness"]
    print("R5 labels:", y.value_counts().to_dict())
    print("written", OUT)
