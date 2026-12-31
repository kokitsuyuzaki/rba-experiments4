"""N0070 step 2: turn the probe-level PM matrices written by prepare.R into the compact arrays the
condition grid needs, and check the cohort against the paper.

What is stored, per platform block:

* ``sorted_<tag>.npy``  (arrays x probes, float32) the background-corrected PM values of each array,
  sorted ascending.  A quantile-normalisation reference for *any* subset of arrays is the row-mean of
  this matrix over that subset, so a fold can refit the normalisation in milliseconds instead of
  re-sorting 600,000 probes per array.
* ``ranks_<tag>.npy``   (arrays x selected probes, int32) the rank of each probe of interest within its
  own array.  The quantile-normalised value of that probe is ``reference[rank]``.
* ``probe_probeset_<tag>.txt`` the probeset of each selected probe, in the same column order.

"Probes of interest" are the probes of the probesets that annotate to the disulfidptosis gene universe
and that exist on both platforms; nothing downstream of the summarisation ever looks at another gene,
because the model's candidate features are the disulfidptosis-related DEGs (Methods, "Screening for
disulfidptosis-related DEGs"), not the genome-wide DEG list, which only feeds the enrichment narrative.

THE GENE UNIVERSE IS AN ASSUMPTION.  The paper says only "the disulfidptosis-related genes were obtained
from previous studies [6, 20-23]" and never lists them; [6] is Liu X et al., Nat Cell Biol 2023;25:404-14.
``UNIVERSE`` below is the 24-gene set that that paper's actin-cytoskeleton / cystine-transport programme
is conventionally reduced to in this literature.  It is *checkable against the paper* here: Supplement
Table 1 of PMC11282767 names 22 genes and marks each as a eutopic and/or ectopic disulfidptosis-related
DEG; those 22 are exactly ``UNIVERSE`` minus NDUFA11 and MYL6, they split 20 eutopic / 16 ectopic, and the
paper reports "we obtained 20 and 16 disulfidptosis-related DEGs in eutopic and ectopic endometrial
tissue, respectively".  ``SUPP_EUTOPIC_DEGS`` and ``SUPP_AFTER_CORFILTER`` below are read off that
supplement and off Supplement Figure 1A and are used only as reproduction checkpoints, never as inputs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("/data/rba4/processed/N0070")
TAGS = ["hgu133a2", "hgu133plus2"]

# the assumed universe (see module docstring); 24 genes
UNIVERSE = ["SLC7A11", "SLC3A2", "RPN1", "NCKAP1", "NDUFA11", "NDUFS1", "NUBPL", "OXSM",
            "LRPPRC", "GYS1", "ACTB", "ACTN4", "CAPZB", "DSTN", "FLNA", "FLNB", "INF2",
            "IQGAP1", "MYH9", "MYH10", "MYL6", "PDLIM1", "CD2AP", "TLN1"]

# verified against the deposited supplement, used only to score the reproduction
SUPP_EUTOPIC_DEGS = ["ACTB", "ACTN4", "CAPZB", "CD2AP", "DSTN", "FLNA", "GYS1", "INF2", "IQGAP1",
                     "LRPPRC", "MYH10", "MYH9", "NCKAP1", "NDUFS1", "NUBPL", "OXSM", "PDLIM1",
                     "SLC3A2", "SLC7A11", "TLN1"]                     # Supplement Table 1, 20 genes
SUPP_AFTER_CORFILTER = ["SLC7A11", "IQGAP1", "LRPPRC", "MYH10", "NUBPL", "GYS1", "PDLIM1", "ACTB",
                        "ACTN4", "TLN1"]                              # Supplement Figure 1A, 10 genes
PAPER_SIGNATURE = ["ACTB", "GYS1", "IQGAP1", "MYH10", "NUBPL", "SLC7A11", "TLN1"]   # Results, 7 genes


def load_block(tag):
    ps = np.array(open(OUT / f"{tag}_probeset.txt").read().split(), dtype=object)
    s = pd.read_csv(OUT / f"{tag}_samples.tsv", sep="\t")
    n_probes, n_arrays = len(ps), len(s)
    pm = np.fromfile(OUT / f"{tag}_pm.f64", dtype="<f8").reshape(n_arrays, n_probes)
    return ps, s, pm


def main():
    rep = {}
    ann = {t: pd.read_csv(OUT / f"{t}_symbol.tsv", sep="\t") for t in TAGS}
    blocks = {t: load_block(t) for t in TAGS}

    # probesets of the universe present on both platforms, with the same symbol on both
    sets = {}
    for t in TAGS:
        a = ann[t]
        sets[t] = a[a.SYMBOL.isin(UNIVERSE)].drop_duplicates(["PROBEID", "SYMBOL"])
    common = set(sets[TAGS[0]].PROBEID) & set(sets[TAGS[1]].PROBEID)
    m = sets[TAGS[0]][sets[TAGS[0]].PROBEID.isin(common)].sort_values(["SYMBOL", "PROBEID"])
    m = m.drop_duplicates("PROBEID")                      # one symbol per probeset
    probesets = list(m.PROBEID)
    sym_of = dict(zip(m.PROBEID, m.SYMBOL))
    rep["n_universe_genes"] = len(UNIVERSE)
    rep["n_probesets_both_platforms"] = len(probesets)
    rep["genes_with_probesets"] = sorted(set(sym_of.values()))
    rep["genes_without_probesets"] = sorted(set(UNIVERSE) - set(sym_of.values()))

    samples, labels, platform = [], [], []
    for code, t in enumerate(TAGS):
        ps, s, pm = blocks[t]
        sel = np.flatnonzero(np.isin(ps, probesets))
        order = np.argsort(pm, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(pm.shape[1])[None, :].repeat(pm.shape[0], 0), axis=1)
        srt = np.take_along_axis(pm, order, axis=1)
        np.save(OUT / f"sorted_{t}.npy", srt)
        np.save(OUT / f"ranks_{t}.npy", ranks[:, sel].astype("<i4"))
        Path(OUT / f"probe_probeset_{t}.txt").write_text("\n".join(ps[sel]) + "\n")
        # how often two probes of one array tie: plain ranks and affy's tie-averaging then differ
        ties = int((np.diff(srt, axis=1) == 0).sum())
        rep[f"{t}_tie_fraction"] = ties / srt.size
        rep[f"{t}_n_probes"] = int(pm.shape[1])
        rep[f"{t}_n_selected_probes"] = int(len(sel))
        rep[f"{t}_n_arrays"] = int(pm.shape[0])
        samples += list(s["sample"]); labels += list(s["label"]); platform += [code] * len(s)

    meta = pd.DataFrame(dict(sample=samples, label=labels, platform=platform))
    meta["dataset"] = np.where(meta.platform == 0, "GSE25628", "GSE51981")
    meta.to_csv(OUT / "samples.tsv", sep="\t", index=False)
    Path(OUT / "probesets.txt").write_text("\n".join(probesets) + "\n")
    pd.DataFrame(dict(probeset=probesets, symbol=[sym_of[p] for p in probesets])).to_csv(
        OUT / "probeset_symbol.tsv", sep="\t", index=False)

    rep["n_samples"] = int(len(meta))
    rep["class_counts"] = meta.label.value_counts().to_dict()
    rep["paper_table1"] = {"EMs": 85, "control": 40, "total": 125}
    rep["checkpoints"] = {"supp_table1_eutopic_degs": SUPP_EUTOPIC_DEGS,
                          "supp_fig1A_after_correlation_filter": SUPP_AFTER_CORFILTER,
                          "paper_signature": PAPER_SIGNATURE}
    (OUT / "prepare_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
