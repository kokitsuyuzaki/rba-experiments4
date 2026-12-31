"""Score full texts for sentences that place a learned step before the evaluation split."""
import csv, gzip, re, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from lxml import etree
ROOT = Path(__file__).resolve().parents[2]; FT = Path("/data/rba4/raw/fulltext")
BEFORE = r"(?:before|prior to|preced\w+|outside|ahead of|upstream of|then (?:subjected|used)|was (?:then|subsequently))"
CV = r"(?:cross[- ]valid\w+|\bCV\b|LOOCV|leave[- ]one[- ]out|k-fold|\d+-fold|train(?:ing)?[ -](?:and[ -])?test split|data split\w*|partition\w*|hold[- ]?out)"
WHOLE = r"(?:entire|whole|full|complete|all(?: of the)?|combined|pooled|total)\s+(?:data ?set|dataset|cohort|sample|samples|subjects|patients|matrix|data|population|set)"
STEP = dict(
 L1=r"(?:feature|variable|gene|probe|marker|predictor|descriptor|band|wavelength|biomarker|radiomic)s?\s+(?:selection|screening|filtering|extraction|reduction)|differential\w* express|\bDEGs?\b|univariate (?:analysis|cox|screening|filter)|LASSO|elastic ?net|recursive feature elimination|\bRFE\b|Boruta|ReliefF?|mutual information|chi-square(?:d)? test|t-test|ANOVA|Wilcoxon|Mann-Whitney|correlation (?:analysis|screening|filter)|log-?rank",
 L2=r"standardi[sz]|normali[sz]|z-?score|min-?max scal|scal(?:ing|ed) (?:to|the)|imputat|impute|missing value|batch (?:effect )?correct|ComBat|quantile normali|variance (?:filter|threshold)|log transform",
 L3=r"principal component|\bPCA\b|\bSVD\b|singular value decomposition|independent component|\bICA\b|non-?negative matrix factori[sz]|\bNMF\b|matrix factori[sz]|tensor (?:decomposition|factori[sz])|Tucker|PARAFAC|HOSVD|autoencoder|\bUMAP\b|t-SNE|partial least squares|\bPLS(?:-DA)?\b|latent (?:space|factor)|embedding",
 L5=r"\bSMOTE\b|ADASYN|over-?sampl|under-?sampl|re-?sampl|synthetic (?:minority|sample)|data augmentation|class balanc|balanc(?:ing|ed) the (?:data|dataset|classes)",
 L6=r"hyper-?parameter|grid search|model selection|tun(?:ing|ed)|optimal number of (?:features|components|genes)|best[- ]performing model")
DATA = r"GEO|Gene Expression Omnibus|GSE\d{3,}|TCGA|ArrayExpress|E-[A-Z]{4}-\d+|MTBLS\d+|PRIDE|PXD\d{5,}|MetaboLights|github\.com|zenodo|figshare|dryad|OpenNeuro|ABIDE|ADNI|UK ?Biobank|UCI|Kaggle|SRA|PDB|ChEMBL|PubChem|MIMIC"
rx = {k: re.compile(v, re.I) for k, v in {**STEP, "before": BEFORE, "cv": CV, "whole": WHOLE, "data": DATA}.items()}
SEC = re.compile(r"method|material|statistic|analysis|experiment|procedure|workflow|pipeline|model|result|preprocess|pre-process", re.I)

def sentences(p):
    t = etree.fromstring(gzip.decompress((FT / f"{p}.xml.gz").read_bytes()), etree.XMLParser(recover=True, huge_tree=True))
    for e in t.iter("xref"): e.text = ""
    out = []
    for sec in t.iter("sec", "abstract", "fig", "table-wrap"):
        head = (sec.findtext("title") or sec.tag).strip()[:60]
        txt = " ".join(" ".join(sec.itertext()).split())
        for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", txt):
            if 20 < len(s) < 700: out.append((head, s))
    return out, " ".join(" ".join(t.itertext()).split())

def one(pmcid):
    try: sents, whole = sentences(pmcid)
    except Exception as e: return [pmcid, "", 0, "", f"parse_error:{type(e).__name__}", ""]
    hits, steps = [], set()
    for head, s in sents:
        st = [k for k in STEP if rx[k].search(s)]
        if not st: continue
        ctx = bool(rx["before"].search(s) and rx["cv"].search(s)) or bool(rx["whole"].search(s) and rx["cv"].search(s)) or bool(rx["whole"].search(s) and SEC.search(head))
        if ctx: hits.append((head, "+".join(st), s)); steps |= set(st)
    score = len(hits) + 2 * bool(rx["whole"].search(whole) and rx["cv"].search(whole))
    return [pmcid, "+".join(sorted(steps)), score, "|".join(sorted({h for h, _, _ in hits}))[:200],
            "|".join(sorted(set(rx["data"].findall(whole))))[:200], " ~~ ".join(f"[{h}] {s}" for h, k, s in hits[:6])]

def main():
    ids = [f.name[:-7] for f in FT.glob("PMC*.xml.gz")]
    with ProcessPoolExecutor(24) as ex: rows = list(ex.map(one, ids, chunksize=20))
    rows.sort(key=lambda r: -r[2])
    with open(ROOT / "literature/screening.tsv", "w") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow("pmcid steps score sections data_mentions evidence_sentences".split()); w.writerows(rows)
    print("scanned", len(rows), "with >=1 hit", sum(r[2] > 0 for r in rows), "with >=3", sum(r[2] >= 3 for r in rows))
main()
