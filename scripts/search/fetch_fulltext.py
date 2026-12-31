"""Fetch full-text XML for candidates (seed papers first, then the more specific queries); resumable.

Europe PMC's fullTextXML endpoint answered 500 for every request on 2026-12-30, so the text comes from
NCBI efetch (db=pmc), which serves the same JATS XML for the PMC open-access subset.
"""
import csv, gzip, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[2]; OUT = Path("/data/rba4/raw/fulltext"); OUT.mkdir(parents=True, exist_ok=True)
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
S = requests.Session(); S.headers["User-Agent"] = "rba4-literature-audit/1.0"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

def resolve(doi):
    for k in range(4):
        try:
            j = S.get(EPMC, params=dict(query=f'DOI:"{doi}"', format="json", resultType="core"), timeout=60).json()["resultList"]["result"]
            return next((x for x in j if (x.get("doi") or "").lower() == doi.lower()), {})
        except Exception: time.sleep(2 ** k)
    return {}

def seed_metadata():
    sm = ROOT / "literature/seed_metadata.tsv"
    if sm.exists(): return sm
    seeds = list(csv.DictReader(open(ROOT / "literature/seed_candidates.tsv"), delimiter="\t"))
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(lambda s: resolve(s["doi"]), seeds))
    with open(sm, "w") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow("study_id doi pmid pmcid year title journal open_access pub_types".split())
        for s, r in zip(seeds, res):
            w.writerow([s["study_id"], s["doi"], r.get("pmid", ""), r.get("pmcid", ""), r.get("pubYear", ""), " ".join((r.get("title") or "NOT_FOUND").split()),
                        ((r.get("journalInfo") or {}).get("journal") or {}).get("title", ""), r.get("isOpenAccess", ""), "|".join((r.get("pubTypeList") or {}).get("pubType", []))])
    return sm

def batch(ids):
    """One efetch call for up to 20 PMCIDs; split the returned article set back into single files."""
    todo = [i for i in ids if not (OUT / f"{i}.xml.gz").exists() and not (OUT / f"{i}.missing").exists()]
    if not todo: return 0
    for k in range(5):
        try:
            r = S.get(EFETCH, params=dict(db="pmc", id=",".join(x[3:] for x in todo), retmode="xml"), timeout=180)
            if r.ok and r.content.lstrip().startswith(b"<?xml"): break
        except requests.RequestException: pass
        time.sleep(3 * (k + 1))
    else: return 0
    parts = r.content.split(b"<article ")
    got = 0
    for p in parts[1:]:
        b = b"<article " + p.split(b"</article>")[0] + b"</article>"
        m = [x for x in b.split(b'pub-id-type="pmcid"')[1:2]]
        key = None
        for tok in (b'<article-id pub-id-type="pmc">', b'<article-id pub-id-type="pmcid">'):
            if tok in b: key = "PMC" + b.split(tok)[1].split(b"<")[0].decode().strip().replace("PMC", ""); break
        if key and key in todo: (OUT / f"{key}.xml.gz").write_bytes(gzip.compress(b)); got += 1
    for i in todo:
        if not (OUT / f"{i}.xml.gz").exists(): (OUT / f"{i}.missing").touch()
    return got

def main():
    sm = seed_metadata()
    ids = [r["pmcid"] for r in csv.DictReader(open(sm), delimiter="\t") if r["pmcid"]]
    rows = [r for r in csv.DictReader(open(ROOT / "literature/search_results.tsv"), delimiter="\t") if r["pmcid"] and not r["type_exclusion"]]
    spec = {f"Q{i}" for i in (1, 2, 3, 4, 5, 6)}; mid = {"Q7", "Q11", "Q12"}
    rank = lambda r: 0 if spec & set(r["queries"].split("|")) else 1 if mid & set(r["queries"].split("|")) else 2
    ids = list(dict.fromkeys(ids + [r["pmcid"] for r in sorted(rows, key=rank)]))
    if len(sys.argv) > 1: ids = ids[: int(sys.argv[1])]
    chunks = [ids[i:i + 20] for i in range(0, len(ids), 20)]
    n = 0
    with ThreadPoolExecutor(6) as ex:
        for i, g in enumerate(ex.map(batch, chunks), 1):
            n += g
            if i % 25 == 0: print(i * 20, len(ids), n, flush=True)
    print("done", len(ids), "stored", len(list(OUT.glob("*.xml.gz"))))
main()
