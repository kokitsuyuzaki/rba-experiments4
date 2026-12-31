"""Europe PMC literature search: queries x periods, cursor paging, dedup, full log."""
import csv, datetime, gzip, json, re, sys, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, yaml
ROOT = Path(__file__).resolve().parents[2]
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OUT = Path("/data/rba4/raw/epmc"); OUT.mkdir(parents=True, exist_ok=True)
CAP = 1500
PERIODS = [("1900-01-01", "2009-12-31"), ("2010-01-01", "2014-12-31"), ("2015-01-01", "2019-12-31"),
           ("2020-01-01", "2022-12-31"), ("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")]

def get(params):
    for k in range(6):
        try:
            r = requests.get(API, params=params, timeout=120)
            if r.ok: return r.json()
        except requests.RequestException: pass
        time.sleep(2 ** k)
    raise RuntimeError(f"Europe PMC failed: {params['query'][:80]}")

def one(job):
    qid, q, (a, b) = job
    full = f"({' '.join(q.split())}) AND IN_PMC:Y AND FIRST_PDATE:[{a} TO {b}]"
    cache = OUT / f"{qid}_{a[:4]}.json.gz"
    if cache.exists(): d = json.load(gzip.open(cache, "rt"))
    else:
        cur, rows, hits = "*", [], None
        while True:
            j = get(dict(query=full, format="json", resultType="core", pageSize=250, cursorMark=cur))
            hits = j["hitCount"]; rows += j["resultList"]["result"]; nxt = j.get("nextCursorMark")
            if not j["resultList"]["result"] or len(rows) >= min(hits, CAP) or nxt in (None, cur): break
            cur = nxt
        d = dict(query=full, time=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), hits=hits, rows=rows[:CAP])
        with gzip.open(cache, "wt") as f: json.dump(d, f)
    print(qid, a[:4], d["hits"], len(d["rows"]), flush=True)
    return qid, a, b, d

norm = lambda t: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", t or "").lower())
def main():
    qs = yaml.safe_load(open(ROOT / "literature/queries/queries.yaml"))
    jobs = [(k, v, p) for k, v in qs.items() for p in PERIODS]
    with ThreadPoolExecutor(5) as ex: res = list(ex.map(one, jobs))
    recs, index, log = [], {}, []
    for qid, a, b, d in res:
        log.append([qid, a, b, d["time"], d["hits"], len(d["rows"]), max(0, d["hits"] - len(d["rows"])), d["query"]])
        for r in d["rows"]:
            keys = [k for k in (("doi", (r.get("doi") or "").lower()), ("pmid", r.get("pmid")), ("pmcid", r.get("pmcid")), ("t", norm(r.get("title")))) if k[1]]
            hit = next((index[k] for k in keys if k in index), None)
            if hit is None:
                hit = dict(doi=(r.get("doi") or "").lower(), pmid=r.get("pmid", ""), pmcid=r.get("pmcid", ""), title=" ".join((r.get("title") or "").split()),
                    year=r.get("pubYear", ""), journal=((r.get("journalInfo") or {}).get("journal") or {}).get("title", ""), open_access=r.get("isOpenAccess", ""),
                    pub_types="|".join((r.get("pubTypeList") or {}).get("pubType", [])), queries=set())
                recs.append(hit)
            hit["queries"].add(qid)
            for k in keys: index[k] = hit
    bad = re.compile(r"review|editorial|letter|comment|news|erratum|retract|preprint|protocol", re.I)
    for r in recs:
        r["queries"] = "|".join(sorted(r["queries"], key=lambda s: int(s[1:])))
        m = bad.search(r["pub_types"]); r["type_exclusion"] = m[0].lower() if m else ""
    with open(ROOT / "literature/search_results.tsv", "w") as f:
        w = csv.DictWriter(f, list(recs[0]), delimiter="\t"); w.writeheader(); w.writerows(recs)
    with open(ROOT / "literature/search_log.tsv", "w") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow("query_id from to retrieved_utc hits fetched not_fetched query".split()); w.writerows(log)
    print("unique", len(recs), "after type exclusion", sum(not r["type_exclusion"] for r in recs))
main()
