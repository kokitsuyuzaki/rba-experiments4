"""Resumable download with size check and provenance log. usage: fetch.py STUDY_ID manifest.tsv   (columns: name url [size])"""
import csv, datetime, hashlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sid, man = sys.argv[1:3]
D = Path("/data/rba4/raw") / sid; D.mkdir(parents=True, exist_ok=True)
def one(r):
    f = D / r["name"]; f.parent.mkdir(parents=True, exist_ok=True); want = int(r.get("size") or 0)
    if want and f.exists() and f.stat().st_size > want: f.unlink()
    for _ in range(25):
        if want and f.exists() and f.stat().st_size == want: break
        p = subprocess.run(["curl", "-sSL", "--fail", "-C", "-", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60", "-o", str(f), r["url"]], capture_output=True, text=True)
        if p.returncode == 0 and not want: break
    ok = f.exists() and f.stat().st_size > 0 and (not want or f.stat().st_size == want)
    if ok and f.suffix.lower() not in (".html", ".htm"):
        head = f.open("rb").read(400).lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html", b"<?xml version=\"1.0\" encoding=\"utf-8\"?><!doctype html")):
            return [sid, r["name"], r["url"], f.stat().st_size, "", datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "HTML_NOT_DATA"]
    h = hashlib.sha256(f.read_bytes()).hexdigest() if ok else ""
    return [sid, r["name"], r["url"], f.stat().st_size if f.exists() else 0, h, datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "ok" if ok else "FAILED"]
rows = list(csv.DictReader(open(man), delimiter="\t"))
with ThreadPoolExecutor(3) as ex: res = list(ex.map(one, rows))
O = Path(__file__).resolve().parents[2] / "studies" / sid; O.mkdir(parents=True, exist_ok=True)
with open(O / "downloads.tsv", "w") as f:
    w = csv.writer(f, delimiter="\t"); w.writerow("study_id file url bytes sha256 retrieved_utc status".split()); w.writerows(res)
print(sid, "ok", sum(r[-1] == "ok" for r in res), "failed", [r[1] for r in res if r[-1] != "ok"])
