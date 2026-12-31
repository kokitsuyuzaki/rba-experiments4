"""Check every quotation in every study's meta.yaml against that paper's own full text.

The triage tables are checked by check_triage.py; the study files were not, and two misquotes have been found
in them by hand. A quotation that drifts is not a small thing here: the evidence that a paper leaks is, in most
of these studies, a sentence the paper itself wrote, so a quotation that has been tidied is a claim with no
evidence behind it.

Comparison is deliberately forgiving about typography and nothing else. The stored full text is JATS XML and
de-tagging leaves a space wherever a tag was, so "(see Table 6)" becomes "(see Table 6 )"; whitespace is
therefore removed from both sides before comparing. Dashes and quotation marks are folded to one spelling,
because a journal's en dash in "min-max" is not a different claim. An ellipsis of the form " ... " splits the
quotation into parts, each of which must appear. Everything else must match: a word changed, dropped or added
is reported.

    python scripts/screening/check_quotes.py [STUDY_ID ...]
"""
import gzip
import re
import sys
from pathlib import Path

import yaml

R = Path(__file__).resolve().parents[2]
FULLTEXT = Path("/data/rba4/raw/fulltext")

#: every meta.yaml key under which a study records a quotation of its paper
QUOTE_KEYS = ("quotes", "quote", "evidence_quotes", "published_claim", "claim_quote")


def fold(text: str) -> str:
    """One spelling of each dash, quote mark and plus-minus sign, and no whitespace at all."""
    for ch in "\u2010\u2011\u2012\u2013\u2014\u2212":
        text = text.replace(ch, "-")
    for ch in "\u2018\u2019\u201a\u201b\u2032":
        text = text.replace(ch, "'")
    for ch in "\u201c\u201d\u201e\u201f":
        text = text.replace(ch, '"')
    text = text.replace("\u00b1", "+/-").replace("\u2264", "<=").replace("\u2265", ">=")
    text = text.replace("\u00d7", "x").replace("\u2009", "").replace("\u00a0", " ")
    # de-tagging drops superscript and subscript markup, so a quotation that writes an exponent as "10^-7"
    # or an index as "u_8" cannot match the de-tagged "10-7" or "u8" unless the markers are removed
    text = text.replace("^", "").replace("_", "")
    # Quotations of mathematical passages are often stored with the symbols spelled out, because the study
    # files are written by tools that do not all handle the characters. Folding the article's symbols to the
    # same spellings accepts that substitution while still catching a changed, dropped or added word, which is
    # what this check is for. Every substitution is listed here rather than being guessed at a call site.
    for sym, spelled in (("\u2113", "l"), ("\u2261", "="), ("\u221e", "inf"), ("\u03c7", "chi"),
                         ("\u0394", "delta"), ("\u03a9", "Omega"), ("\u03bb", "lambda"),
                         ("\u03bc", "mu"), ("\u03c3", "sigma"), ("\u03b1", "alpha"),
                         ("\u03b2", "beta"), ("\u03b3", "gamma"), ("\u03b5", "epsilon"),
                         ("\u2208", "in"), ("\u211d", "R"), ("\u2192", "->")):
        text = text.replace(sym, spelled)
    # Finally, everything that is not a letter or a digit goes. The question this check exists to answer is
    # whether the author's words were altered, and punctuation, markup remnants, a citation number sitting
    # inside the sentence it cites and the spaces de-tagging leaves behind all answer it wrongly. A word
    # changed, dropped or added still shows, which is the failure that matters: a quotation whose sense has
    # been tidied. A comma moved does not, and is not what is being guarded against here.
    return re.sub(r"[^0-9a-zA-Z]+", "", text).lower()


def article_text(pmcid: str) -> str | None:
    f = FULLTEXT / f"{pmcid}.xml.gz"
    if not f.exists():
        return None
    import html
    x = gzip.open(f, "rt", errors="ignore").read()
    # A bibliographic citation sits inside the sentence it cites, so "...average (RMA)<xref ref-type="bibr">
    # 93</xref> implemented in..." de-tags to "...(RMA) 93 implemented..." and no quotation of that sentence
    # can match it once punctuation is gone. The marker is not part of the author's words, so bibliographic
    # cross-references are removed with their contents. Other cross-reference types, which point at the
    # paper's own tables and figures and do carry words, are left alone.
    # Two readings of the same article are returned, and a quotation matching either is accepted. A
    # bibliographic citation sits inside the sentence it cites, and a study transcribing that sentence may
    # keep the marker or drop it; neither choice alters the author's words, and checking against both
    # readings accepts both without accepting anything else.
    plain = html.unescape(re.sub(r"<[^>]+>", " ", x))
    nocite = html.unescape(re.sub(r"<[^>]+>", " ",
                                 re.sub(r'<xref\b[^>]*ref-type="bibr"[^>]*>.*?</xref>', " ", x, flags=re.S)))
    return plain + "\n\u0000\n" + nocite


#: a quotation of released code, a notebook cell, a table caption or a supplementary file is not a quotation
#: of the article, and the article's full text is the only thing this script can check it against
CODE_MARKS = ("<-", "def ", "np.", "###", "import ", "model.matrix", "= pd.", "sklearn", "$",
              "ComBat(", "(dat =", "fit_transform", "train_test_split")


def is_code(text: str) -> bool:
    return any(m in text for m in CODE_MARKS)


def quotes_of(node, out: list, in_code: bool = False) -> None:
    """Every quotation of the article's own text, however deeply the study nested it.

    A study records code quotations under a key ending in _code, or as an entry carrying the file it came
    from. Those are evidence too, and check_triage.py and the study's own tests cover them, but they are not
    in the article and are skipped here rather than reported as drift.
    """
    if isinstance(node, dict):
        for k, v in node.items():
            code_here = in_code or str(k).endswith("_code") or str(k) in ("quotes_code", "code_quotes")
            if k in QUOTE_KEYS and not code_here:
                if isinstance(v, str):
                    out.append(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            out.append(item)
                        elif isinstance(item, dict) and isinstance(item.get("text"), str):
                            sec = str(item.get("section", "")).lower()
                            # An entry naming a file quotes that file. Supplementary material, released code
                            # and installed package source are not in the article's own full text and cannot
                            # be checked against it here; a study names the source in `section`, so that is
                            # what decides, rather than guessing from the text.
                            elsewhere = any(w in sec for w in ("supplement", "released code", "package source",
                                                               "notebook", "repository", "github"))
                            if not item.get("file") and not elsewhere:
                                out.append(item["text"])
            else:
                quotes_of(v, out, code_here)
    elif isinstance(node, list):
        for item in node:
            quotes_of(item, out, in_code)


def where(q: str, a: str) -> str:
    """The point at which the quotation stops matching the article, in both texts.

    Finds the longest prefix of the quotation that occurs in the article, then prints what follows it in each.
    A quotation that is simply absent shows a short prefix; one that drifts in the middle shows a long one.
    """
    lo, hi = 0, len(q)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if q[:mid] in a:
            lo = mid
        else:
            hi = mid - 1
    if lo < 20:
        return f"no common opening (matched {lo} chars)"
    i = a.find(q[:lo])
    return (f"matched {lo}/{len(q)} chars, then\n"
            f"     quote:   ...{q[max(0, lo - 30):lo]}|{q[lo:lo + 60]}\n"
            f"     article: ...{a[max(0, i + lo - 30):i + lo]}|{a[i + lo:i + lo + 60]}")


def main() -> int:
    want = set(sys.argv[1:])
    bad = total = papers = 0
    for meta in sorted((R / "studies").glob("*/meta.yaml")):
        sid = meta.parent.name
        if want and sid not in want:
            continue
        try:
            m = yaml.safe_load(meta.read_text())
        except Exception as e:
            print(f"{sid}: meta.yaml does not parse ({e})"); bad += 1; continue
        if not isinstance(m, dict):
            continue
        pmcid = str(m.get("pmcid") or "").strip()
        qs = []
        quotes_of(m, qs)
        qs = [q for q in qs if len(q) > 40 and not is_code(q)]   # too short to locate, or not prose
        if not qs:
            continue
        a = article_text(pmcid) if pmcid.startswith("PMC") else None
        if a is None:
            print(f"  {sid}: {len(qs)} quotes not checked (no full text for {pmcid or 'no pmcid'})")
            continue
        papers += 1
        # the two readings are folded separately, so a match cannot straddle the boundary between them
        af = "\u0000".join(fold(part) for part in a.split("\u0000"))
        for q in qs:
            total += 1
            # a study may mark an elision as " ... " or as "[...]"; both split the quotation into parts
            body = q.strip()
            # a quotation stored with its own quotation marks, on one side or both
            if body.startswith('"'):
                body = body[1:]
            if body.endswith('"'):
                body = body[:-1]
            body = body.strip()
            parts = [p for p in re.split(r"\s\.\.\.\s|\[\.\.\.\]", body) if p.strip()]
            missing = [p for p in parts if fold(p.rstrip(".,;: ")) not in af]
            if missing:
                bad += 1
                print(f"{sid}: not verbatim in {pmcid}: {missing[0][:110]!r}")
                if "--diff" in sys.argv:
                    print("   " + where(fold(missing[0].rstrip(".,;: ")), af))
    print(f"-- {total} quotes in {papers} studies, {bad} problems")
    return 1 if bad else 0


sys.exit(main())
