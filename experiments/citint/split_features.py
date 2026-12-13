"""Features of each labelled citation for splitting the score (paper Figure 4 and Results): where the annotators' evidence sits in
the cited paper, the section of the citing paper the citation is in, the cited paper's age when cited, and whether
the two papers share an author. Train + dev only (jobs/e2e_20261110's selected_*.json); test is never read.

    .venv/Scripts/python experiments/citint/split_features.py [jobs/e2e_20261110]   -> <job>/split_features.json

- evidence: "title or abstract" if any evidence segment is in the cited paper's title or abstract
  (datasets/citint_abstracts.json, matched on normalised text), "body only" if all are elsewhere, "none" if none was
  annotated (Citation-Integrity annotates no evidence for some labels, e.g. most ETIQUETTE and IRRELEVANT).
- section: the title of the top-level <sec> of the citing paper's JATS (datasets/citint_citing/<PMCID>.xml) holding
  the paragraph that holds the citation, mapped to Introduction / Methods / Results / Discussion; combined or
  unmatched titles are "other", a paragraph not found is "unknown".
- age, self-citation: Europe PMC core records of the citing and cited papers (POST search by PMCID, 100 a batch,
  cached in <job>/epmc_meta.json): age = citing pubYear - cited pubYear; shared author = a surname plus first initial
  in both author lists.
"""
import ast
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "jobs/e2e_20261110")
ANN = ROOT / "datasets/ci_annotations/annotations"
CITING = ROOT / "datasets/citint_citing"
ABSTRACTS = json.load(open(ROOT / "datasets/citint_abstracts.json", encoding="utf-8"))
MARK = re.compile(r"\[?<\|(?:multi_|other_)?cit\|>\]?")


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def lst(v):
    return ast.literal_eval(v) if isinstance(v, str) else (v or [])


def annotation(r):
    return json.load(open(ANN / r["split"].capitalize() / "citations" / r["cited"] / r["file"], encoding="utf-8"))


def evidence_place(a, cited):
    segs = [e["text"] for e in lst(a["evidence_segments"])]
    if not segs:
        return "none"
    abstract = ABSTRACTS.get(cited) or {}
    top = norm((abstract.get("title") or "") + " " + (abstract.get("abstract") or "")) if isinstance(abstract, dict) \
        else norm(str(abstract))
    for e in segs:
        n = norm(e)
        if n and (n in top or (len(n) > 40 and n[:60] in top)):
            return "title or abstract"
    return "body only"


SECTION_WORDS = [("Introduction", ("introduction", "background")),
                 ("Methods", ("method", "material", "experimental procedure", "patients", "study design", "subjects")),
                 ("Results", ("result", "finding")),
                 ("Discussion", ("discussion", "conclusion"))]


def section_of(title):
    t = (title or "").lower()
    hits = [name for name, words in SECTION_WORDS if any(w in t for w in words)]
    return hits[0] if len(hits) == 1 else "other"


_xml_cache = {}


def citing_sections(pmcid):
    """(normalised paragraph text, top-level section title) for every <p> in the body."""
    if pmcid in _xml_cache:
        return _xml_cache[pmcid]
    out = []
    p = CITING / f"{pmcid}.xml"
    if p.exists():
        root = ET.parse(p).getroot()
        body = next(root.iter("body"), None)
        if body is not None:
            for sec in body.findall("sec"):
                title = sec.findtext("title") or ""
                for para in sec.iter("p"):
                    out.append((norm("".join(para.itertext())), title))
            for para in body.findall("p"):   # paragraphs outside any section
                out.append((norm("".join(para.itertext())), ""))
    _xml_cache[pmcid] = out
    return out


def section_place(a, pmcid):
    ctx = " ".join(c["text"] for c in lst(a["citation_context"]))
    probe = norm(MARK.split(ctx)[0])[:60] or norm(MARK.sub(" ", ctx))[:60]
    if len(probe) < 20:
        probe = norm(MARK.sub(" ", a["citing_paragraph"]))[:60]
    for text, title in citing_sections(pmcid):
        if probe and probe in text:
            return section_of(title) if title else "other"
    return "unknown"


def epmc_meta(pmcids):
    cache_p = JOB / "epmc_meta.json"
    cache = json.load(open(cache_p, encoding="utf-8")) if cache_p.exists() else {}
    todo = sorted(set(pmcids) - set(cache))
    for i in range(0, len(todo), 100):
        part = todo[i:i + 100]
        resp = requests.post("https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST",
                             data={"query": " OR ".join(f"PMCID:{p}" for p in part), "format": "json",
                                   "resultType": "core", "pageSize": 1000}, timeout=60)
        resp.raise_for_status()
        for rec in resp.json().get("resultList", {}).get("result", []):
            if rec.get("pmcid"):
                authors = [(a.get("lastName") or "", (a.get("firstName") or a.get("initials") or " ")[0])
                           for a in (rec.get("authorList") or {}).get("author", []) if a.get("lastName")]
                cache[rec["pmcid"]] = {"year": int(rec["pubYear"]) if rec.get("pubYear") else None, "authors": authors,
                                       "types": (rec.get("pubTypeList") or {}).get("pubType", [])}
        print(f"  Europe PMC: {min(i + 100, len(todo))}/{len(todo)}")
    json.dump(cache, open(cache_p, "w", encoding="utf-8"))
    return cache


rows = [r for sp in ("train", "dev") for r in json.load(open(JOB / f"selected_{sp}.json", encoding="utf-8"))]
cited_pmc = {r["cited"]: r["cited"].split("_", 1)[1] for r in rows}
meta = epmc_meta({r["pmcid"] for r in rows} | set(cited_pmc.values()))
out = {}
for r in rows:
    a = annotation(r)
    citing, cited = meta.get(r["pmcid"], {}), meta.get(cited_pmc[r["cited"]], {})
    age = citing["year"] - cited["year"] if citing.get("year") and cited.get("year") else None
    shared = bool({(l.lower(), f.lower()) for l, f in citing.get("authors", [])}
                  & {(l.lower(), f.lower()) for l, f in cited.get("authors", [])}) if citing and cited else None
    out[f"{r['cited']}/{r['file']}"] = {"evidence": evidence_place(a, r["cited"]), "section": section_place(a, r["pmcid"]),
                                       "age": age, "self_citation": shared,
                                       "cited_review": "Review" in cited.get("types", []) or "review-article" in cited.get("types", [])}
json.dump(out, open(JOB / "split_features.json", "w", encoding="utf-8"), indent=0)
from collections import Counter
for k in ("evidence", "section", "self_citation", "cited_review"):
    print(k, Counter(v[k] for v in out.values()).most_common())
ages = [v["age"] for v in out.values() if v["age"] is not None]
print("age: n", len(ages), "min", min(ages), "median", sorted(ages)[len(ages) // 2], "max", max(ages))
