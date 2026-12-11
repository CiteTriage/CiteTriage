"""Score Phase 1 on the Citation-Integrity citing papers: the metric of the extraction fixing loop.

Re-runs the extraction from the cached markdown (extract_citing.py stage 1) for every
numbered-citation paper of a split, then scores it against two references:

  PMC XML (every citation in the paper). Each <xref ref-type="bibr"> in a <p> gives a gold
  (reference number, sentence); "1–4" written as two xrefs joined by a dash is expanded.
    recall      gold (number, sentence) pairs in body paragraphs for which we extracted a
                citation with that number whose claim holds ≥ 60% of the sentence's words
    precision   our citations whose number is cited (xref) in an XML paragraph, table or
                caption holding ≥ 60% of the claim's words
    refs        XML references whose number we parsed to the same work (DOI equal, or our
                ref_text holds ≥ 50% of the XML title's words); also missing / no-title counts
  Annotations (the citations the end-to-end evaluation will use):
    found       an extracted citation with the annotated number, or the number of the XML
                reference with the cited title, whose claim holds ≥ 60% of the words of the
                annotated context's sentences that hold the marker
    right ref   of those, our reference entry for that number matches the cited title

    python experiments/citint/score_extract.py [--split train] [--save run.json] [--diff prev.json]
                                               [--misses N] [--pmcids PMC1,PMC2] [--from DIR] [--style author-year]
"""
import argparse, json, os, re, sys, time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_extract import PLACEHOLDER_RE, annotations, marker_numbers, overlap, words
from extract_citing import CITING, MD, extract

MARKER_CONTEXT_RE = re.compile(r"<\|(?:multi_)?cit\|>")
NUMERIC_XREF_RE = re.compile(r"^\s*[\[(]?\s*\d+\s*(?:[–—-]\s*\d+\s*)?[\])]?\s*$")
DASH_RE = re.compile(r"^\s*[–—-]\s*$")
MARKER_RE = re.compile(r"[\[(][\d\s,;–—-]+[\])]")
UNITS = {"p": "body", "caption": "caption", "td": "table", "th": "table"}
# A crude gold splitter, deliberately independent of citation_extract._split_sentences.
GOLD_ABBREV_RE = re.compile(r"\b(et al|e\.g|i\.e|Fig|Figs|vs|ca|approx|Ref|Refs|no|No)\.")
# A sentence ends at . ! ? plus any xrefs right after it ("replicated.[15] We"), before a capital.
GOLD_BOUNDARY_RE = re.compile(r"[.!?](?:[\s,;–—-]*\x02)*\s+(?=[A-Z(\[])")


def ref_numbers(root):
    """rid → printed reference number (numeric <label>, else position in the list)."""
    nums = {}
    for i, ref in enumerate(root.iter("ref"), 1):
        label = re.sub(r"[^\d]", "", ref.findtext("label") or "")
        nums[ref.get("id")] = int(label) if label else i
    return nums


def unit_text(el, skip):
    """Text of a paragraph/cell with bibr xrefs replaced by a placeholder; nested units skipped.
    Returns (text, [(offset, rid list, xref text, text after the xref up to the next element)])."""
    parts, xrefs = [], []

    def walk(e, top):
        if not top and e.tag in skip:
            return
        if e.tag == "xref" and e.get("ref-type") == "bibr":
            xrefs.append((sum(map(len, parts)), (e.get("rid") or "").split(), "".join(e.itertext())))
            parts.append(" \x02 ")
        else:
            parts.append(e.text or "")
            for c in e:
                walk(c, False)
                parts.append(c.tail or "")
    walk(el, True)
    return "".join(parts), xrefs


def gold_sentence(text, offset):
    masked = GOLD_ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "\x00", text)
    starts = [0] + [m.end() for m in GOLD_BOUNDARY_RE.finditer(masked)]
    start = max(s for s in starts if s <= offset)
    end = min([s for s in starts if s > offset] + [len(text)])
    return text[start:end]


def clean(text):
    return re.sub(r"\s+", " ", text.replace("\x02", " ")).strip()


def gold_from_xml(pmcid):
    """→ (numbered?, refs {n: (doi, title, pmid)}, citations [(n, kind, sentence, unit text)],
    first author and year {n: (surname or collab, year)})"""
    root = ET.parse(os.path.join(CITING, pmcid + ".xml")).getroot()
    nums = ref_numbers(root)
    all_xrefs = [x for x in root.iter("xref") if x.get("ref-type") == "bibr"]
    # Numbered: the xref text is the reference's own number (author-year xrefs can hold just a year).
    def is_number(x):
        t = "".join(x.itertext())
        ns = {nums.get(r) for r in (x.get("rid") or "").split()}
        return bool(NUMERIC_XREF_RE.match(t)) and any(int(d) in ns for d in re.findall(r"\d+", t))
    numbered = bool(all_xrefs) and sum(map(is_number, all_xrefs)) >= 0.8 * len(all_xrefs)
    refs, author_year = {}, {}
    for ref in root.iter("ref"):
        doi = ref.findtext(".//pub-id[@pub-id-type='doi']")
        title = "".join(ref.find(".//article-title").itertext()) if ref.find(".//article-title") is not None else ref.findtext(".//source")
        pmid = (ref.findtext(".//pub-id[@pub-id-type='pmid']") or "").strip() or None
        refs[nums[ref.get("id")]] = ((doi or "").strip().lower() or None, clean(title or "") or None, pmid)
        first = ref.findtext(".//surname") or ref.findtext(".//collab")
        year = re.match(r"\d{4}", (ref.findtext(".//year") or "").strip())
        if first and year:
            author_year[nums[ref.get("id")]] = (clean(first), year.group(0))

    cites = []
    body = root.find("body")
    for scope in [e for e in (body, root.find("back")) if e is not None]:
        in_caption = {p for cap in scope.iter("caption") for p in cap.iter("p")}
        in_table = {p for tw in scope.iter("table-wrap-foot") for p in tw.iter("p")}
        # Precision compares a table claim (a flattened row) with the whole table, not one cell.
        table_of = {c: tw for tw in scope.iter("table-wrap") for c in tw.iter() if c.tag in UNITS}
        for el in scope.iter():
            if el.tag not in UNITS:
                continue
            text, xrefs = unit_text(el, set(UNITS))
            if not xrefs:
                continue
            kind = "caption" if el in in_caption else "table" if el in in_table else UNITS[el.tag]
            # Precision compares with the unit's xref text kept: an author-year claim keeps its
            # "(Grice et al., 2009; …)", which would otherwise count as words missing from the XML.
            pieces = text.split("\x02")
            full = "".join(p + (xrefs[i][2] if i < len(xrefs) else "") for i, p in enumerate(pieces))
            for i, (off, rids, xtext) in enumerate(xrefs):
                ns = [nums[r] for r in rids if r in nums]
                m = re.match(r"\s*(\d+)\s*[–—-]\s*(\d+)\s*$", xtext)
                if m and int(m.group(2)) - int(m.group(1)) < 50:
                    ns += range(int(m.group(1)), int(m.group(2)) + 1)
                # "[3]–[6]": two xrefs with only a dash between → 4, 5 are cited too
                if i + 1 < len(xrefs) and ns:
                    nxt = xrefs[i + 1]
                    between = text[off + 3: nxt[0]]
                    nn = [nums[r] for r in nxt[1] if r in nums]
                    if DASH_RE.match(between) and nn and 0 < nn[0] - max(ns) < 50:
                        ns += range(max(ns) + 1, nn[0])
                sent = clean(gold_sentence(text, off))
                unit = clean(" ".join(table_of[el].itertext())) if el in table_of else clean(full)
                for n in set(ns):
                    cites.append((n, kind, sent, unit))
    return numbered, refs, cites, author_year


def doi_of(ref):
    return (ref.get("doi") or "").lower().rstrip(".") or None


def score_paper(pmcid, ex, gold_refs, gold_cites):
    claims = defaultdict(list)
    for c in ex["citations"]:
        claims[c["ref_number"]].append(c["claim"])
    res = {"recall": [], "precision": [], "refs": []}
    seen = set()
    for n, kind, sent, _ in gold_cites:
        if kind != "body" or (n, sent) in seen or not words(sent):
            continue
        seen.add((n, sent))
        best = max((overlap(sent, c) for c in claims[n]), default=0.0)
        res["recall"].append({"n": n, "sentence": sent, "found": best >= 0.6, "best": round(best, 2)})
    units_by_n = defaultdict(list)
    for n, _, _, unit in gold_cites:
        units_by_n[n].append(unit)
    for c in ex["citations"]:
        claim = MARKER_RE.sub(" ", c["claim"])
        best = max((overlap(claim, u) for u in units_by_n[c["ref_number"]]), default=0.0)
        res["precision"].append({"n": c["ref_number"], "claim": c["claim"], "ok": best >= 0.6, "best": round(best, 2)})
    for n, gold in sorted(gold_refs.items()):
        ours = ex["refs"].get(str(n))
        same = same_work(gold, ours) if ours else None
        status = "missing" if not ours else "unverifiable" if same is None else "ok" if same else "wrong"
        item = {"n": n, "status": status}
        if status == "wrong":
            # for ref_causes.py: what we parsed, the gold, and whether a neighbour is the same work
            item.update(ours=ours, gold=gold, neighbour=next(
                (k for k in (n - 1, n + 1) if str(k) in ex["refs"] and same_work(gold, ex["refs"][str(k)])), None))
        res["refs"].append(item)
    res["n_refs_ours"] = max(map(int, ex["refs"]), default=0)
    return res


def same_work(gold, ours):
    """Is our parsed reference the XML reference (doi, title, pmid)? None if the XML gives too little."""
    doi, title, pmid = gold
    if doi and doi_of(ours) == doi:
        return True
    # a PubMed link: "ncbi.nlm.nih.gov/pubmed/19684046", "list_uids=23245609"
    if pmid and re.search(rf"(?:pubmed/|pubmed\.ncbi\.nlm\.nih\.gov/|list_uids=){pmid}\b", ours.get("url") or ""):
        return True
    # A web page kept as its URL ("who.int/…/sitrep-51.pdf") can't be checked against a title
    if not doi and not pmid and ours.get("url") and not ours.get("ref_text"):
        return None
    if title and len(words(title)) >= 3:
        return overlap(title, ours.get("ref_text") or "") >= 0.5 or bool(doi and doi in (ours.get("url") or "").lower())
    return None


def align_refs(ex, gold_refs, gold_author_year):
    """Author-year papers have no printed numbers: renumber our refs and citations to the XML
    reference that is the same work, so a dropped or split entry doesn't shift the rest. An XML
    reference too bare to check (no DOI match, title only the journal's) is aligned by its first
    author and year at the start of our text; score_paper still reports it as unverifiable. A
    citation of an entry matching no XML reference gets a negative number: a false citation.
    Pairs are taken best first: a DOI/PMID match, then title overlap, the first author and year
    adding to it ("Crystal structure of dimeric HIV-1 capsid" also half-matches another title)."""
    pairs = []
    for n, gold in gold_refs.items():
        surname, year = gold_author_year.get(n, ("", ""))
        surname = surname.lower()
        for k, ours in ex["refs"].items():
            text = (ours.get("ref_text") or "").lower()
            first = bool(surname) and surname in text[:len(surname) + 20] and year in text
            same = same_work(gold, ours)
            if same:
                exact = gold[0] and doi_of(ours) == gold[0] or gold[2] and gold[2] in (ours.get("url") or "")
                pairs.append(((3 if exact else overlap(gold[1], text)) + 0.5 * first, n, k))
            elif same is None and first and same_work(gold, {"ref_text": ""}) is None:
                pairs.append((0.5, n, k))
    to_gold, aligned = {}, set()
    for _, n, k in sorted(pairs, reverse=True):
        if k not in to_gold and n not in aligned:
            to_gold[k] = n
            aligned.add(n)
    return {**ex, "refs": {str(to_gold[k]): r for k, r in ex["refs"].items() if k in to_gold},
            "citations": [{**c, "ref_number": to_gold.get(str(c["ref_number"]), -c["ref_number"])}
                          for c in ex["citations"]]}


def annotated(split):
    by_paper = defaultdict(list)
    for pmcid, f, cited, title, a in annotations([split]):
        nums = marker_numbers(a["marker_span"]["text"])
        # a context can add neighbouring sentences; the citation is in the ones holding its marker
        holding = [c["text"] for c in a["citation_context"] if MARKER_CONTEXT_RE.search(c["text"])]
        ctx = PLACEHOLDER_RE.sub(" ", " ".join(holding or [c["text"] for c in a["citation_context"]]))
        by_paper[pmcid].append({"file": os.path.basename(f), "nums": nums, "title": title, "context": ctx.strip(),
                                "cited": cited, "label": a["label"], "paragraph": a["citing_paragraph"]})
    return by_paper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--pmcids")
    ap.add_argument("--from", dest="source", help="score saved extract JSONs in this dir (e.g. GROBID's)")
    ap.add_argument("--style", default="all", choices=["all", "numbered", "author-year"],
                    help="all (the headline: every paper with a PDF), or one citation style; "
                         "author-year refs are aligned to the XML by DOI/title")
    ap.add_argument("--save")
    ap.add_argument("--diff")
    ap.add_argument("--misses", type=int, default=0, help="print N random recall misses")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()

    manifest = json.load(open(os.path.join(CITING, "manifest.json"), encoding="utf-8"))
    papers = sorted(p for p, m in manifest.items() if m.get("split") in args.split.split(",")
                    and os.path.exists(os.path.join(CITING, p + ".xml")))
    if args.pmcids:
        papers = [p for p in papers if p in set(args.pmcids.split(","))]
    ann = {p: a for split in args.split.split(",") for p, a in annotated(split).items()}

    out, skipped = {}, Counter()
    for p in papers:
        numbered, gold_refs, gold_cites, gold_author_year = gold_from_xml(p)
        if not gold_cites:
            skipped["no xrefs"] += 1
            continue
        if args.style != "all" and numbered != (args.style == "numbered"):
            skipped["other citation style"] += 1
            continue
        src = os.path.join(args.source, p + ".json") if args.source else os.path.join(MD, p + ".md")
        if os.path.exists(src):
            ex = json.load(open(src, encoding="utf-8")) if args.source else extract(p)
        elif not args.source and os.path.exists(os.path.join(CITING, p + ".pdf")):
            # our PDF step failed (timeout, crash): every citation of the paper is missed
            ex = {"citations": [], "refs": {}, "stats": {"split_method": "extraction failed", "n_refs": 0,
                                                         "n_citations": 0}}
        else:
            skipped["no PDF" if not args.source else "no extraction output"] += 1
            continue
        if not numbered:
            ex = align_refs(ex, gold_refs, gold_author_year)
        r = score_paper(p, ex, gold_refs, gold_cites)
        r["stats"] = ex["stats"]
        r["style"] = "numbered" if numbered else "author-year"
        r["annotated"] = []
        for a in ann.get(p, []):
            # The XML reference with the cited title: all an author-year marker can give (digits
            # in it are years), and the check on a number that is empty or from another version.
            by_title = [n for n, (_, t, _) in gold_refs.items() if t and overlap(a["title"], t) >= 0.8][:1]
            nums = (a["nums"] if numbered else []) + by_title
            cands = [c for c in ex["citations"] if c["ref_number"] in nums]
            top = max(cands, key=lambda c: overlap(a["context"], c["claim"]), default=None)
            best = overlap(a["context"], top["claim"]) if top else 0.0
            right = False
            if top and best >= 0.6:
                ours = ex["refs"].get(str(top["ref_number"])) or {}
                right = overlap(a["title"], ours.get("ref_text") or "") >= 0.5 or \
                    bool(by_title and ours and same_work(gold_refs[by_title[0]], ours))
            r["annotated"].append({**a, "resolved": nums, "found": best >= 0.6, "right_ref": right,
                                   "best": round(best, 2),
                                   "citation": ex["citations"].index(top) if top else None})
        out[p] = r

    def rate(key, flag):
        items = [i for r in out.values() for i in r[key]]
        return sum(i[flag] for i in items), len(items)
    rec, prec, annf = rate("recall", "found"), rate("precision", "ok"), rate("annotated", "found")
    ref_status = Counter(i["status"] for r in out.values() for i in r["refs"])
    paper_recall = sorted(sum(i["found"] for i in r["recall"]) / len(r["recall"]) for r in out.values() if r["recall"])
    print(f"{args.split}: {len(out)} {args.style} papers scored, skipped {dict(skipped)}  ({time.time() - t0:.0f} s)")
    print(f"  XML recall     {rec[0]}/{rec[1]} = {rec[0] / max(rec[1], 1):.3f}   "
          f"papers < 50% recall: {sum(x < 0.5 for x in paper_recall)}, 0%: {sum(x == 0 for x in paper_recall)}")
    print(f"  XML precision  {prec[0]}/{prec[1]} = {prec[0] / max(prec[1], 1):.3f}")
    verifiable = ref_status["ok"] + ref_status["wrong"] + ref_status["missing"]
    print(f"  XML refs       ok {ref_status['ok']}/{verifiable} = {ref_status['ok'] / max(verifiable, 1):.3f}   "
          f"wrong {ref_status['wrong']}  missing {ref_status['missing']}  unverifiable {ref_status['unverifiable']}")
    claims = [c for r in out.values() for c in r["precision"]]
    print(f"  claims > 1000 chars: {sum(len(c['claim']) > 1000 for c in claims)} of {len(claims)}")
    right = rate("annotated", "right_ref")
    print(f"  annotated      found {annf[0]}/{annf[1]} = {annf[0] / max(annf[1], 1):.3f}   "
          f"with the right reference {right[0]}/{right[1]} = {right[0] / max(right[1], 1):.3f}")
    if args.style == "all":
        for style in ("numbered", "author-year"):
            rs = [r for r in out.values() if r["style"] == style]
            f = lambda key, flag: (sum(i[flag] for r in rs for i in r[key]), sum(len(r[key]) for r in rs))
            (rf, rn), (pf, pn), (af, an) = f("recall", "found"), f("precision", "ok"), f("annotated", "found")
            print(f"    {style:<12} {len(rs):>4} papers  recall {rf / max(rn, 1):.3f} ({rn})  "
                  f"precision {pf / max(pn, 1):.3f}  annotated {af}/{an}")

    if args.misses:
        import random
        misses = [(p, i) for p, r in out.items() for i in r["recall"] if not i["found"]]
        random.seed(0)
        for p, i in random.sample(misses, min(args.misses, len(misses))):
            print(f"\n  MISS {p} ref {i['n']} best {i['best']}  ({out[p]['stats']['split_method']}, "
                  f"{out[p]['stats']['n_refs']} refs, {out[p]['stats']['n_citations']} citations)\n    {i['sentence'][:300]}")

    if args.diff:
        prev = json.load(open(args.diff, encoding="utf-8"))
        for key, flag in (("recall", "found"), ("annotated", "found"), ("precision", "ok")):
            ident = (lambda i: (i["n"], i["sentence"])) if key == "recall" else \
                    (lambda i: i["file"]) if key == "annotated" else (lambda i: (i["n"], i["claim"]))
            before = {(p, ident(i)): i[flag] for p, r in prev.items() for i in r[key]}
            after = {(p, ident(i)): i[flag] for p, r in out.items() for i in r[key]}
            gained = [k for k, v in after.items() if v and not before.get(k)]
            lost = [k for k, v in before.items() if v and not after.get(k)]
            print(f"  diff {key:<9}: +{len(gained)} -{len(lost)}"
                  + (f"   e.g. lost {lost[:3]}" if lost else ""))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
