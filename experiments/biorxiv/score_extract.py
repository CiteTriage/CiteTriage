"""Score Phase 1's PDF path on bioRxiv 10k's test split against its hand-made JATS XML (ROADMAP 16).

Input: datasets/biorxiv10k/test2000/<id>/<id>.{pdf,xml} (unzipped from biorxiv-10k-test-2000.zip); with
--split validation, datasets/biorxiv10k/validation2000/ (biorxiv-10k-validation-2000.zip) and output in
jobs/biorxiv_extract_val/ (the held-out read; the fixes were tuned on test).
Two stages, like experiments/citint/extract_citing.py:
  md     PDF -> Markdown (pdf_extract.pdf_to_markdown) and its PageLayout, cached in jobs/biorxiv_extract/md/<id>.md
         and <id>.layout.pkl, one process per paper with a timeout; cached papers are skipped. Delete the .pkl
         files after a change to PageLayout.
  score  from the cache: the PDF path as check_paper.py runs it (extract_from_markdown with the layout join, then
         extract_citations), scored against the XML. In worker processes, a minute or two for 2,000.

Ground truth, per paper:
  references  the XML's <ref> entries in order (mixed-citation text).
  citations   (reference, sentence) from the XML read through our JATS path (pdf_extract.extract_from_jats, then
              citation_extract.extract_citations): prose paragraphs only (links in captions, tables, footnotes left
              out), ranges expanded ("[2-8]", linked by its ends only, gives 2..8). The sentence boundaries are our
              splitter's on both sides, so the score measures what the PDF loses against the XML, not sentence
              splitting.
Matching:
  references  our entry to an XML entry by word overlap (Dice of the word sets >= REF_DICE), greedy one-to-one by
              Dice; never by position alone (a lost entry shifts the numbers).
  citations   strict: our citation's reference is matched to the XML reference of a ground-truth citation and the
              two sentences' content words overlap (Dice >= SENT_DICE); greedy one-to-one. Loose: the same sentence
              match, any reference (the remaining pairs after strict).
  GROBID-style  GROBID's "citation context resolution": per paper and aligned reference, min(our citations to it,
              the XML's bibr links to it); all links counted (captions included, ranges not expanded), as GROBID does.

    python experiments/biorxiv/score_extract.py md    [--ids sample30|all] [--workers 8]
    python experiments/biorxiv/score_extract.py score [--ids sample30|all] [--workers 8] [--examples] [--save NAME]
"""
import argparse, glob, json, os, pickle, random, re, subprocess, sys, time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from statistics import median

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
SPLITS = {"test": ("test2000", "biorxiv_extract"), "validation": ("validation2000", "biorxiv_extract_val")}


def split_paths(split):
    data, out = SPLITS[split]
    out = os.path.join(ROOT, "jobs", out)
    return os.path.join(ROOT, "datasets", "biorxiv10k", data), out, os.path.join(out, "md")


# The split reaches worker processes through the environment (they re-import this module).
DATA, OUT, MD = split_paths(os.environ.get("BIORXIV_SPLIT", "test"))
SAMPLE = os.path.join(ROOT, "experiments", "biorxiv", "sample30.txt")
TIMEOUT_S = 600
REF_DICE = 0.5
SENT_DICE = 0.6
STOP = {"the", "of", "and", "in", "a", "to", "for", "with", "is", "on", "by", "an", "at", "as", "or", "from", "that",
        "et", "al"}
NOT_PROSE = {"fig", "table-wrap", "supplementary-material", "fn", "fn-group", "ack", "ref-list"}


def ids_for(which):
    if which == "sample30":
        return [l.strip() for l in open(SAMPLE, encoding="utf-8") if l.strip() and not l.startswith("#")]
    return sorted(os.listdir(DATA))


# ---------------------------------------------------------------- stage 1

def cache_one(pid):
    import fitz
    from pdf_extract import PageLayout, pdf_to_markdown
    pdf = os.path.join(DATA, pid, pid + ".pdf")
    t0 = time.time()
    md, pages = pdf_to_markdown(pdf)
    t1 = time.time()
    with fitz.open(pdf) as doc:
        layout = PageLayout(doc)
    t2 = time.time()
    base = os.path.join(MD, pid)
    with open(base + ".layout.pkl", "wb") as f:
        pickle.dump(layout, f)
    with open(base + ".time.json", "w") as f:
        json.dump({"pages": pages, "md_s": round(t1 - t0, 2), "layout_s": round(t2 - t1, 2)}, f)
    with open(base + ".md.part", "w", encoding="utf-8") as f:
        f.write(md)
    os.replace(base + ".md.part", base + ".md")


def run_one(pid):
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, __file__, "--one", pid], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return pid, "timeout", time.time() - t0, ""
    if p.returncode != 0:
        return pid, "error", time.time() - t0, (p.stderr.strip().splitlines() or [""])[-1]
    return pid, "ok", time.time() - t0, ""


def cache_all(ids, workers):
    os.makedirs(MD, exist_ok=True)
    todo = [p for p in ids if not os.path.exists(os.path.join(MD, p + ".md"))]
    print(f"{len(ids)} papers, {len(ids) - len(todo)} cached, {len(todo)} to do, {workers} workers", flush=True)
    t0, done, counts = time.time(), 0, Counter()
    errors = {}
    with ThreadPoolExecutor(workers) as pool:
        for fut in as_completed([pool.submit(run_one, p) for p in todo]):
            pid, status, secs, err = fut.result()
            done += 1
            counts[status] += 1
            if status != "ok":
                errors[pid] = {"status": status, "error": err}
                print(f"FAIL {pid} {status} {secs:.0f}s {err}", flush=True)
            if done % 100 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"PROGRESS {done}/{len(todo)} {dict(counts)} {el / 60:.1f} min, "
                      f"eta {el / done * (len(todo) - done) / 60:.1f} min", flush=True)
    if todo:
        prev = json.load(open(os.path.join(MD, "_errors.json"))) if os.path.exists(os.path.join(MD, "_errors.json")) else {}
        prev.update(errors)
        json.dump(prev, open(os.path.join(MD, "_errors.json"), "w"), indent=1)
        print(f"markdown done {dict(counts)} in {(time.time() - t0) / 60:.1f} min wall", flush=True)


# ---------------------------------------------------------------- ground truth

def words(text):
    return {w for w in re.findall(r"[a-z]{2,}|\d{4}", text.lower()) if w not in STOP}


def sent_words(text):
    """Content words of a sentence, markers and numbers out."""
    text = re.sub(r"\[[^\]]*\]", " ", text)
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP}


def dice(a, b):
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def contain(a, b):
    """Share of a's words in b."""
    return len(a & b) / len(a) if a else 0.0


def _prose_xrefs(el, inside, out):
    for child in el:
        if child.tag == "xref" and child.get("ref-type") == "bibr" and not inside:
            out.append("".join(child.itertext()))
        _prose_xrefs(child, inside or child.tag in NOT_PROSE, out)


def ground_truth(pid):
    from pdf_extract import _DOI_IN_TEXT, _clean_doi, extract_from_jats
    from citation_extract import extract_citations
    xml = open(os.path.join(DATA, pid, pid + ".xml"), encoding="utf-8").read()
    root = ET.fromstring(xml)
    refs = list(root.iter("ref"))
    gt_refs = {}
    for n, r in enumerate(refs, 1):
        c = next((c for c in r if c.tag in ("mixed-citation", "element-citation", "citation")), r)
        text = " ".join(" ".join(c.itertext()).split())
        dois = {_clean_doi(p.text.strip()) for p in c.iter("pub-id") if p.get("pub-id-type") == "doi" and p.text}
        dois |= {_clean_doi(d) for d in _DOI_IN_TEXT.findall(text)}
        gt_refs[n] = {"text": text, "doi": sorted(dois)[0] if dois else None}
    number = {r.get("id"): n for n, r in enumerate(refs, 1)}
    body = root.find(".//body")
    prose = []
    if body is not None:
        _prose_xrefs(body, False, prose)
    links = Counter()   # GROBID counts every bibr link in the document (//xref[@ref-type="bibr"]/@rid)
    for x in root.iter("xref"):
        if x.get("ref-type") == "bibr":
            links.update(number[rid] for rid in x.get("rid", "").split() if rid in number)
    author_year = bool(prose) and sum(bool(re.search(r"[A-Za-z]{2}", t)) for t in prose) > 0.5 * len(prose)
    paper = extract_from_jats(xml)
    cits, _ = extract_citations(paper.body, paper.references_raw)
    return {"refs": gt_refs, "cits": [(c.ref_number, c.claim) for c in cits], "links": links,
            "n_prose_links": len(prose), "author_year": author_year}


# ---------------------------------------------------------------- our side and matching

def ours(pid):
    from pdf_extract import extract_from_markdown
    from citation_extract import extract_citations
    md = open(os.path.join(MD, pid + ".md"), encoding="utf-8").read()
    with open(os.path.join(MD, pid + ".layout.pkl"), "rb") as f:
        layout = pickle.load(f)
    pages = json.load(open(os.path.join(MD, pid + ".time.json")))["pages"]
    paper = extract_from_markdown(md, pages, layout)
    cits, refs = extract_citations(paper.body, paper.references_raw)
    return paper, cits, refs, md


def greedy(pairs):
    """pairs: (score, a, b); one-to-one, highest first."""
    used_a, used_b, out = set(), set(), {}
    for s, a, b in sorted(pairs, key=lambda p: -p[0]):
        if a not in used_a and b not in used_b:
            used_a.add(a), used_b.add(b)
            out[a] = (b, s)
    return out


def heading_form(md):
    """The reference heading as printed, when our split found none: lines naming references, normalised."""
    forms = []
    for line in md.split("\n"):
        s = line.strip()
        if len(s) < 50 and re.search(r"(?i)\b(references?|bibliography|literature cited|works cited)\b", s):
            forms.append(re.sub(r"\d+", "9", re.sub(r"(?i)references?|bibliography|literature cited|works cited",
                                                    "REF", s)))
    return forms


def score_paper(pid):
    gt = ground_truth(pid)
    paper, cits, refs, md = ours(pid)
    gw = {n: words(r["text"]) for n, r in gt["refs"].items()}
    ow = {n: words(r.ref_text or "") for n, r in refs.items()}
    pairs = [(dice(o, g) + (0.001 if on == gn else 0), on, gn)
             for on, o in ow.items() for gn, g in gw.items()]
    rmap = {on: gn for on, (gn, s) in greedy([p for p in pairs if p[0] >= REF_DICE]).items()}
    matched_g = set(rmap.values())
    # unmatched causes
    ref_causes = Counter()
    merged_ours = set()
    for on, o in ow.items():
        if on in rmap:
            continue
        held = [gn for gn, g in gw.items() if contain(g, o) >= 0.7]
        if len(held) >= 2:
            ref_causes["ours: several XML entries in one"] += 1
            merged_ours.add(on)
        elif held:
            ref_causes["ours: holds one XML entry, too long (taken by another or text)"] += 1
        elif max((contain(o, g) for g in gw.values()), default=0) >= 0.7:
            ref_causes["ours: part of one XML entry (split)"] += 1
        else:
            ref_causes["ours: matches no XML entry"] += 1
    for gn, g in gw.items():
        if gn in matched_g:
            continue
        if not refs:
            ref_causes["xml: no reference list found"] += 1
        elif any(contain(g, ow[on]) >= 0.7 for on in merged_ours):
            ref_causes["xml: merged into another entry"] += 1
        elif sum(contain(g, o) >= 0.3 for o in ow.values()) >= 2:
            ref_causes["xml: split over entries"] += 1
        elif max((contain(g, o) for o in ow.values()), default=0) >= 0.5:
            ref_causes["xml: partly in an entry"] += 1
        else:
            ref_causes["xml: missing"] += 1
    doi_gt = sum(1 for r in gt["refs"].values() if r["doi"])
    doi_ok = sum(1 for on, gn in rmap.items() if gt["refs"][gn]["doi"] and refs[on].doi
                 and refs[on].doi.lower() == gt["refs"][gn]["doi"])

    # citations
    G = [(n, s, sent_words(s)) for n, s in gt["cits"]]
    O = [(c.ref_number, c.claim, sent_words(c.claim)) for c in cits]
    by_ref = defaultdict(list)
    for gi, (n, _, w) in enumerate(G):
        by_ref[n].append(gi)
    strict_pairs = []
    for oi, (on, _, w) in enumerate(O):
        gn = rmap.get(on)
        for gi in by_ref.get(gn, []):
            d = dice(w, G[gi][2])
            if d >= SENT_DICE:
                strict_pairs.append((d, oi, gi))
    strict = greedy(strict_pairs)
    used_g = {gi for gi, _ in strict.values()}
    rest_pairs = []
    for oi, (on, _, w) in enumerate(O):
        if oi in strict:
            continue
        for gi, (gn, _, gw2) in enumerate(G):
            if gi not in used_g:
                d = dice(w, gw2)
                if d >= SENT_DICE:
                    rest_pairs.append((d, oi, gi))
    loose_extra = greedy(rest_pairs)
    used_g_loose = used_g | {gi for gi, _ in loose_extra.values()}
    # citation loss causes (ground truth not strictly matched)
    cit_causes = Counter()
    our_by_gref = defaultdict(list)
    for oi, (on, _, w) in enumerate(O):
        if on in rmap:
            our_by_gref[rmap[on]].append(w)
    from citation_extract import _paragraphs
    paras = [sent_words(p) for p in _paragraphs(paper.body)]
    for gi, (gn, s, w) in enumerate(G):
        if gi in used_g:
            continue
        if not refs:
            cit_causes["no reference list found"] += 1
        elif gi in used_g_loose:
            cit_causes["sentence found, other reference" + (" (ref not matched)" if gn not in matched_g else "")] += 1
        elif gn not in matched_g:
            cit_causes["reference not matched, sentence not found"] += 1
        elif max((dice(w, x) for x in our_by_gref[gn]), default=0) >= 0.3:
            cit_causes["right reference, sentence text differs"] += 1
        elif any(contain(w, p) >= 0.8 for p in paras):
            cit_causes["sentence in our body, citation not extracted"] += 1
        else:
            cit_causes["sentence not in our body"] += 1
    fp_causes = Counter()
    for oi, (on, _, w) in enumerate(O):
        if oi in strict:
            continue
        if oi in loose_extra:
            fp_causes["sentence matched, other reference"] += 1
        elif on not in rmap:
            fp_causes["our reference not matched"] += 1
        else:
            fp_causes["sentence not in ground truth"] += 1
    # GROBID-style count
    pred = Counter(rmap[on] for on, _, _ in O if on in rmap)
    grobid_correct = sum(min(c, gt["links"].get(gn, 0)) for gn, c in pred.items())
    ex = {"ref_match": [], "ref_unmatched": [], "cit_match": [], "cit_unmatched": [], "cit_fp": []}
    for oi, (on, c, _) in enumerate(O):
        if oi not in strict and oi not in loose_extra and on in rmap:
            ex["cit_fp"].append((on, c))
    for on, gn in list(rmap.items()):
        ex["ref_match"].append((on, gn, refs[on].ref_text, gt["refs"][gn]["text"]))
    for gn, r in gt["refs"].items():
        if gn not in matched_g:
            best = max(ow, key=lambda on: dice(ow[on], gw[gn]), default=None)
            ex["ref_unmatched"].append((gn, r["text"], best, refs[best].ref_text if best else None))
    for oi, (gi, d) in strict.items():
        ex["cit_match"].append((O[oi][0], G[gi][0], O[oi][1], G[gi][1]))
    for gi, (gn, s, _) in enumerate(G):
        if gi not in used_g:
            ex["cit_unmatched"].append((gn, s))
    return {
        "id": pid, "author_year": gt["author_year"], "split": paper.split_method,
        "no_list": not refs, "heading_forms": heading_form(md) if not refs else [],
        "gt_refs": len(gw), "our_refs": len(ow), "ref_tp": len(rmap), "ref_causes": dict(ref_causes),
        "doi_gt": doi_gt, "doi_ok": doi_ok,
        "gt_cits": len(G), "our_cits": len(O), "cit_strict": len(strict), "cit_loose": len(strict) + len(loose_extra),
        "cit_causes": dict(cit_causes), "fp_causes": dict(fp_causes),
        "gt_links": sum(gt["links"].values()), "n_prose_links": gt["n_prose_links"], "grobid_correct": grobid_correct,
        "examples": ex,
    }


def safe_score(pid):
    try:
        return score_paper(pid)
    except Exception as e:  # one paper's fault should not stop 2,000
        return {"id": pid, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- report

def prf(tp, gold, pred):
    p = tp / pred if pred else 0.0
    r = tp / gold if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def fmt(tp, gold, pred):
    p, r, f = prf(tp, gold, pred)
    return f"P {100 * p:5.1f}  R {100 * r:5.1f}  F1 {100 * f:5.1f}  (tp {tp}, gold {gold}, ours {pred})"


def med_f1(rows, tp, gold, pred):
    return 100 * median(prf(r[tp], r[gold], r[pred])[2] for r in rows) if rows else 0.0


def report(rows):
    ok = [r for r in rows if "error" not in r]
    print(f"\n{len(ok)} papers scored, {len(rows) - len(ok)} errors")
    for r in rows:
        if "error" in r:
            print(f"  ERROR {r['id']}: {r['error'][:150]}")
    groups = [("all", ok), ("numbered", [r for r in ok if not r["author_year"]]),
              ("author-year", [r for r in ok if r["author_year"]])]
    for name, rs in groups:
        if not rs:
            continue
        S = lambda k: sum(r[k] for r in rs)
        print(f"\n== {name}: {len(rs)} papers, no reference list found on {sum(r['no_list'] for r in rs)}")
        print(f"  references        {fmt(S('ref_tp'), S('gt_refs'), S('our_refs'))}  median F1 "
              f"{med_f1(rs, 'ref_tp', 'gt_refs', 'our_refs'):.1f}")
        print(f"  citations strict  {fmt(S('cit_strict'), S('gt_cits'), S('our_cits'))}  median F1 "
              f"{med_f1(rs, 'cit_strict', 'gt_cits', 'our_cits'):.1f}")
        print(f"  citations loose   {fmt(S('cit_loose'), S('gt_cits'), S('our_cits'))}  median F1 "
              f"{med_f1(rs, 'cit_loose', 'gt_cits', 'our_cits'):.1f}")
        print(f"  GROBID-style      {fmt(S('grobid_correct'), S('gt_links'), S('our_cits'))}  median F1 "
              f"{med_f1(rs, 'grobid_correct', 'gt_links', 'our_cits'):.1f}")
        print(f"  DOIs: {S('doi_ok')} of {S('doi_gt')} XML DOIs on a matched entry with the same DOI")
    S = lambda k: sum(r[k] for r in ok)
    print(f"\nground truth: {S('gt_refs')} refs, {S('gt_cits')} (ref, sentence) citations through the JATS path, "
          f"{S('n_prose_links')} prose bibr links, {S('gt_links')} bibr links in all")
    for key, title in (("ref_causes", "reference losses"), ("cit_causes", "citations missed (ground truth, strict)"),
                       ("fp_causes", "our citations not strictly matched")):
        c = Counter()
        for r in ok:
            c.update(r[key])
        print(f"\n{title}:")
        for k, v in c.most_common():
            print(f"  {v:7d}  {k}")
    nolist = [r for r in ok if r["no_list"]]
    forms = Counter(f for r in nolist for f in set(r["heading_forms"]))
    print(f"\nno reference list: {len(nolist)} papers (split {dict(Counter(r['split'] for r in nolist))}); "
          f"{sum(r['gt_cits'] for r in nolist)} gt citations; heading forms (papers):")
    for k, v in forms.most_common(15):
        print(f"  {v:5d}  {k!r}")
    print(f"  {sum(not r['heading_forms'] for r in nolist)} with no line naming references")
    worst = sorted(ok, key=lambda r: prf(r["cit_strict"], r["gt_cits"], r["our_cits"])[2])[:8]
    print("\nlowest citation F1: " + ", ".join(
        f"{r['id']} {100 * prf(r['cit_strict'], r['gt_cits'], r['our_cits'])[2]:.0f}" for r in worst))


def examples(rows, k=5, seed=1, keys=None):
    rnd = random.Random(seed)
    ok = [r for r in rows if "error" not in r]
    cut = lambda s: (s or "")[:110].replace("\n", " ")
    for key in ("ref_match", "ref_unmatched", "cit_match", "cit_unmatched", "cit_fp"):
        if keys and key not in keys:
            continue
        pool = [(r["id"], e) for r in ok for e in r["examples"][key]]
        print(f"\n-- {key} ({len(pool)}), {k} at random")
        for pid, e in rnd.sample(pool, min(k, len(pool))):
            if key == "ref_match":
                print(f"  {pid} ours[{e[0]}] xml[{e[1]}]\n    O: {cut(e[2])}\n    X: {cut(e[3])}")
            elif key == "ref_unmatched":
                print(f"  {pid} xml[{e[0]}] {cut(e[1])}\n    best ours[{e[2]}]: {cut(e[3])}")
            elif key == "cit_match":
                print(f"  {pid} ours[{e[0]}] xml[{e[1]}]\n    O: {cut(e[2])}\n    X: {cut(e[3])}")
            else:
                print(f"  {pid} {'ours' if key == 'cit_fp' else 'xml'}[{e[0]}] {cut(e[1])}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", choices=["md", "score"], default="score")
    ap.add_argument("--ids", default="sample30")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--save", help="write per-paper results to OUT/NAME.json")
    ap.add_argument("--split", choices=sorted(SPLITS), default=os.environ.get("BIORXIV_SPLIT", "test"))
    ap.add_argument("--one")
    args = ap.parse_args()
    global DATA, OUT, MD
    os.environ["BIORXIV_SPLIT"] = args.split
    DATA, OUT, MD = split_paths(args.split)
    if args.one:
        cache_one(args.one)
        return
    ids = ids_for(args.ids)
    if args.stage == "md":
        cache_all(ids, args.workers)
        times = [json.load(open(os.path.join(MD, p + ".time.json"))) for p in ids
                 if os.path.exists(os.path.join(MD, p + ".time.json"))]
        if times:
            print(f"in-process time: Markdown {sum(t['md_s'] for t in times) / 60:.1f} min, layout "
                  f"{sum(t['layout_s'] for t in times) / 60:.1f} min CPU over {len(times)} papers; per paper median "
                  f"{median(t['md_s'] + t['layout_s'] for t in times):.1f} s, max "
                  f"{max(t['md_s'] + t['layout_s'] for t in times):.0f} s")
        return
    have = [p for p in ids if os.path.exists(os.path.join(MD, p + ".layout.pkl"))]
    print(f"scoring {len(have)} of {len(ids)} papers (the rest have no cached Markdown)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(safe_score, have, chunksize=4))
    print(f"scored in {time.time() - t0:.0f} s")
    report(rows)
    if args.examples:
        examples(rows)
    if args.save:
        for r in rows:
            r.pop("examples", None)
        json.dump(rows, open(os.path.join(OUT, args.save + ".json"), "w", encoding="utf-8"), indent=0)


if __name__ == "__main__":
    main()
