"""Run Phase 1 (pdf_extract + citation_extract) over the Citation-Integrity citing PDFs.

Input: datasets/citint_citing/PMC….pdf (from fetch_citing.py).
Two stages:
  1. PDF → markdown (pymupdf4llm, the slow part), cached in extract/md/PMC….md. Each paper runs
     in its own process with a timeout, so a crash or hang in pymupdf costs one paper.
     Papers already cached are skipped.
  2. markdown → extract/PMC….json: the out_citations.json shape plus "stats" (pages,
     split_method, body/refs chars). In-process, a few seconds for all papers; always redone,
     so a change to pdf_extract's split or citation_extract only needs this stage.

    python experiments/citint/extract_citing.py [--workers 6] [--limit N] [--pmcids PMC1,PMC2]
    python experiments/citint/extract_citing.py --extract-only
"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
CITING = os.path.join(ROOT, "datasets", "citint_citing")
OUT = os.path.join(CITING, "extract")
MD = os.path.join(OUT, "md")
TIMEOUT_S = 600
MAX_CONSECUTIVE_FAILS = 10


def cache_markdown(pmcid):
    from pdf_extract import pdf_to_markdown
    md, pages = pdf_to_markdown(os.path.join(CITING, pmcid + ".pdf"))
    path = os.path.join(MD, pmcid + ".md")
    with open(path + ".part", "w", encoding="utf-8") as f:
        f.write(md)
    os.replace(path + ".part", path)


def load_markdown(pmcid):
    """(markdown, page count, PageLayout): the cached markdown and what extract_from_markdown needs to join its breaks."""
    import fitz
    from pdf_extract import PageLayout
    with open(os.path.join(MD, pmcid + ".md"), encoding="utf-8") as f:
        md = f.read()
    with fitz.open(os.path.join(CITING, pmcid + ".pdf")) as doc:
        return md, len(doc), PageLayout(doc)


def extract(pmcid):
    """Phase 1 from the cached markdown → the extract/PMC….json dict (not written)."""
    from pdf_extract import extract_from_markdown
    from citation_extract import extract_citations
    paper = extract_from_markdown(*load_markdown(pmcid))
    citations, refs = extract_citations(paper.body, paper.references_raw)
    return {
        "pmcid": pmcid,
        "stats": {"pages": paper.page_count, "split_method": paper.split_method,
                  "body_chars": len(paper.body), "refs_chars": len(paper.references_raw),
                  "n_refs": len(refs), "n_citations": len(citations)},
        "refs": {str(n): {"doi": r.doi, "url": r.url, "ref_text": r.ref_text} for n, r in sorted(refs.items())},
        "citations": [{"ref_number": c.ref_number, "claim": c.claim, **({"marker": c.marker} if c.marker else {})}
                      for c in citations],
    }


def run(pmcid):
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, __file__, "--one", pmcid], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return pmcid, "timeout", time.time() - t0, ""
    if p.returncode != 0:
        return pmcid, "error", time.time() - t0, p.stderr.strip().splitlines()[-1:] or [""]
    return pmcid, "ok", time.time() - t0, ""


def cache_all(pdfs, workers):
    todo = [p for p in pdfs if not os.path.exists(os.path.join(MD, p + ".md"))]
    print(f"{len(pdfs)} PDFs, {len(pdfs) - len(todo)} markdown cached, {len(todo)} to do", flush=True)
    t0, done, counts, fails, slow = time.time(), 0, {}, 0, 0
    errors = {}
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(run, p) for p in todo]
        for fut in as_completed(futs):
            pmcid, status, secs, err = fut.result()
            done += 1
            counts[status] = counts.get(status, 0) + 1
            if status != "ok":
                fails += 1
                errors[pmcid] = {"status": status, "error": err}
                print(f"FAIL {pmcid} {status} {secs:.0f}s {err}", flush=True)
            else:
                fails = 0
                if secs > 120:
                    slow += 1
                    print(f"SLOW {pmcid} {secs:.0f}s", flush=True)
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"PROGRESS {done}/{len(todo)} {counts} slow>120s {slow} {el/60:.1f} min, "
                      f"eta {el / done * (len(todo) - done) / 60:.1f} min", flush=True)
            if fails >= MAX_CONSECUTIVE_FAILS:
                print(f"ABORT: {fails} failures in a row", flush=True)
                pool.shutdown(cancel_futures=True)
                break
    if todo:
        with open(os.path.join(MD, "_errors.json"), "w") as f:
            json.dump(errors, f, indent=1)
        print(f"markdown DONE {counts} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--pmcids", help="comma-separated subset")
    ap.add_argument("--extract-only", action="store_true", help="skip stage 1")
    ap.add_argument("--one")
    args = ap.parse_args()
    if args.one:
        cache_markdown(args.one)
        return
    os.makedirs(MD, exist_ok=True)
    pdfs = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(CITING, "PMC*.pdf")))
    if args.pmcids:
        pdfs = [p for p in pdfs if p in set(args.pmcids.split(","))]
    pdfs = pdfs[: args.limit]
    if not args.extract_only:
        cache_all(pdfs, args.workers)

    t0, n = time.time(), 0
    for p in pdfs:
        if not os.path.exists(os.path.join(MD, p + ".md")):
            continue
        out = extract(p)
        with open(os.path.join(OUT, p + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        n += 1
    print(f"extracted {n} papers from markdown in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
