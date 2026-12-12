"""
fetch_full_text.py — Fetch open-access full text for a reference (deterministic only).

verify_citations.py fetches it for every citation with an abstract and retrieves the passages
closest to the claim from it (verdict.py). Sources in turn: PMC's XML by PMCID, Unpaywall, OpenAlex OA URL.
S2 openAccessPdf is left out (see the loop).
The LLM agent fallback was removed 2026-10-29.

Usage (standalone testing):
    python fetch_full_text.py out_citations.json --ref 7
    python fetch_full_text.py out_citations.json --ref 7 --job jobs/job_xxx
"""

import fitz  # pymupdf
import json
import hashlib
import os
import re
import unicodedata
import sys
import argparse
import requests
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import sources
# The guard on error pages from fetch_papers; the import also handles the sys.stdout UTF-8 wrapper as a side effect.
from fetch_papers import _is_error_page

# Papers someone got by hand (a reader, an agent): library/<doi>.pdf, .txt or .md, the DOI lowercased with every character
# outside a-z 0-9 . ( ) - turned into "_" (10.1016/j.cell.2020.01.001 -> 10.1016_j.cell.2020.01.001.pdf). Looked at first,
# before any request, by every run.
LIBRARY = Path(os.environ.get("CITECHECK_LIBRARY") or Path(__file__).resolve().parent / "library")   # another folder for experiments


def library_name(doi: Optional[str], ref_text: Optional[str] = None) -> Optional[str]:
    """The library/ file name (no extension) for a reference: its DOI, lowercased, each character outside a-z 0-9 . ( ) -
    as _; without a DOI, "ref-" and a hash of its entry as printed (a reference the fetch did not identify can still
    take a PDF, checked on its printed title). None with neither."""
    if doi:
        return re.sub(r"[^a-z0-9.()-]", "_", doi.lower())
    if ref_text and ref_text.strip():
        return "ref-" + hashlib.sha1(" ".join(ref_text.lower().split()).encode("utf-8")).hexdigest()[:10]
    return None


def library_files(doi: Optional[str], ref_text: Optional[str] = None) -> list:
    """The library files saved for a reference (library_name), PDF first."""
    name = library_name(doi, ref_text)
    return [p for p in (LIBRARY / (name + ext) for ext in (".pdf", ".txt", ".md")) if p.exists()] if name else []


_STOP = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with", "without"}


def _pairs(text: str) -> list:
    """Consecutive content-word pairs: ligatures unfolded (NFKC), words broken at a line end rejoined, stopwords out."""
    words = [w for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", re.sub(r"-\s*\n\s*", "", text)).lower())
             if w not in _STOP]
    return list(zip(words, words[1:]))


def is_the_reference(head: str, doi: str, titles: list) -> bool:
    """Whether a file's first pages (`head`) are the reference's: its DOI there, or 60% of one of its titles' word pairs
    (spelling variants, a preprint's subtitle). Not the DOI anywhere: a citing paper prints it in its own reference list
    (an upload of the citing paper itself as reference [64]'s PDF, alpha 2026-11-09). A title under 3 pairs cannot pass."""
    if doi and doi.lower() in re.sub(r"\s+", "", head.lower()):
        return True
    have = set(_pairs(head))
    for t in titles:
        want = set(_pairs(t or ""))
        if len(want) >= 3 and len(want & have) / len(want) >= 0.6:
            return True
    return False


def attached_pdf_refusal(data: bytes, doi: str, titles: list) -> Optional[str]:
    """Why a PDF attached on the web page for a reference would not be read by the next run, or None: _library_text's
    test on the bytes before they are saved. "no_text" (not a readable PDF, or a scan: 500 characters or fewer),
    "not_the_reference" (is_the_reference on its first two pages)."""
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            pages = [page.get_text() for page in doc]
    except Exception:
        return "no_text"
    if len("".join(pages).strip()) <= 500:
        return "no_text"
    if any(titles) and not is_the_reference("".join(pages[:2]), doi, titles):
        return "not_the_reference"
    return None


def abstract_share(text: str, abstract: str) -> float:
    """Share of an abstract's word pairs found in a text (a paper's text holds most of its own abstract); -1 for an
    abstract too short to tell (under 10 pairs)."""
    want = set(_pairs(abstract or ""))
    return len(want & set(_pairs(text))) / len(want) if len(want) >= 10 else -1


_BOT_PAGE_RE = re.compile(r"making sure you(?:'|&#39;|’)re not a bot|anubis|are you a robot|verify you are human|"
                          r"enable javascript and cookies|just a moment\.\.\.|outdated browser", re.I)
_SUPPLEMENT_RE = re.compile(r"^\W*(?:supplementa(?:l|ry)\b|electronic supplementary|online supplement)", re.I)


_CORRECTION_RE = re.compile(r"^\W*(?:open\s+)?(?:erratum|corrigendum|correction)\b|\bauthor correction:", re.I)
_LANDING_RE = re.compile(r"skip to main|toggle navigation", re.I)
SHORT_COPY_MAX_CHARS = 5_000  # "shorter than the abstract" only for short copies: a 14,566-char letter has an
# 18,369-char indexed abstract (Baricitinib, held-out check 2026-11-09); the refused ones were 364 to 4,839 chars
LANDING_MAX_CHARS = 15_000  # a repository's record page holds the abstract; real HTML papers this short are letters


def not_the_paper(text: str, doi: str = None, title: str = None, abstract: str = None, by_pmcid: bool = False) -> Optional[str]:
    """Why a fetched copy is not the reference's text, or None. QC 2026-11-09 (124 papers, 4,309 fetched full texts):
    bot-check and outdated-browser pages, a JPEG and an unreadable font encoding read as text, supplements, an ethics
    policy for a JAMA paper, correction notices, repository record pages (Zenodo, DSpace, university portals: the
    abstract and navigation, under 15,000 chars), and Europe PMC records whose body is only the supplement note (Trials
    protocol letters: the article is its long abstract). A copy shorter than the abstract adds nothing. A bot-page
    signal or odd glyphs do not reject a copy that holds the abstract (30% or more of its word pairs). The identity test needs both:
    neither the DOI nor the title on the first pages, and under a tenth of the abstract (an HTML copy often starts after
    the title; right papers there hold 15% or more of their abstract, wrong ones 7% or less); not for a copy got by
    PMCID (`by_pmcid`), whose XML drops the title and may hold little of a short abstract (Nextstrain, 8%)."""
    head = text[:3000]
    share = abstract_share(text, abstract)
    if share < 0.3 and (_is_error_page(head) or _BOT_PAGE_RE.search(head[:1500])):
        return "an error or bot-check page"
    if share < 0.3 and head and sum(not (c.isprintable() or c.isspace()) or c == "�" for c in head) > 0.05 * len(head):
        return "not text"
    if _SUPPLEMENT_RE.search(head):
        return "supplementary material"
    if _CORRECTION_RE.search(head[:300]) and not _CORRECTION_RE.search(title or ""):
        return "a correction notice"
    if _LANDING_RE.search(head[:400]) and len(text) < LANDING_MAX_CHARS:
        return "a landing page"
    if abstract and len(text) < min(len(abstract), SHORT_COPY_MAX_CHARS):
        return "shorter than the abstract"
    if not by_pmcid and title and 0 <= share < 0.1 and not is_the_reference(text[:6000], doi, [title]):
        return "neither its title nor its abstract"
    return None


def _library_text(doi: Optional[str], titles: list = (), ref_text: Optional[str] = None) -> tuple:
    """(text, rejected) for the library file of a DOI: the text if it is the reference (is_the_reference on its first two
    pages, or its first 6,000 characters), else rejected = {file, size} of the file that is not. (None, None) if there
    is no file or it holds no text. Without any title only the DOI can confirm it; with neither, it is taken."""
    rejected = None
    for path in library_files(doi, ref_text):
        try:
            if path.suffix == ".pdf":
                with fitz.open(path) as doc:
                    pages = [page.get_text() for page in doc]
                text, head = "".join(pages), "".join(pages[:2])
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
                head = text[:6000]
        except Exception:
            continue
        if len(text.strip()) <= 500:
            continue
        if any(titles) and not is_the_reference(head, doi, titles):
            print(f"      [ft] library file {path.name} does not look like {doi or titles[0] or path.stem} (no DOI or title on its first pages): not used")
            rejected = rejected or {"file": path.name, "size": path.stat().st_size}
            continue
        return text.strip()[:sources.FULLTEXT_CHAR_LIMIT], None
    return None, rejected


# Commercial publishers that block scripts: 562 requests to 74 such hosts in a 50-paper run answered 403, and the HTTP
# cache holds no successful response from any of these (2026-11-03, ROADMAP "Whole-paper labelled set"). Their free
# copies go to the report as links for a reader instead of being requested. Institutional repositories stay.
NO_SCRIPT_HOSTS = ("cell.com", "wiley.com", "academic.oup.com", "sciencedirect.com", "tandfonline.com", "jbc.org",
                   "pnas.org", "jamanetwork.com")


def _no_script_host(url: str) -> bool:
    host = urlsplit(url).netloc.lower()
    return any(host == h or host.endswith("." + h) for h in NO_SCRIPT_HOSTS)

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def fetch_pdf_text(url: str) -> str:
    """
    Download a URL and return extracted text.
    Handles PDF (via pymupdf) and HTML (strips tags).
    Returns an error string on failure.
    """
    try:
        resp = requests.get(
            url,
            timeout=30,
            headers={"User-Agent": "Mozilla/5.0 (compatible; semanticcite-stack/1.0)"},
            allow_redirects=True,
        )
        if resp.status_code >= 400:
            return f"Error: HTTP {resp.status_code}"
        content_type = resp.headers.get("content-type", "").lower()

        if "pdf" in content_type or url.lower().endswith(".pdf") or resp.text.startswith("%PDF-"):
            try:
                doc = fitz.open(stream=resp.content, filetype="pdf")
                text = ""
                for page in doc:
                    text += page.get_text()
                    if len(text) >= sources.FULLTEXT_CHAR_LIMIT:
                        break
                doc.close()
                return text[:sources.FULLTEXT_CHAR_LIMIT].strip() or "Error: PDF contained no extractable text"
            except Exception as e:
                return f"Error extracting PDF: {e}"

        # HTML fallback
        text = resp.text
        text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:sources.FULLTEXT_CHAR_LIMIT]
    except Exception as e:
        return f"Error fetching URL: {e}"


def fetch_page(url: str, ref_number: int) -> dict:
    """The page or PDF a grey-literature reference links to, as text for retrieval. Failed
    fetches, error pages and bare site addresses (a landing page, not the cited document) are
    not_found."""
    text = fetch_pdf_text(url) if urlsplit(url).path.strip("/") else "Error: site root"
    if text.startswith("Error") or _is_error_page(text):
        return {"status": "not_found", "ref_number": ref_number, "reason": text[:200]}
    return {"status": "found", "content_type": "webpage", "text": text, "source": "webpage",
            "path": "deterministic", "ref_number": ref_number}


def _pmcid(doi: str) -> tuple:
    """(PMCID or None, definitive) for a DOI: PubMed's record, else Europe PMC's. definitive=False when the lookup
    failed (uncertain, not proven absent). A paper OpenAlex holds (its work in hand from the index lookups, at no cost)
    and names neither a PMID nor a PMCID for is not looked up in Europe PMC: in the 30 cold bioRxiv runs of 2026-11-26,
    Europe PMC gave none of 87 such references a PMCID, and the lookup waited for the bulk search (up to 30 s) or its
    own (10 s timeouts) in the full-text step."""
    pm = sources.pubmed_record(doi)   # a paper in PubMed: its PMC link, and Europe PMC is not asked
    if pm:
        return pm.get("pmcid"), True
    ids = (sources._oa_works.get(doi.lower()) or {}).get("ids")
    if ids and not ids.get("pmid") and not ids.get("pmcid"):
        return None, True
    try:
        return (sources.europepmc_record(doi) or {}).get("pmcid"), True
    except Exception:
        return None, False


def _europepmc_fulltext(doi: str) -> tuple:
    """Full text by DOI through its PMCID (_pmcid), from PMC's bucket (sources.pmc_fulltext_xml).

    Returns (text_or_none, is_definitive_miss).
    is_definitive_miss=True means this DOI has no PMCID — a
    network error leaves it False (uncertain, not proven absent).
    """
    pmcid, definitive = _pmcid(doi)
    if not pmcid:
        return None, definitive
    return sources.pmc_fulltext_xml(pmcid), False


def _pmc_reading_copy(doi: str, ref_number: int) -> Optional[dict]:
    """A paper in PMC that none of the sources gives as text: free to read on its PMC page, but neither PMC's bucket,
    Europe PMC nor NCBI's E-utilities serves it ("The publisher of this article does not allow downloading of the full
    text in XML form", as for the COVID-19 collection). The page is not scraped (NCBI's terms bar automated retrieval
    from the PMC website); its link goes into the result for the report, so a reader can open it. None otherwise."""
    pmcid, _ = _pmcid(doi)
    if not pmcid:
        return None
    return {"status": "not_found", "reason": "pmc_no_machine_copy", "ref_number": ref_number,
            "pmc_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"}


# ---------------------------------------------------------------------------
# Deterministic path
# ---------------------------------------------------------------------------

def _oa_copy_text(url: str) -> str:
    """Text of an open-access copy: a PMC page through the XML (the page itself scrapes as navigation), else the PDF."""
    pmc = sources.PMC_URL_RE.search(url)
    return (sources.pmc_fulltext_xml("PMC" + pmc.group(1)) or "Error: no PMC XML") if pmc else fetch_pdf_text(url)


def fetch_fulltext_deterministic(ref_entry: dict) -> Optional[dict]:
    """
    Try to fetch full text without LLM. Returns a result dict on success, None on failure.

    When a DOI is available, Europe PMC, Unpaywall and OpenAlex are tried in turn.
    """
    doi = ref_entry.get("doi")
    ref_text = ref_entry.get("ref_text")
    ref_number = ref_entry["ref_number"]
    pmc_miss = None
    links = []  # free copies a reader can open (Unpaywall), kept on a result with no text
    refused = []  # copies fetched but not the paper's text (not_the_paper), kept on the result

    def _the_paper(text: str, source: str, url: str = None, by_pmcid: bool = False) -> bool:
        why = not_the_paper(text, doi, ref_entry.get("title"), ref_entry.get("abstract"), by_pmcid)
        if why:
            print(f"      [det] {source} copy {url or ''} is {why}: not used")
            refused.append({"source": source, **({"url": url} if url else {}), "why": why})
        return not why

    if (doi or ref_text) and not ref_entry.get("library_checked"):
        from fetch_papers import _extract_title_from_ref
        text, rejected = _library_text(doi, [ref_entry.get("title"), _extract_title_from_ref(ref_text or "")], ref_text)
        if text:
            return {"status": "found", "content_type": "full_text", "doi": doi, "title": None, "text": text,
                    "source": "library", "path": "deterministic", "ref_number": ref_number}
        if rejected:   # the rest of the chain still runs; the report names the file that was not used
            result = fetch_fulltext_deterministic({**ref_entry, "library_checked": True})
            return {**(result or {"status": "not_found", "ref_number": ref_number}), "library_rejected": rejected}
    if doi:
        _epmc_definitive_miss = False
        _unpaywall_definitive_miss = False
        _unpaywall_short_fetch = False

        def _try_epmc() -> Optional[dict]:
            nonlocal _epmc_definitive_miss
            print(f"      [det] europepmc({doi!r})")
            text, definitive = _europepmc_fulltext(doi)
            if definitive:
                _epmc_definitive_miss = True
            if text and _the_paper(text, "europepmc", by_pmcid=True):
                return {"source": "europepmc", "text": text, "title": None}
            return None

        def _try_unpaywall() -> Optional[dict]:
            nonlocal _unpaywall_definitive_miss, _unpaywall_short_fetch
            print(f"      [det] unpaywall({doi!r})")
            oa_urls, definitive, pages = sources.unpaywall(doi)
            links.extend(p for p in pages if p not in links)
            if definitive:
                _unpaywall_definitive_miss = True
            for oa_url in oa_urls:
                if _no_script_host(oa_url):
                    continue  # a link for the reader, not a request
                print(f"      [det] fetch_pdf({oa_url!r:.70})")
                text = _oa_copy_text(oa_url)
                if not text.startswith("Error") and len(text) > 500:
                    if _the_paper(text, "unpaywall", oa_url, by_pmcid=bool(sources.PMC_URL_RE.search(oa_url))):
                        return {"source": "unpaywall", "text": text, "title": None}
                    continue
                if not text.startswith("Error"):
                    _unpaywall_short_fetch = True  # URL fetched but paywalled landing page
            return None

        def _try_openalex_oa() -> Optional[dict]:
            print(f"      [det] openalex_oa({doi!r})")
            oa_url = sources.openalex_oa_url(doi)
            if not oa_url:
                return None
            print(f"      [det] fetch_pdf({oa_url!r:.70})")
            text = _oa_copy_text(oa_url)
            if not text.startswith("Error") and len(text) > 500 and _the_paper(
                    text, "openalex_oa", oa_url, by_pmcid=bool(sources.PMC_URL_RE.search(oa_url))):
                return {"source": "openalex_oa", "text": text, "title": None}
            return None

        # Try in priority order: EuropePMC first (pure XML API, no PDF — fastest),
        # then Unpaywall, then OpenAlex OA URL.
        # Sequential short-circuits on first hit.
        # Parallel was tried but always waited for all three, which was slower overall.
        # S2's openAccessPdf is deliberately NOT in this list (2026-11-02): on 10 cold papers, 323 full texts, it
        # supplied none (Europe PMC 284, Unpaywall 34, web page 5) and its anonymous pool is the one host that
        # rate-limits (336 of 341 requests skipped by backoff). Do not put it back without a measurement that shows
        # full texts it adds.
        for fn in (_try_epmc, _try_unpaywall, _try_openalex_oa):
            hit = fn()
            if hit:
                return {
                    "status": "found",
                    "content_type": "full_text",
                    "doi": doi,
                    "title": hit["title"],
                    "text": hit["text"],
                    "source": hit["source"],
                    "path": "deterministic",
                    "ref_number": ref_number,
                    **({"rejected_copies": refused} if refused else {}),
                }

        # Both EuropePMC and Unpaywall confirmed no OA copy.
        # EuropePMC covers ~40% of biomedical lit; Unpaywall covers legal OA copies.
        if _epmc_definitive_miss and (_unpaywall_definitive_miss or _unpaywall_short_fetch):
            reason = "false_oa_url" if _unpaywall_short_fetch else "no_oa_url"
            return {"status": "not_oa", "reason": reason, "ref_number": ref_number, **({"links": links} if links else {}),
                    **({"rejected_copies": refused} if refused else {})}
        pmc_miss = _pmc_reading_copy(doi, ref_number)
        if links:  # no text, but Unpaywall lists a free copy a reader can open
            pmc_miss = {"status": "not_found", "reason": "free_copy_not_fetched", "ref_number": ref_number, **(pmc_miss or {}),
                        "links": links}
        if refused:
            pmc_miss = {"status": "not_found", "reason": "copies_not_the_paper", "ref_number": ref_number,
                        **(pmc_miss or {}), "rejected_copies": refused}

    return pmc_miss


# ---------------------------------------------------------------------------
# Main (standalone testing)
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("citations_json")
    parser.add_argument("--ref", required=True, help="Ref number to fetch full text for")
    parser.add_argument("--job", default=None, help="Existing job dir to read ref metadata from (optional)")
    args = parser.parse_args()

    with open(args.citations_json, encoding="utf-8") as f:
        data = json.load(f)

    ref_meta = data["refs"].get(args.ref)
    if not ref_meta:
        print(f"Ref {args.ref} not found in {args.citations_json}")
        sys.exit(1)

    ref_entry = {"ref_number": int(args.ref), **ref_meta}

    # If a job dir is given, overlay with the enriched ref data (which may have a DOI
    # discovered during abstract fetch that wasn't in the original citations JSON).
    if args.job:
        enriched_path = Path(args.job) / "refs" / f"{int(args.ref):03d}.json"
        if enriched_path.exists():
            enriched = json.loads(enriched_path.read_text(encoding="utf-8"))
            if enriched.get("doi"):
                ref_entry["doi"] = enriched["doi"]

    print(f"Fetching full text for ref {args.ref}")
    if ref_entry.get("doi"):
        print(f"  doi={ref_entry['doi']}")
    elif ref_entry.get("ref_text"):
        print(f"  text={repr(ref_entry['ref_text'][:80])}")

    result = (fetch_fulltext_deterministic(ref_entry)
              or {"status": "not_found", "ref_number": ref_entry["ref_number"]})

    print("\nResult:")
    print(f"  status: {result.get('status')}")
    print(f"  content_type: {result.get('content_type')}")
    print(f"  source: {result.get('source')}")
    print(f"  path: {result.get('path')}")
    if result.get("text"):
        print(f"  text length: {len(result['text'])} chars")
        print(f"  text preview: {result['text'][:300]!r}")

    if args.job:
        out_dir = Path(args.job) / "fulltext"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"{int(args.ref):03d}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWritten to {out_path}")



if __name__ == "__main__":
    main()
