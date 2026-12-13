"""
sources.py — the external services the fetch chains ask, one section each: URLs, the request, pacing, batching and the
per-run memos, answers parsed to plain dicts (or text). A source asks and parses; choosing among its answers, the guards
and the order of the chains are in fetch_papers.py (abstracts) and fetch_full_text.py (full text).
"""

import re
import threading
import time
import requests
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from typing import Optional
from urllib.parse import quote

from http_client import (CONTACT_EMAIL, EPMC_BULK_URL, PAUSED_REASON, PUBMED_ESEARCH_URL, cached, host_pause_left, sleep,
                         trace_event, waited)

# Only a guard against book-length documents: verdict.py retrieves the best sentences from the
# whole text (a 25,000 cap cost ~5 points of evidence recall).
FULLTEXT_CHAR_LIMIT = 1_000_000
PMC_URL_RE = re.compile(r"(?:PMC|pmc/articles/)(\d+)", re.IGNORECASE)


# --- Prefill gates: record lookups wait while fetch_papers.prefill fills the memos in bulk ---------------------------

def wait_prefill(ready=None, what: str = "prefill_europepmc") -> None:
    """Wait for a part of the prefill: Europe PMC's bulk search by default, or index_ready (OpenAlex and PubMed)."""
    ready = ready or epmc_ready
    if not ready.is_set():
        t0 = time.time()
        ready.wait()
        trace_event("wait", what, t0)


epmc_ready = threading.Event()   # cleared while prefill's bulk search runs: record lookups wait for it
epmc_ready.set()
index_ready = threading.Event()  # cleared while prefill's OpenAlex and PubMed records come (index_records), which are
index_ready.set()                # quick; Europe PMC's bulk search after them can take 30 s and only its lookups wait


# --- Crossref: bibliographic search (paced) and single records ------------------------------------------------------

CROSSREF_BASE = "https://api.crossref.org"
_crossref_slots = threading.Semaphore(3)  # x-concurrency-limit
CROSSREF_MAX_WAIT_S = 60
# Crossref states its limit on every answer (polite pool, list requests: x-rate-limit-limit 3, interval 1s, since
# 21 July 2026); _crossref_heed sets the gap from it with CROSSREF_MARGIN. Spaced at exactly 3 a second, 9 of 26
# searches were refused on 2026-11-23 (network jitter bunches requests that left 0.34 s apart). A refusal slows the
# gap by CROSSREF_SLOWER, easing back by CROSSREF_EASE an answer, and pauses Crossref only BACKOFF_FIRST_S_HOST's 2 s,
# doubling.
# What Crossref enforces on searches is about one a second, whatever it states: in the 30 cold bioRxiv runs of 2026-11-24
# (1,121 searches, one in flight at a time) 25 to 44% of the searches sent under 1.0 s after the one before were refused,
# 1 to 3% of those sent 1.0 to 1.5 s after it, none later. Each refusal cost its 2 s pause and slowed the gap to 1.5 s
# (sent 0.8 a second, 10% refused). CROSSREF_MIN_GAP_S is the floor under the stated limit.
# Refusals at the floor come one at a time: in the cold bioRxiv runs of 2026-11-26 (783 searches, two runs), 30 refusals,
# the nearest two 6 searches apart; 5.7% of searches sent 1.0 to 1.2 s after the one before were refused, 2.2% at 1.2 to
# 2 s. Easing back 2% an answer, a refusal held the next 20 searches up to 1.5x apart (471664v1: 55 searches 1.43 s
# apart; 424507v1, 3 refusals: 1.72 s): about 10 s a refusal, against 3 s for the refusal itself. CROSSREF_EASE is back
# at the floor within 5 answers.
CROSSREF_MARGIN = 1.15
CROSSREF_SLOWER = 1.5
CROSSREF_EASE = 0.92
CROSSREF_MIN_GAP_S = 1.1
CROSSREF_GAP_S = CROSSREF_MIN_GAP_S
_crossref_slow = 1.0
_crossref_turn = threading.Lock()
_crossref_next = 0.0


def _crossref_pace() -> None:
    """Wait for the next free moment in Crossref's rate limit."""
    global _crossref_next
    with _crossref_turn:
        now = time.time()
        at = max(now, _crossref_next)
        _crossref_next = at + CROSSREF_GAP_S
    sleep("crossref_pace", at - now)


_crossref_stated = 1 / 3   # seconds per request by Crossref's last stated limit


def _crossref_heed(resp) -> None:
    """Pace to the limit Crossref states on its answer: CROSSREF_MARGIN under it and no faster than CROSSREF_MIN_GAP_S,
    CROSSREF_SLOWER slower after each refusal, back towards that by CROSSREF_EASE with each answer that is not one."""
    global CROSSREF_GAP_S, _crossref_stated, _crossref_slow
    if resp.reason == PAUSED_REASON:
        return
    try:
        _crossref_stated = (float(resp.headers.get("x-rate-limit-interval", "1s").rstrip("s"))
                            / float(resp.headers["x-rate-limit-limit"]))
    except (KeyError, ValueError, ZeroDivisionError):
        pass
    _crossref_slow = min(_crossref_slow * CROSSREF_SLOWER, 4.0) if resp.status_code == 429 \
        else max(_crossref_slow * CROSSREF_EASE, 1.0)
    if resp.status_code == 429 or "x-rate-limit-limit" in resp.headers:
        CROSSREF_GAP_S = max(_crossref_stated * CROSSREF_MARGIN, CROSSREF_MIN_GAP_S) * _crossref_slow


def crossref_search(ref_text: str, years: Optional[tuple] = None) -> list:
    """Crossref's bibliographic search on a raw reference string, optionally limited to a
    range of publication years. A failed call returns no items."""
    params = {
        "query.bibliographic": ref_text[:400],
        "rows": 5,
        "select": "DOI,title,abstract,author,type,issued,volume,page",
        "mailto": CONTACT_EMAIL,
    }
    if years:
        params["filter"] = f"from-pub-date:{years[0]},until-pub-date:{years[1]}"
    url, headers = f"{CROSSREF_BASE}/works", {"User-Agent": "CiteTriage/1.0"}
    try:
        # A cached answer takes no turn: the pace below cost a warm run 0.34 s per reference in a queue of all 8
        # prefetch threads (s43856, 205 refs: 70 s of an 87 s run)
        resp = cached(url, params=params, headers=headers)
        if resp is not None:
            resp.raise_for_status()
            return resp.json()["message"]["items"]
        # Crossref 429s above ~3 concurrent requests; the 4 prefetch workers exceed that.
        resp = None
        with waited("crossref_slot", _crossref_slots):
            # It is the only route to a DOI for a ref without one, and paused requests fail
            # instantly: one 30 s pause cost 89 of 400 refs their match. Sit out a short pause, up to 3 tries; a
            # long one means Crossref is really down, and every ref would wait.
            for _ in range(3):
                left = host_pause_left("api.crossref.org")
                if left > CROSSREF_MAX_WAIT_S:
                    break
                sleep("crossref_paused", left)
                _crossref_pace()
                resp = requests.get(url, params=params, timeout=15, headers=headers)
                _crossref_heed(resp)
                if resp.status_code != 429:
                    break
        if resp is None:
            return []
        resp.raise_for_status()
        return resp.json()["message"]["items"]
    except Exception:
        return []


def crossref_work(doi: str) -> Optional[dict]:
    """Crossref's record of one DOI (its `message`: the reference list, `issued`), None if the lookup fails. A single
    record: Crossref's 10 a second, not the 3 of a search, so not paced."""
    try:
        resp = requests.get(f"{CROSSREF_BASE}/works/{quote(doi, safe='/')}", params={"mailto": CONTACT_EMAIL},
                            timeout=20, headers={"User-Agent": "CiteTriage/1.0"})
        resp.raise_for_status()
        return resp.json()["message"]
    except Exception:
        return None


# --- Europe PMC: searches, DOI records (memo, bulk POST) -------------------------------------------------------------

EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_BATCH = 100  # DOIs per bulk search
epmc_records: dict = {}  # lower-case DOI → Europe PMC core record, None if it has none
# Read timeout of a single search. In four cold runs of the 30 bioRxiv preprints (2026-11-26: b2_, b2b_, b2c_, b2e_),
# 91 of 237 DOI and title answers came after 5 s, and 2 of them were the abstract the reference kept (both found in
# every other run); 446 searches timed out at 10 s, and a reference whose chain waited on one ended the paper's fetches
# in 8 of 30 papers. Answers in 3 to 5 s were the only source of 3 references' abstracts, so not shorter.
EPMC_SEARCH_TIMEOUT_S = 5


def europepmc_search(query: str, page_size: int) -> list:
    """Europe PMC's core records for a query (TITLE:"...", DOI:"...", PMCID:..., EXT_ID:... AND SRC:MED), best first.
    Raises on a network error or a refused call."""
    resp = requests.get(
        EPMC_SEARCH_URL,
        params={"query": query, "format": "json", "resultType": "core", "pageSize": page_size},
        timeout=EPMC_SEARCH_TIMEOUT_S,
        headers={"User-Agent": "CiteTriage/1.0"},
    )
    resp.raise_for_status()
    return resp.json().get("resultList", {}).get("result", [])


def europepmc_bulk(dois: list) -> None:
    """Fill epmc_records for many DOIs at once: one POST of DOI:"a" OR DOI:"b" takes 0.4 s, against 0.5 s each for
    the abstract and the full-text lookup of one ref. A failed batch leaves its DOIs to the single lookup.
    Refs without a DOI get theirs from Crossref one at a time, at its pace, and take the single lookup then.
    The batches are sent together (Europe PMC took 0.5 to 10 s a batch, 26 to 53 s for a paper's 3 in a row) and
    read in order, as one after the other was."""
    todo = sorted({d.lower() for d in dois if d and '"' not in d} - set(epmc_records))
    parts = [todo[i:i + EPMC_BATCH] for i in range(0, len(todo), EPMC_BATCH)]

    def search(part):
        try:
            resp = requests.post(
                EPMC_BULK_URL,
                data={"query": " OR ".join(f'DOI:"{d}"' for d in part), "format": "json", "resultType": "core",
                      "pageSize": 1000},
                timeout=30,
                headers={"User-Agent": "CiteTriage/1.0"},
            )
            resp.raise_for_status()
            return resp.json().get("resultList", {}).get("result", [])
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=max(1, len(parts))) as pool:
        found = list(pool.map(search, parts))
    for part, results in zip(parts, found):
        if not results:
            continue  # more likely a query it could not parse than 100 papers it does not hold
        for r in results:
            epmc_records.setdefault((r.get("doi") or "").lower(), r)
        for d in part:
            epmc_records.setdefault(d, None)


_epmc_asked: dict = {}   # lower-case DOI → Future of its one live search in this run (its record, or its error)
_epmc_asked_mu = threading.Lock()


def europepmc_record(doi: str) -> Optional[dict]:
    """Europe PMC's core record for a DOI, or None if it has none. Raises on a network error.
    One live search per DOI in a run: a lookup while it is out waits for it, and one after it failed raises at once. A
    reference not in PubMed asked for the same DOI up to four times (the abstract, the full text's PMCID, the PMC link
    for the report, the retraction mark), and in the 30 cold bioRxiv runs of 2026-11-26, 85 references asked three or
    four times, waiting out a 10 s timeout each time (209379v1 [5]: 20 s of its full-text step)."""
    wait_prefill()   # every lookup after the bulk search, as when the fetches started only once it was done
    key = doi.lower()
    if key in epmc_records:
        return epmc_records[key]
    with _epmc_asked_mu:
        asked = _epmc_asked.get(key)
        mine = asked is None
        if mine:
            asked = _epmc_asked[key] = Future()
    if mine:
        try:
            results = europepmc_search(f'DOI:"{doi}"', 1)  # quoted: parentheses in DOIs
            epmc_records[key] = results[0] if results else None
            asked.set_result(epmc_records[key])
        except Exception as e:
            asked.set_exception(e)
    elif not asked.done():
        t0 = time.time()
        asked.exception()
        trace_event("wait", "europepmc_same_doi", t0)
    return asked.result()


def forget_failed_lookups() -> None:
    """A new paper (fetch_papers.prefill) asks again for the DOIs whose search failed in an earlier one: a process
    that checks many papers (whole_paper.py) is not one run."""
    with _epmc_asked_mu:
        for key in [k for k, f in _epmc_asked.items() if f.done() and f.exception()]:
            del _epmc_asked[key]


# --- OpenAlex: works by DOI (memo, filter calls of 50), the open-access URL -----------------------------------------

OPENALEX_BASE = "https://api.openalex.org"
OPENALEX_BATCH = 50     # DOIs per OpenAlex filter call (it takes up to 100 OR values; 50 keeps the URL short)
OPENALEX_WORK_FIELDS = "id,doi,title,abstract_inverted_index,ids,is_retracted"
_oa_works: dict = {}    # lower-case DOI → OpenAlex work (OPENALEX_WORK_FIELDS), None if OpenAlex has none


def openalex_work(doi: str) -> Optional[dict]:
    """OpenAlex's work for a DOI (from index_records, else a lookup by DOI, which costs nothing), None if it has none.
    Raises on a network error or a refused call."""
    key = doi.lower()
    if key not in _oa_works:
        resp = requests.get(
            f"{OPENALEX_BASE}/works/doi:{quote(doi, safe='')}",
            params={"select": OPENALEX_WORK_FIELDS, "mailto": CONTACT_EMAIL},
            timeout=10,
            headers={"User-Agent": "CiteTriage/1.0"},
        )
        if resp.status_code == 404:
            _oa_works[key] = None
        else:
            resp.raise_for_status()
            data = resp.json()
            _oa_works[key] = data if data.get("id") else None
    return _oa_works[key]


def _pmid_of(work: Optional[dict]) -> str:
    return (((work or {}).get("ids") or {}).get("pmid") or "").rstrip("/").rsplit("/", 1)[-1]


def _openalex_batch(part: list) -> Optional[dict]:
    """OpenAlex's works for up to OPENALEX_BATCH DOIs in one filter call: lower-case DOI → work. None if the call
    failed (a DOI it cannot parse fails the whole call)."""
    try:
        resp = requests.get(
            f"{OPENALEX_BASE}/works",
            params={"filter": "doi:" + "|".join(part), "select": OPENALEX_WORK_FIELDS, "per-page": "100",
                    "mailto": CONTACT_EMAIL},
            timeout=30,
            headers={"User-Agent": "CiteTriage/1.0"},
        )
        resp.raise_for_status()
        return {(w.get("doi") or "").replace("https://doi.org/", "").lower(): w for w in resp.json().get("results", [])}
    except Exception:
        return None


def reconstruct_abstract(inverted_index: dict) -> Optional[str]:
    """OpenAlex's abstract_inverted_index as text."""
    if not inverted_index:
        return None
    positions: dict[int, str] = {}
    for word, pos_list in inverted_index.items():
        for pos in pos_list:
            positions[pos] = word
    if not positions:
        return None
    words = [positions[i] for i in range(max(positions) + 1) if i in positions]
    return " ".join(words) if words else None


def openalex_oa_url(doi: str) -> Optional[str]:
    """Return OpenAlex open_access.oa_url for a DOI, or None.

    Only returns a URL when open_access.any_repository_has_fulltext is True — otherwise
    oa_url is just a DOI/landing-page redirect, not actual repository content. Even then oa_url can
    be a repository's landing page or something else (the DSM-5 DOI gave a WHO fact sheet), so only a PMC
    URL or the location's pdf_url is returned.
    """
    try:
        resp = requests.get(
            f"https://api.openalex.org/works/doi:{quote(doi, safe='')}",
            params={"select": "open_access,best_oa_location", "mailto": CONTACT_EMAIL},
            timeout=10,
            headers={"User-Agent": "CiteTriage/1.0"},
        )
        if resp.status_code != 200:
            return None
        d = resp.json()
        oa = d.get("open_access") or {}
        if not oa.get("any_repository_has_fulltext"):
            return None  # oa_url would just be a landing page, not repository content
        url = oa.get("oa_url") or ""
        return url if PMC_URL_RE.search(url) else (d.get("best_oa_location") or {}).get("pdf_url")
    except Exception:
        return None


# --- PubMed E-utilities: records by the PMID in OpenAlex's record (memo, efetch of 200), abstract by DOI -------------
# Europe PMC was the first source of a DOI's abstract, PMCID and retraction mark, and the cold runs of 2026-11-23
# (jobs/cold_20261123) lost most of it: 11 to 24 connection failures a paper, the host paused, 52 to 174 requests
# skipped. For a paper in PubMed those come from PubMed itself (Europe PMC's record of it is PubMed's): OpenAlex's record
# of the DOI names the PMID, and PubMed's efetch returns 200 records a call. Europe PMC stays for the DOIs OpenAlex names
# no PMID for (preprints, most non-biomedical papers) and when a call here fails.

PUBMED_BATCH = 200      # PMIDs per efetch call
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_pubmed_slot = threading.Semaphore(1)
pm_records: dict = {}   # lower-case DOI → PubMed record (_pubmed_parse), None if OpenAlex names no PMID or PubMed has none


def _text_of(element) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _pubmed_parse(article) -> dict:
    """One <PubmedArticle> of efetch's XML: PMID, title, abstract (structured parts as "Background ...", the way
    Europe PMC writes them), PMCID, and the retraction mark (PubMed's "Retracted Publication" type or a "Retraction
    in" note, as fetch_papers.retraction reads them from Europe PMC)."""
    citation = article.find("MedlineCitation")
    art = citation.find("Article")
    parts = []
    for a in art.findall("Abstract/AbstractText"):
        text, label = _text_of(a), a.get("Label")
        if text:
            parts.append(f"{label.capitalize() if label.isupper() else label} {text}" if label else text)
    types = [t.text for t in art.findall("PublicationTypeList/PublicationType")]
    retraction_in = citation.find("CommentsCorrectionsList/CommentsCorrections[@RefType='RetractionIn']")
    ids = {i.get("IdType"): i.text for i in article.findall("PubmedData/ArticleIdList/ArticleId")}
    issue = art.find("Journal/JournalIssue")
    year = (issue.findtext("PubDate/Year") or (issue.findtext("PubDate/MedlineDate") or "")[:4]) if issue is not None else ""
    return {"pmid": citation.findtext("PMID"), "title": _text_of(art.find("ArticleTitle")) or None,
            "abstract": " ".join(parts) or None, "pmcid": ids.get("pmc"),
            "retracted": "Retracted Publication" in types or retraction_in is not None,
            # what a title search's records are matched to entries by (fetch_papers._pubmed_item)
            "doi": ids.get("doi"), "year": int(year) if year.isdigit() else None,
            "authors": [a.findtext("LastName") or a.findtext("CollectiveName") or "" for a in art.findall("AuthorList/Author")],
            "volume": issue.findtext("Volume") if issue is not None else None,
            "pages": art.findtext("Pagination/MedlinePgn"), "preprint": "Preprint" in types}


def pubmed_by_pmid(pmid: str) -> Optional[dict]:
    """PubMed's record for one PMID (a link to PubMed in a reference list); None if it has none or the call failed."""
    return (_pubmed_batch([pmid]) or {}).get(pmid)


def _pubmed_batch(pmids: list) -> Optional[dict]:
    """PubMed records for up to PUBMED_BATCH PMIDs in one efetch call (a GET, so the HTTP cache keeps it): PMID →
    record. None if the call failed."""
    import xml.etree.ElementTree as ET
    with waited("pubmed_slot", _pubmed_slot):
        try:
            resp = requests.get(PUBMED_EFETCH, params={"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
                                timeout=30, headers={"User-Agent": "CiteTriage/1.0"})
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception:
            return None
    records = [_pubmed_parse(a) for a in root.findall("PubmedArticle")]
    return {r["pmid"]: r for r in records}


def _fill_pubmed(pmids: dict) -> None:
    """pm_records for DOI → PMID pairs; a failed call leaves its DOIs out, for a later lookup."""
    want = sorted(set(pmids.values()))
    for i in range(0, len(want), PUBMED_BATCH):
        part = set(want[i:i + PUBMED_BATCH])
        got = _pubmed_batch(sorted(part))
        if got is not None:
            for d, p in pmids.items():
                if p in part:
                    pm_records[d] = got.get(p)


def index_records(dois: list) -> None:
    """_oa_works and pm_records for many DOIs at once (prefill): OPENALEX_BATCH DOIs an OpenAlex call (sent together),
    then PUBMED_BATCH PMIDs a PubMed call. A failed call leaves its DOIs to the single lookup (pubmed_record)."""
    todo = sorted({d.lower() for d in dois if d and not set(d) & set('|,"')} - set(pm_records))
    parts = [todo[i:i + OPENALEX_BATCH] for i in range(0, len(todo), OPENALEX_BATCH)]
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(parts)))) as pool:
        found = list(pool.map(_openalex_batch, parts))
    pmids = {}
    for part, works in zip(parts, found):
        if works is None:
            continue
        for d in part:
            _oa_works[d] = works.get(d)
            pmid = _pmid_of(works.get(d))
            if pmid:
                pmids[d] = pmid
            else:
                pm_records[d] = None
    _fill_pubmed(pmids)


PUBMED_CLAUSES = 50     # title-search clauses OR'd in one esearch call
PUBMED_RETRY_S = 1.0    # before a title search PubMed's backend failed on is sent again


def pubmed_title_search(clauses: list) -> list:
    """PubMed records (_pubmed_parse) for many search clauses ("(Basic[ti] AND local[ti] AND 1989:1991[dp])"):
    PUBMED_CLAUSES OR'd in one esearch POST (the query is too long for a GET), then their records by efetch,
    PUBMED_BATCH a call. A failed call gives nothing for its clauses, whose references are searched in Crossref one
    at a time as before. PubMed answers a failure of its search backend with a 200 whose result is only an "ERROR"
    (1 of the 100 searches in the 30 cold bioRxiv runs of 2026-11-26, which left 42 entries in PubMed to 62 Crossref
    searches, 72 s); such a call is sent once more after PUBMED_RETRY_S, and the answer is not cached
    (http_client._cacheable)."""
    pmids = []
    for i in range(0, len(clauses), PUBMED_CLAUSES):
        with waited("pubmed_slot", _pubmed_slot):
            for attempt in range(2):
                try:
                    resp = requests.post(PUBMED_ESEARCH_URL, data={"db": "pubmed", "term": " OR ".join(clauses[i:i + PUBMED_CLAUSES]),
                                                               "retmax": 1000, "retmode": "json"},
                                         timeout=20, headers={"User-Agent": "CiteTriage/1.0"})
                    resp.raise_for_status()
                    result = resp.json()["esearchresult"]
                except Exception:
                    break
                if "ERROR" not in result:
                    pmids += [p for p in result.get("idlist", []) if p not in pmids]
                    break
                if not attempt:
                    sleep("pubmed_retry", PUBMED_RETRY_S)
    records = []
    for i in range(0, len(pmids), PUBMED_BATCH):
        records += list((_pubmed_batch(pmids[i:i + PUBMED_BATCH]) or {}).values())
    return records


def pubmed_record(doi: str) -> Optional[dict]:
    """The DOI's PubMed record, by the PMID in OpenAlex's record of it; None if OpenAlex names none, PubMed has none,
    or a call failed (the caller then asks Europe PMC, as before)."""
    wait_prefill(index_ready, "prefill_pubmed")
    key = doi.lower()
    if key not in pm_records:
        try:
            pmid = _pmid_of(openalex_work(doi))
        except Exception:
            return None   # not stored: a later lookup may get an answer
        if pmid:
            _fill_pubmed({key: pmid})
        else:
            pm_records[key] = None
    return pm_records.get(key)


def pubmed_abstract(doi: str) -> Optional[str]:
    """PubMed E-utilities: DOI → PMID → abstract XML. Returns abstract string or None.
    Used as a top-up when OpenAlex has the record but no abstract_inverted_index."""
    # PubMed allows 3 req/s without a key — one caller at a time stays under it.
    with waited("pubmed_slot", _pubmed_slot):
        try:
            search = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": f"{doi}[DOI]", "retmode": "json"},
                timeout=10,
                headers={"User-Agent": "CiteTriage/1.0"},
            )
            search.raise_for_status()
            ids = search.json().get("esearchresult", {}).get("idlist", [])
            if not ids:
                return None
            fetch = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": ids[0], "rettype": "abstract", "retmode": "xml"},
                timeout=10,
                headers={"User-Agent": "CiteTriage/1.0"},
            )
            fetch.raise_for_status()
            parts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", fetch.text, re.DOTALL)
            abstract = " ".join(p.strip() for p in parts if p.strip())
            return abstract if len(abstract) > 50 else None
        except Exception:
            return None


# --- OpenAIRE Graph API: research products by DOI --------------------------------------------------------------------

def openaire_records(doi: str) -> list:
    """OpenAIRE's research products for a DOI (mainTitle, descriptions), keyless. Raises on a network error or a
    refused call. v2: from 2026-11-25 every v1 call answered 405 ("No static resource v1/researchProducts"); v2 takes
    the same parameter and answers in the same shape (2026-11-26)."""
    resp = requests.get(
        "https://api.openaire.eu/graph/v2/researchProducts",
        params={"pid": doi},
        timeout=10,
        headers={"User-Agent": "CiteTriage/1.0"},
    )
    resp.raise_for_status()
    return resp.json().get("results") or []


# --- Unpaywall: open-access locations by DOI -------------------------------------------------------------------------

UNPAYWALL_EMAIL = CONTACT_EMAIL
MAX_OA_COPIES = 4  # Unpaywall locations tried per paper


def unpaywall(doi: str) -> tuple:
    """Query Unpaywall for open-access copies.

    Returns (urls, is_definitive_miss, pages): PDF URLs and PMC pages to fetch, the best location first, at most
    MAX_OA_COPIES. The best one is often a publisher PDF that refuses the fetch, while a repository or
    preprint copy further down works. is_definitive_miss=True means Unpaywall confirms no such copy.
    `pages` are the pages a reader can open to get the free copy (landing page, else the PDF link), fetched or not.
    """
    try:
        resp = requests.get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": UNPAYWALL_EMAIL},
            timeout=10,
            headers={"User-Agent": "CiteTriage/1.0"},
        )
        if resp.status_code == 404:
            return [], True, []  # DOI not known to Unpaywall
        if resp.status_code != 200:
            return [], False, []  # network/server error — uncertain
        d = resp.json()
        urls, pages = [], []
        for loc in [d.get("best_oa_location") or {}] + (d.get("oa_locations") or []):
            url = loc.get("url_for_pdf") or (loc.get("url") if PMC_URL_RE.search(loc.get("url") or "") else None)
            if url and url not in urls:
                urls.append(url)
            page = loc.get("url_for_landing_page") or loc.get("url") or loc.get("url_for_pdf")
            if page and page not in pages:
                pages.append(page)
        # no such URL: no OA PDF — landing-page-only URLs give paywalled HTML
        return urls[:MAX_OA_COPIES], not urls, pages[:MAX_OA_COPIES]
    except Exception:
        return [], False, []


# --- PMC open-data bucket: full text by PMCID (memo) ----------------------------------------------------------------

PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"


def _jats_text(xml: str) -> Optional[str]:
    """JATS XML to plain text. <front> (journal ids, ISSNs, PMCIDs, title, affiliations) strips to
    one run of text that BM25 ranks high on title words; <ref-list> entries (titles of other papers)
    took retrieval slots meant for the paper's own sentences. PMC's bucket adds <processing-meta> and each formula's
    LaTeX source (<tex-math>, with a full preamble: 58,000 of one review's 130,000 chars). <sub-article> holds the
    published peer review (PLOS and others: reviewer reports, author replies, decision letters; 37% of one paper's
    text), whose "the authors claim ..." reached the model as passages: 17 citations on 7 of 23 test papers."""
    text = re.sub(r"<front>.*?</front>|<ref-list\b.*?</ref-list>|<processing-meta\b.*?</processing-meta>|<tex-math\b.*?</tex-math>"
                  r"|<sub-article\b.*?</sub-article>", " ", xml, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:FULLTEXT_CHAR_LIMIT] if len(text) > 500 else None


@lru_cache(maxsize=64)  # Unpaywall and OpenAlex list the same PMC copy the PMCID step just failed on
def pmc_fulltext_xml(pmcid: str) -> Optional[str]:
    """The latest version of a PMC article from PMC's open-data S3 bucket (plain HTTPS, no key), tags stripped; None if
    the bucket does not hold it. It holds the author manuscripts that Europe PMC's fullTextXML answers with a 500.
    Europe PMC's fullTextXML is not asked after a miss (Mikko, 2026-11-26): over 263 traced jobs it gave 2 texts in
    1,814 calls, 882 of them timeouts; in the 30 cold bioRxiv runs of 2026-11-26, 119 timeouts of 15 s, 9 answers 500,
    no text, and the wait of the last reference fetched in 14 of the 30."""
    xml = pmc_jats(pmcid)
    return _jats_text(xml) if xml else None


def pmc_jats(pmcid: str) -> Optional[str]:
    """The JATS XML of the latest version of a PMC article in PMC's open-data bucket; None if it does not hold it or
    does not answer."""
    try:
        listing = requests.get(PMC_BUCKET, params={"list-type": "2", "prefix": pmcid + ".", "max-keys": "200"}, timeout=15)
        listing.raise_for_status()
        keys = re.findall(r"<Key>([^<]+\.xml)</Key>", listing.text)
        if not keys:
            return None
        key = max(keys, key=lambda k: int(k.split("/")[0].split(".")[1]))
        resp = requests.get(f"{PMC_BUCKET}/{key}", timeout=30)
        resp.raise_for_status()
        return resp.text
    except Exception:
        return None


# --- Publishers, repositories, doi.org: a page as text -------------------------------------------------------------

def page_text(url: str) -> str:
    """A web page's text, tags stripped, the first 4,000 chars; "Error fetching URL: ..." on failure, a note for a PDF."""
    try:
        resp = requests.get(
            url, timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; CiteTriage/1.0)"},
            allow_redirects=True,
        )
        if resp.status_code >= 400:   # the body is an error page ("403 Forbidden" was kept as a page's text)
            return f"Error fetching URL: HTTP {resp.status_code}"
        if "pdf" in resp.headers.get("content-type", "").lower():
            return "[Binary PDF — cannot extract text via fetch_url]"
        text = resp.text
        text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:4000]
    except Exception as e:
        return f"Error fetching URL: {e}"
