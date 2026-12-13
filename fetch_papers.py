"""
fetch_papers.py — Fetch paper abstracts for each ref in out_citations.json.

Deterministic only (the LLM agent fallback was removed 2026-10-29): no DOI → Crossref match; DOI → Europe PMC /
OpenAlex / PubMed / Crossref / OpenAIRE; URL → fetch directly; otherwise a Europe PMC title search. A ref none finds is
not_found. verify_citations.py runs it (`--refs` for a few references).
"""

import io
import itertools
import queue
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from typing import Optional

import sources
from http_client import trace_as, trace_ctx, trace_event

if isinstance(sys.stdout, io.TextIOWrapper) and sys.stdout.encoding.lower().replace('-', '_') != 'utf_8':
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Paper domains: a URL reference on one gets a Crossref match (_is_paper_domain).
_URL_PRIORITY = [
    "pubmed.ncbi.nlm.nih.gov",
    "europepmc.org",
    "ncbi.nlm.nih.gov",
    "doi.org",
    "semanticscholar.org",
    "researchgate.net",
]


# ---------------------------------------------------------------------------
# Deterministic path
# ---------------------------------------------------------------------------

def _title_start(title: str) -> str:
    """At most 120 chars, whole words: a word cut in two fails a phrase search on the title."""
    return title if len(title) <= 120 else title[:120].rsplit(" ", 1)[0]


def _extract_title_from_ref(ref_text: str) -> str:
    """Extract the paper title from a full reference string.

    Handles Nature-style multi-author refs like:
      "Davis, H. E., McCorkell, L., Vogel, J. M. & Topol, E. J. Long COVID: ..."
    and "et al." refs like:
      "Sykes, D. L. et al. Post-COVID-19 symptom burden: ..."
    by finding the title after the last author initial, then stripping trailing
    journal/year info.
    """
    # Find the last "A. " initial pattern — title starts after it.
    # Skip matches where the candidate starts with a year (e.g. "Med J. 1988;" picks up
    # the journal abbreviation "J." rather than the author initial before the title).
    last_initial = None
    for m in re.finditer(r'\b[A-Z]\.\s+', ref_text):
        candidate = ref_text[m.end():]
        if re.match(r'\d{4}[;,:\s]', candidate):
            continue
        last_initial = m
    if last_initial:
        candidate = ref_text[last_initial.end():]
        # Strip "et al. " if the initial ended mid-author-list
        after_authors = re.sub(r'^et\s+al\.\s+', '', candidate)
        # PNAS format: initials before surname ("H. E. Davis, Long COVID:...") means
        # the last initial lands inside the author list, leaving "Surname, Title...".
        # Strip the spurious leading surname (and optional "et al."), but not after "et al.",
        # where the title has begun ("Crunfli, F. et al. Morphological, cellular, ...").
        if after_authors != candidate:
            candidate = after_authors
        else:
            candidate = re.sub(r'^[A-Z][a-z\-]+(?:\s+et\s+al\.)?,\s+', '', candidate)
        if len(candidate) > 10:
            candidate = candidate.split("_")[0].strip()
            return _title_start(_strip_journal_suffix(candidate))
    # Fallback for refs with no initials (consortium names, etc.)
    title_part = ref_text.split(". ")[1] if ". " in ref_text else ref_text
    title_part = title_part.split("_")[0].strip()
    return _title_start(_strip_journal_suffix(title_part))


# Matches ". Journal Year;" or ". Journal." suffix on extracted titles
_NAME_PARTICLES = {"van", "von", "der", "den", "del", "dos", "das", "ter", "ten"}
_JOURNAL_SUFFIX_RE = re.compile(
    r'\.\s+(?:'
    r'\d{4}[;,\s]'                                    # ". 2021;"  or  ". 2021,"
    r'|(?:Nature|Lancet|BMJ|NEJM|Cell|Science)\b'     # ". Nature"
    r'|[A-Z][a-z]{0,4}\.\s'                           # ". Nat. "  or  ". J. "
    r'|[A-Z]{2,6}\s+\d{4}'                            # ". NEJM 2021"
    r')'
)


def _strip_journal_suffix(title: str) -> str:
    """Remove trailing journal/year info from an extracted title string."""
    # First: strip from last ". " before a parenthetical year at end.
    # Greedy .* ensures we catch the earliest ". " before "(YYYY)" at the end,
    # handling "Title. Journal Vol, ID (YYYY)." in one pass.
    t = re.sub(r'\.\s+.*\(\d{4}\)\.?\s*$', '', title).rstrip('. ')
    if t != title.rstrip('. '):
        return t
    # Second: strip using journal abbreviation patterns (Vancouver/Nature style).
    m = _JOURNAL_SUFFIX_RE.search(title)
    if m:
        return title[:m.start()].rstrip('. ')
    return title.rstrip('. ')


def _title_matches_ref(title: str, ref_text: str) -> bool:
    """Check if a search result title plausibly matches the ref_text.

    A search can return papers that cite the target (their abstract
    contains the ref_text string) rather than the target itself.  Requiring
    ≥60% word overlap between the result title and the ref_text filters those
    out while being tolerant of minor differences in punctuation or spelling.
    """
    # Very short titles ("Editorial", "J. Neurol.") are substrings of almost any
    # ref_text — an OpenAlex record titled "J. Neurol." matched a ref by its journal name.
    if not title or not ref_text or len(title.strip()) < 15:
        return False
    title_lower = title.lower()
    ref_lower = ref_text.lower()
    if title_lower in ref_lower:
        return True
    # letters of any script: ASCII-only words made "Covid-19 ve Böbrek" one word, "covid", a 100% match
    title_words = set(re.findall(r'\b[^\W\d_]{3,}\b', title_lower))
    if not title_words:
        return False
    ref_words = set(re.findall(r'\b[^\W\d_]{3,}\b', ref_lower))
    return len(title_words & ref_words) / len(title_words) >= 0.6


def _is_paper_domain(url: str) -> bool:
    return any(d in url for d in _URL_PRIORITY)


def _searched(ref_entry: dict) -> bool:
    """The entry's text is searched for a DOI when it prints none: 30+ characters, and no URL unless it is a paper's
    or the entry has author initials (a URL entry gets a bibliographic match only when it looks like a journal paper)."""
    text, url = ref_entry.get("ref_text") or "", ref_entry.get("url")
    return len(text) > 30 and (not url or _is_paper_domain(url) or bool(re.search(r'\b[A-Z]\.\s', text)))


_ERROR_PAGE_SIGNALS = [
    "access denied",
    "you do not have access",
    "403 forbidden",
    "ray id:",                  # Cloudflare challenge
    "please complete the security check",
    "enable javascript",
    "captcha",
    "temporarily unavailable",
    "this page requires javascript",
]

_TITLE_STOP = set("a an the of in on and or for to with from by at as is are was were be its their this that these "
                  "those into via vs versus using use based after before during among between".split())
_EN_FUNCTION = set("the of and in to with for is are was were that this on from by be as".split())
TITLE_SHARE_MIN = 0.25  # of a title's content words found in its abstract


def _abstract_fits_title(title: Optional[str], abstract: Optional[str]) -> bool:
    """False when an index's abstract is another document's (2026-11-02, measured on 2,373 cached title + abstract
    pairs). Two signs, each catching only wrong ones in that cache:
    - under TITLE_SHARE_MIN of the title's content words (3+ of them, compared on 5-letter prefixes) in the abstract:
      26 pairs, all page boilerplate, affiliation or funding lines, correction notices or other papers;
    - an English title over an abstract almost free of English function words: OpenAlex gives the DSM-5 record a
      Spanish thesis's abstract. A non-English title with its own-language abstract passes.
    Above the share cut correct abstracts start at once ("Attention Is All You Need", 1 of 4), so it is not raised."""
    if not title or not abstract or title.startswith("http"):   # a doi.org scrape's title is its URL: nothing to compare
        return True
    words = lambda t: {w[:5] for w in re.findall(r"[^\W\d_]{3,}", t.lower()) if w not in _TITLE_STOP}
    title_words = words(title)
    if len(title_words) >= 3 and len(title_words & words(abstract)) / len(title_words) < TITLE_SHARE_MIN:
        return False
    tokens = re.findall(r"[^\W\d_]+", abstract.lower())
    title_english = any(w in _EN_FUNCTION for w in re.findall(r"[^\W\d_]+", title.lower()))
    return not (title_english and len(tokens) >= 30 and sum(w in _EN_FUNCTION for w in tokens) / len(tokens) < 0.03)


def _is_error_page(content: str) -> bool:
    """Return True if fetched content looks like an error/access-denied page."""
    sample = content[:2000].lower()
    return any(sig in sample for sig in _ERROR_PAGE_SIGNALS)


def _strip_tags(markup: Optional[str]) -> Optional[str]:
    """HTML/JATS markup → plain text; None or empty → None."""
    # Tag names must start with a letter, so "p < 0.05 … n > 30" survives.
    text = re.sub(r"</?[A-Za-z][\w:-]*(?:\s[^<>]*)?/?>", " ", markup or "")
    return re.sub(r"\s+", " ", text).strip() or None


def _europepmc_by_title(ref_text: str) -> Optional[dict]:
    """Search EuropePMC by extracted title and return a result dict if found.

    Uses _extract_title_from_ref (+ journal suffix stripped) for a clean
    TITLE: query. Validates with _title_matches_ref. Returns None on no match,
    network error, or when found but abstract is absent (caller falls through
    to the next step).
    """
    try:
        title_part = _extract_title_from_ref(ref_text)
        for r in sources.europepmc_search(f'TITLE:"{title_part}"', 3):
            if not _title_matches_ref(r.get("title") or "", ref_text) or _meeting_abstract(r.get("title") or "", ref_text.lower()):
                continue
            abstract = _strip_tags(r.get("abstractText"))
            if not abstract:
                return None  # found but no abstract — falls through to OpenAlex
            return {
                "status": "found",
                "doi": r.get("doi"),
                "title": _strip_tags(r.get("title")),
                "abstract": abstract,
                "content_type": "abstract",
                "path": "deterministic",
            }
        return None
    except Exception:
        return None


def _europepmc_abstract(doi: str) -> Optional[dict]:
    """Search EuropePMC by DOI and return a result dict if the paper is indexed.

    Returns a partial result dict (without path/ref_number) on success, or None
    if the paper is not in EuropePMC or a network error occurred.
    Returns found+null-abstract (not None) when EuropePMC has the record but
    no abstract — caller treats this as no_abstract skip, not LLM fallback.
    """
    try:
        r = sources.europepmc_record(doi)
        if not r or not r.get("id"):
            return None
        return {
            "status": "found",
            "doi": r.get("doi") or doi,
            "title": _strip_tags(r.get("title")),
            "abstract": _strip_tags(r.get("abstractText")),
            "content_type": "abstract",
        }
    except Exception:
        _epmc_unanswered.add(doi.lower())
        return None


EPMC_HEDGE_S = 2.0   # a single Europe PMC search answers in about 0.5 s; on 2026-11-23 it took 27 to 36 s
_epmc_unanswered: set = set()   # DOIs whose Europe PMC lookup failed or was overtaken by another source's


class _Later:
    """The DOI chain's steps after Europe PMC and OpenAlex: PubMed by DOI, Crossref's abstract (in hand), Europe PMC's
    title search (for a DOI Crossref's search found), OpenAIRE. They are asked together (start) once Europe PMC and
    OpenAlex have no abstract, or once Europe PMC is slow and OpenAlex has none, and the chain takes their answers in its
    order as before (get). In the 30 cold bioRxiv runs of 2026-11-26 a reference not in PubMed whose OpenAlex record
    had no abstract waited out Europe PMC's 10 s timeout on its record 34 times, then its title search's 9 times, one
    after the other; Europe PMC answered in 4 s at the median when it answered (48 answers, 118 timeouts)."""

    def __init__(self, doi: str, cr: Optional[dict], ref_text: Optional[str]):
        self.doi, self.cr, self.ref_text, self.asked, self.started = doi, cr, ref_text, {}, False
        self.overtaken = None   # Europe PMC's pending answer, when a later step's abstract was taken instead

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        if not sources.pm_records.get(self.doi.lower()):   # a PubMed record is the first lookup: it has none
            self.asked["pubmed"] = _in_background(sources.pubmed_abstract, self.doi)
        if not (self.cr or {}).get("abstract"):
            if self.cr and self.ref_text:   # one started at the entry's first Crossref miss is the same search
                self.asked["title"] = (_title_ahead.get(self.ref_text)
                                       or _in_background(_europepmc_by_title, self.ref_text))
            self.asked["openaire"] = _in_background(_openaire_records, self.doi)

    def get(self, name: str, fn, *args):
        """The answer of the step: the one started, else asked now."""
        asked = self.asked.get(name)
        return asked.result() if asked else fn(*args)

    def found(self, title: Optional[str]) -> bool:
        """One of the steps has an abstract, by the answers in so far."""
        def answer(name):
            f = self.asked.get(name)
            return f.result() if f and f.done() and not f.exception() else None
        return bool((self.cr or {}).get("abstract") or answer("pubmed") or answer("title")
                    or _openaire_pick(answer("openaire") or [], title))

    def unless_found(self, pending: Future, title: Optional[str]) -> Optional[dict]:
        """Europe PMC's answer (pending), not waited for once a later step has an abstract: None then. In a run with
        the answers cached Europe PMC answers first and nothing changes; in a cold run its record is the reference's
        when it answers before the later steps have an abstract, as when it is the one source with one."""
        t0 = time.time()
        try:
            while not pending.done():
                if self.found(title):
                    return None
                wait([pending, *(f for f in self.asked.values() if not f.done())], return_when=FIRST_COMPLETED)
            return pending.result()
        finally:
            if time.time() - t0 > 0.01:
                trace_event("wait", "europepmc_record" if pending.done() else "europepmc_overtaken", t0)


def _doi_lookups(doi: str, later: Optional[_Later] = None) -> list:
    """(name, lookup) in the order the keyless chain tries them: Europe PMC, then OpenAlex. A record from the bulk search
    is in hand; when the bulk search or a live Europe PMC search has not answered in EPMC_HEDGE_S, OpenAlex is asked
    meanwhile and goes first if it has an abstract, so Europe PMC's answer is not waited for (the bulk search took 29 s
    and timed out at 30 s in 3 of the 30 cold bioRxiv runs of 2026-11-26, its lookups waiting 468 thread-seconds). If
    OpenAlex has none, the chain's later steps are asked meanwhile (`later`), and Europe PMC is waited for only until one
    of them has an abstract. A paper in PubMed (sources.pubmed_record) takes PubMed's record instead of Europe PMC's,
    which is the same record, and Europe PMC is not asked."""
    pm = sources.pubmed_record(doi)
    if pm:
        hit = {"status": "found", "doi": doi, "title": pm["title"], "abstract": pm["abstract"], "content_type": "abstract",
               **({"retracted": "pubmed"} if pm["retracted"] else {})}
        return [("pubmed_record", lambda: hit), ("openalex_abstract", lambda: _openalex_abstract(doi))]
    if sources.epmc_ready.is_set() and doi.lower() in sources.epmc_records:
        return [("europepmc_abstract", lambda: _europepmc_abstract(doi)), ("openalex_abstract", lambda: _openalex_abstract(doi))]
    from concurrent.futures import Future, TimeoutError as FutureTimeout
    pending = Future()
    ref, stage = getattr(trace_ctx, "ref", None), getattr(trace_ctx, "stage", None)

    def ask():
        trace_as(ref, stage)   # its requests count to the reference waiting on them
        pending.set_result(_europepmc_abstract(doi))
    threading.Thread(target=ask, daemon=True).start()
    try:
        epmc = pending.result(timeout=EPMC_HEDGE_S)
    except FutureTimeout:
        print(f"      [det] europepmc_abstract({doi!r}): no answer in {EPMC_HEDGE_S:.0f} s, asking OpenAlex meanwhile")
        oa = _openalex_abstract(doi)
        if oa and oa.get("abstract"):
            _epmc_unanswered.add(doi.lower())
            return [("openalex_abstract", lambda: oa), ("europepmc_abstract", pending.result)]
        if later is None:
            return [("europepmc_abstract", pending.result), ("openalex_abstract", lambda: oa)]
        later.start()

        def epmc_unless_found():
            hit = later.unless_found(pending, (oa or later.cr or {}).get("title"))
            if not pending.done():
                print(f"      [det] europepmc_abstract({doi!r}): a later source has an abstract, not waited for")
                _epmc_unanswered.add(doi.lower())
                later.overtaken = pending
            return hit
        return [("europepmc_abstract", epmc_unless_found), ("openalex_abstract", lambda: oa)]
    return [("europepmc_abstract", lambda: epmc), ("openalex_abstract", lambda: _openalex_abstract(doi))]


def retraction(doi: str) -> Optional[str]:
    """"europepmc" if Europe PMC's record (usually in hand from sources.europepmc_bulk or the abstract chain) marks the paper
    retracted: PubMed's "Retracted Publication" type or a "Retraction in" note. OpenAlex's is_retracted comes with its
    abstract lookup instead (_openalex_abstract): a separate OpenAlex call per reference drew 429s, which pause the
    host for the abstract lookups too (QC 2026-11-09). A network error counts as not retracted, and a DOI the abstract
    chain got no answer for is not asked again (it would wait out the same slow server). "pubmed" likewise from the
    PubMed record, when the paper has one (sources.pubmed_record), and Europe PMC is not asked."""
    pm = sources.pubmed_record(doi)
    if pm:
        return "pubmed" if pm["retracted"] else None
    if doi.lower() in _epmc_unanswered and doi.lower() not in sources.epmc_records:
        return None
    try:
        r = sources.europepmc_record(doi)
    except Exception:
        return None
    notes = ((r or {}).get("commentCorrectionList") or {}).get("commentCorrection") or []
    if r and ("Retracted Publication" in ((r.get("pubTypeList") or {}).get("pubType") or [])
              or any(c.get("type") == "Retraction in" for c in notes)):
        return "europepmc"
    return None


def _openalex_abstract(doi: str) -> Optional[dict]:
    """OpenAlex DOI lookup. Same contract as _europepmc_abstract:
    returns found+null-abstract when indexed but abstract is missing."""
    try:
        data = sources.openalex_work(doi)
    except Exception:
        return None
    if not data:
        return None
    return {
        "status": "found",
        "doi": (data.get("doi") or doi).replace("https://doi.org/", ""),
        "title": data.get("title"),
        "abstract": sources.reconstruct_abstract(data.get("abstract_inverted_index")),
        "content_type": "abstract",
        **({"retracted": "openalex"} if data.get("is_retracted") else {}),
    }


# OpenAIRE's shorter "descriptions" are stubs, not abstracts: "International audience", zbMATH's licence notice, a JATS
# teaser line (393 DOIs without an abstract in the jobs since 2026-11-01, 2026-11-12).
OPENAIRE_MIN_CHARS = 300


def _openaire_abstract(doi: str, title: Optional[str]) -> Optional[dict]:
    """OpenAIRE Graph API, keyless: DOI → {title, abstract} when a description fits the title. After PubMed: it holds
    abstracts the indexes withheld for closed Elsevier and Springer papers (removed from OpenAlex in November 2024),
    from repositories and the old Microsoft Academic Graph. 118 of the 393 DOIs above (47 of 152 Elsevier)."""
    return _openaire_pick(_openaire_records(doi), title)


def _openaire_records(doi: str) -> list:
    try:
        return sources.openaire_records(doi)
    except Exception:
        return []


def _openaire_pick(records: list, title: Optional[str]) -> Optional[dict]:
    """{title, abstract} from OpenAIRE's records of a DOI: the first description that fits the title, else None."""
    for rec in records:
        own = title or rec.get("mainTitle")
        for desc in rec.get("descriptions") or []:
            text = re.sub(r"^Abstract\s+", "", _strip_tags(desc) or "")
            if len(text) >= OPENAIRE_MIN_CHARS and _abstract_fits_title(own, text):
                return {"title": own, "abstract": text}
    return None


# Crossref records that share the cited article's title and authors but aren't the article.
_CROSSREF_NOT_ARTICLE_TYPES = {"component", "peer-review"}  # supplementary items, review reports
# A meeting abstract in a journal supplement carries its abstract number before the paper's title ("483 Association of
# COVID-19 inflammation with ...", "1013 Preoperative Nasopharyngeal Swab ..."): same authors, title and year, so it
# passes every other check (Crossref match, Europe PMC and OpenAlex title searches). QC 2026-11-09, 12,108 references
# (168 papers, the labelled set): 4 such matches in 3 papers, none of them the cited paper; 3 reach the paper with this
# rule. Years ("2017 ERS/ATS standards", the entry without the year) and short numbers ("18 F-FDG", the entry without
# the superscript) are real titles. Letter codes ("V5 Preoperative ...") are left alone: gene names open titles the same
# way ("XBP1 promotes ...").
_ABSTRACT_NUMBER_RE = re.compile(r"^(\d{3,4})\s+(\w+)")


def _meeting_abstract(title: str, ref_lower: str) -> bool:
    """A title opening with a 3- or 4-digit number that is not a year, which the entry does not print before the same
    word."""
    m = _ABSTRACT_NUMBER_RE.match(title)
    if not m or 1900 <= int(m.group(1)) <= 2099:
        return False
    return not re.search(rf"\b{m.group(1)}\s*{re.escape(m.group(2).lower())}", ref_lower)


_CORRECTION_TITLE_RE = re.compile(r"^\W*(author correction|correction|erratum|corrigendum|retraction|expression of concern)\b",
                                  re.I)


def _located(item: dict, ref_text: str) -> bool:
    """The record's volume and first page are both among the ref's numbers: "27, 704–709.e2 (2020)",
    "2010; 9:667-684". The record supplies what to look for, so no reference style has to be parsed."""
    volume = (item.get("volume") or "").strip().lower()
    page = re.split(r"[-–]", item.get("page") or "")[0].strip().lower()
    numbers = set(re.findall(r"[a-z]*\d+", ref_text.lower()))
    return bool(volume and page) and volume in numbers and page in numbers


def _first_author(item: dict) -> str:
    """Lower-case surname of the record's first author, or the organisation's name."""
    authors = item.get("author") or [{}]
    first = next((a for a in authors if a.get("sequence") == "first"), authors[0])
    return (first.get("family") or first.get("name") or "").lower()


def _surname_in(family: str, ref_lower: str) -> bool:
    """Crossref's family field can hold more than the surname: "B. Foody", "Williams Richard"."""
    return family in ref_lower or any(
        len(w) > 2 and w not in _NAME_PARTICLES and re.search(rf"\b{re.escape(w)}\b", ref_lower) for w in family.split())


def _crossref_pick(items: list, ref_text: str) -> Optional[dict]:
    """The record among Crossref's results that is the cited work, or None."""
    ref_lower = ref_text.lower()
    ref_years = {int(y) for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", ref_text)}
    matches = []
    for item in items:
        title = (item.get("title") or [""])[0]
        if item.get("type") in _CROSSREF_NOT_ARTICLE_TYPES:
            continue
        # Correction notices repeat the article's title and authors.
        if _CORRECTION_TITLE_RE.match(title) and not _CORRECTION_TITLE_RE.search(ref_text):
            continue
        if _meeting_abstract(title, ref_lower):
            continue
        year = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        year_ok = not ref_years or not year or any(abs(year - y) <= 1 for y in ref_years)
        located = _located(item, ref_text)
        if not _title_matches_ref(title, ref_text):
            # Title-less entries ("Y. I. Kim et al., Cell Host Microbe 27, 704 (2020)"): volume, first
            # page, first author and year together pin down one paper.
            author = _first_author(item)
            if (located and author and ref_years and year_ok
                    and re.search(rf"\b{re.escape(author)}\b", ref_lower)):
                matches.append(item)
            continue
        # Same-author papers on the same topic, and later editions of guidelines and
        # consortium reports (no authors to check), differ in year. A matching volume and
        # page means the year in the ref is the typo.
        if not year_ok and not located:
            continue
        # A title match alone also accepts papers *about* the cited work (news
        # items, commentaries): require a shared author surname when Crossref has authors.
        surnames = [a["family"].lower() for a in item.get("author", []) if a.get("family")]
        if surnames and not any(_surname_in(s, ref_lower) for s in surnames):
            continue
        # Without authors (organisations, consortia) a one-way title overlap is too loose —
        # "A Conceptual Framework for Interprofessional Teamwork" matched a WHO framework ref.
        # Also require most of the ref's own title to appear in the record's title.
        if not surnames and not located and not _title_matches_ref(
                _strip_journal_suffix(_extract_title_from_ref(ref_text)), title):
            continue
        matches.append(item)
    if not matches:
        return None
    # Crossref often ranks the preprint ("posted-content") above the published
    # version of the same paper — prefer the published one when both matched. The record
    # at the ref's volume and page beats a same-titled later edition.
    matches.sort(key=lambda m: (not _located(m, ref_text), m.get("type") == "posted-content"))
    return matches[0]


def _crossref_years(ref_text: str) -> Optional[tuple]:
    """The year range of the second search after a miss (the entry's last year ±1), None for an entry with no year."""
    years = [int(y) for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", ref_text)]
    return (years[-1] - 1, years[-1] + 1) if years else None


def _crossref_match(ref_text: str) -> Optional[dict]:
    """Match a raw reference string to a DOI via Crossref's bibliographic search.

    Returns {"doi", "title", "abstract"} for the record _crossref_pick accepts, or None. A ref
    with a year that finds nothing is searched once more within that year: "Diabetes care DC:
    2012 35(3): 556" otherwise returns that volume's comments rather than the paper. Only some
    Crossref records carry an abstract, and it comes as JATS XML — tags are stripped.
    """
    item = _crossref_pick(sources.crossref_search(ref_text), ref_text)
    years = _crossref_years(ref_text)
    if not item and years:
        item = _crossref_pick(sources.crossref_search(ref_text, years), ref_text)
    return _crossref_found(item)


def _crossref_found(item: Optional[dict]) -> Optional[dict]:
    """_crossref_match's answer for the record picked: {"doi", "title", "abstract"}, None for no record."""
    if not item:
        return None
    abstract = _strip_tags(item.get("abstract"))
    return {
        "doi": item["DOI"],
        "title": (item.get("title") or [""])[0],
        "abstract": abstract if abstract and len(abstract) > 50 else None,
    }


def _doi_org_scrape(doi: str, ref_number: int) -> Optional[dict]:
    """Last resort for a DOI: scrape doi.org. Publisher pages often embed the
    abstract in HTML even when no index has it."""
    doi_url = f"https://doi.org/{doi}"
    print(f"      [det] fetch_url({doi_url!r})")
    content = sources.page_text(doi_url)
    if not content.startswith("Error") and len(content) > 300 and not _is_error_page(content):
        return {
            "status": "found",
            "doi": doi,
            "title": doi_url,
            "abstract": content,
            "content_type": "abstract",
            "path": "deterministic",
            "ref_number": ref_number,
        }
    return None


def _abstract_by_doi(doi: str) -> Optional[dict]:
    """EuropePMC → OpenAlex → PubMed top-up for a DOI. Returns the first record found
    (abstract may be None when indexed without one), or None if no index has the DOI."""
    record = None
    for lookup in (_europepmc_abstract, _openalex_abstract):
        hit = lookup(doi)
        if hit and hit.get("abstract"):
            return hit
        record = record or hit
    if record:
        record["abstract"] = sources.pubmed_abstract(doi)
    return record


# PMC / PubMed / Europe PMC article URLs → Europe PMC search query for that record.
_ARTICLE_ID_RES = [
    (re.compile(r"/(PMC\d+)", re.I), lambda m: f"PMCID:{m.group(1).upper()}"),
    # pubmed.ncbi.nlm.nih.gov/N, and the older ncbi.nlm.nih.gov/pubmed/N and
    # sites/entrez?…list_uids=N that BMC reference lists link to
    (re.compile(r"(?:pubmed\.ncbi\.nlm\.nih\.gov/|ncbi\.nlm\.nih\.gov/pubmed/|list_uids=)(\d+)"),
     lambda m: f"EXT_ID:{m.group(1)} AND SRC:MED"),
    (re.compile(r"europepmc\.org/(?:article|abstract)/med/(\d+)", re.I), lambda m: f"EXT_ID:{m.group(1)} AND SRC:MED"),
]
_DOI_URL_RE = re.compile(r"doi\.org/(10\.\d{4,9}/[^\s?#]+)", re.I)
_PMID_URL_RE = re.compile(r"(?:pubmed\.ncbi\.nlm\.nih\.gov/|ncbi\.nlm\.nih\.gov/pubmed/|list_uids=|europepmc\.org/"
                          r"(?:article|abstract)/med/)(\d+)", re.I)


def _abstract_by_url(url: str) -> Optional[dict]:
    """Resolve a PMC/PubMed/Europe PMC/doi.org URL through the APIs instead of scraping it: a link to PubMed's record
    by PubMed's own record for its PMID, else (and a PMC link) by Europe PMC's search.

    Scraped PMC pages start with ~4000 chars of navigation ("Skip to main content…"),
    so the abstract is cut off; Europe PMC pages are a JavaScript stub. Returns the
    record (abstract may be None), or None when the URL isn't one of these or the
    lookup fails.
    """
    m = _DOI_URL_RE.search(url)
    if m:
        return _abstract_by_doi(m.group(1))
    m = _PMID_URL_RE.search(url)
    pm = m and sources.pubmed_by_pmid(m.group(1))
    if pm:   # Europe PMC's search answered this in 5 s or not at all in cold runs; PubMed's efetch is the record itself
        return {"status": "found", "doi": pm.get("doi"), "title": pm.get("title"), "abstract": pm.get("abstract"),
                "content_type": "abstract"}
    for rx, to_query in _ARTICLE_ID_RES:
        m = rx.search(url)
        if not m:
            continue
        try:
            results = sources.europepmc_search(to_query(m), 1)
        except Exception:
            return None
        if not results:
            return None
        r = results[0]
        return {
            "status": "found",
            "doi": r.get("doi"),
            "title": _strip_tags(r.get("title")),
            "abstract": _strip_tags(r.get("abstractText")),
            "content_type": "abstract",
        }
    return None


# An arXiv paper's id in its link or entry ("arxiv.org/abs/1910.10683", "arXiv preprint arXiv:2002.06177"): its DOI is
# 10.48550/arXiv.<id>, which OpenAlex holds with the abstract. As a link it was read as a web page, its menus and all,
# and the model mostly called the page not the paper (an RAG paper: 15 of its 18 arXiv references printed without a DOI had no abstract, 2026-12-13).
_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})|\barXiv[:\s]+(?:preprint\s+)?(?:arXiv:\s*)?(\d{4}\.\d{4,5})",
                          re.I)


def _ref_doi(ref_entry: dict) -> Optional[str]:
    """The ref's DOI, or one written as a URL without doi.org: "https://10.1016/j.cell.2020.08.012", else the DOI the
    citing paper's reference list in Crossref gives it (listed_doi), else an arXiv id's DOI."""
    bare = re.match(r"https?://(10\.\d{4,9}/\S+)", ref_entry.get("url") or "")
    arxiv = ref_entry.get("arxiv", True) and _ARXIV_ID_RE.search(f"{ref_entry.get('url') or ''} {ref_entry.get('ref_text') or ''}")
    return (ref_entry.get("doi") or (bare.group(1) if bare else None) or ref_entry.get("listed_doi")
            or ref_entry.get("matched_doi") or (f"10.48550/arXiv.{arxiv.group(1) or arxiv.group(2)}" if arxiv else None))


# ---------------------------------------------------------------------------
# The citing paper's own reference list in Crossref
# ---------------------------------------------------------------------------
# A published paper's Crossref record usually lists its references, most with a DOI the publisher deposited or
# Crossref matched. One lookup of the citing paper (a single record: Crossref's 10 a second, not the 3 of a search)
# then gives the DOI of most references printed without one, instead of a search each. On the five cold
# Citation-Integrity citing papers (2026-11-24) the lists held a DOI for 309 of 330 references; the searches gave 305.
# A listed DOI is used as a printed one: its record must fit the printed entry (_fits_printed), else the entry's text
# is searched as before (_printed_doi_instead).

LISTED_MIN = 0.6     # share of the listed reference's words found in the printed entry
_LISTED_TOKEN_RE = re.compile(r"[a-z]{3,}|\d{2,}")


def _listed_text(item: dict) -> str:
    return item.get("unstructured") or " ".join(str(item.get(k) or "") for k in (
        "author", "article-title", "journal-title", "volume-title", "series-title", "year", "volume", "first-page"))


def _pair_listed(entries: dict, items: list) -> dict:
    """Printed entries (ref number → entry) paired with the listed references that carry a DOI: each listed reference
    to the entry holding the largest share of its words (at least LISTED_MIN, and 3 words), best pairs first, each
    used once. Ref number → lower-case DOI."""
    tokens = lambda text: set(_LISTED_TOKEN_RE.findall(text.lower()))
    printed = {n: tokens(e.get("ref_text") or "") for n, e in entries.items()}
    pairs = []
    for j, item in enumerate(items):
        listed = tokens(_listed_text(item))
        if not item.get("DOI") or len(listed) < 3:
            continue
        for n, words in printed.items():
            shared = len(words & listed)
            if shared >= 3 and shared / len(listed) >= LISTED_MIN:
                pairs.append((shared / len(listed), shared, n, j))
    out, used = {}, set()
    for _, _, n, j in sorted(pairs, reverse=True):
        if n not in out and j not in used:
            out[n] = items[j]["DOI"].lower()
            used.add(j)
    return out


def listed_dois(paper_doi: str, entries: dict) -> dict:
    """DOIs for the entries that print none, from the citing paper's reference list in Crossref: ref number → DOI.
    Empty when the paper has no DOI, Crossref lists no references for it, or the lookup fails."""
    if not paper_doi:
        return {}
    message = sources.crossref_work(paper_doi)
    if message is None:
        return {}
    items = message.get("reference") or []
    todo = {n: e for n, e in entries.items() if not _ref_doi(e)}
    out = _pair_listed(todo, items)
    # A list of DOIs with no text (World J Hepatol: {"key": "B2", "DOI": ...}) pairs by position when it holds as many
    # references as the paper prints: the n-th listed to the n-th printed
    ordered = sorted(entries, key=lambda n: int(n) if str(n).isdigit() else 10 ** 6)
    if len(items) == len(ordered):
        used = set(out.values())
        for n, item in zip(ordered, items):
            doi = (item.get("DOI") or "").lower()
            if doi and n in todo and n not in out and doi not in used and len(_LISTED_TOKEN_RE.findall(_listed_text(item).lower())) < 3:
                out[n] = doi
                used.add(doi)
    return out


# ---------------------------------------------------------------------------
# Entries without a DOI: PubMed's title search, one request per 50 entries
# ---------------------------------------------------------------------------
# A draft prints no DOIs and has no reference list in Crossref, so each entry took a Crossref search, and Crossref
# answers about one search a second (sources.CROSSREF_MIN_GAP_S): in the 30 cold bioRxiv runs of 2026-11-24 the
# searches were 86% of the time from the first request to the last. PubMed takes many searches in one request. Each
# entry gives a clause, a few words of its title and its year; the records that come back are matched to the entries
# as Crossref's are (_crossref_pick: the title, an author, the year), and a matched DOI is used as a printed one, so its
# record must fit the entry or the entry is searched in Crossref after all. Entries with no match are searched as
# before. PubMed, not Europe PMC (which holds more): Europe PMC timed out on 43% of its searches on 2026-11-24 and
# answered 503 on 2026-11-26, and this step stands before every draft's fetches.

TITLE_CLAUSE_WORDS = 4   # title words a clause asks for, in order (more fail on a word broken at a line end)
_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_AFTER_YEAR_RE = re.compile(r"\(?(1[89]\d\d|20\d\d)[a-z]?\)?[.,:]?\s+(.+)")
_PAREN_YEAR_RE = re.compile(r"\((1[89]\d\d|20\d\d)[a-z]?\)")
_QUOTED_RE = re.compile(r"[‘“\"]([^’”\"]+)[’”\"]")


def _clause_title(ref_text: str) -> tuple:
    """(title, year) of an entry for the clause. A title in quotes (IEEE, biblatex: “A novel video ...,”, ‘The effect
    of ...’) is the quoted part, where _extract_title_from_ref takes an author with it ("S. Bhatt et al. ‘The effect");
    not after a year, where the quotes are more likely a title within the title ("2013. Taxon Categories ...: A Comment
    on Šizling et al., “Between Geometry and Biology ...”").
    Author-year styles print the year between the authors and the title ("Li L, Roos DS. 2003. OrthoMCL: ...", "Han, Z.
    (2003). Myogenic ...", "Wells, R. M. G., 2005 Blood-Gas ..."), where _extract_title_from_ref finds only the year: the
    title is then what follows the first year, to its first full stop. Otherwise the title _extract_title_from_ref
    finds. The year, but for author-year entries, is the last one in parentheses, else the entry's last: an ISSN
    ("issn: 2041-1723") or the pages ("1870–1874") after the year otherwise gave the clause a year off by decades
    (323980v1 of the 30 cold bioRxiv runs of 2026-11-26: 39 of its 41 entries searched quote their title, and the
    clauses so made find 10 more of them in PubMed, each the DOI Crossref found)."""
    years = _PAREN_YEAR_RE.findall(ref_text) or _YEAR_RE.findall(ref_text)
    year = int(years[-1]) if years else None
    quoted = max((m for m in _QUOTED_RE.finditer(ref_text) if not _YEAR_RE.search(ref_text[:m.start()])),
                 key=lambda m: len(m.group(1)), default=None)
    if quoted and len(re.findall(r"[A-Za-z]{4,}", quoted.group(1))) >= 3:
        return quoted.group(1), year
    m = _AFTER_YEAR_RE.search(ref_text)
    if m and len(re.findall(r"[A-Za-z]{4,}", m.group(2).split(". ")[0])) >= 3:
        return m.group(2).split(". ")[0], int(m.group(1))
    return _extract_title_from_ref(ref_text), year


def _title_clause(ref_text: str) -> Optional[str]:
    """A PubMed query for the entry: its title's first TITLE_CLAUSE_WORDS words of 4+ letters (ASCII letters only,
    no stop words) and its year ±1; None when the title gives fewer than 3."""
    title, year = _clause_title(ref_text)
    words = [w for w in re.findall(r"(?<![\w-])[A-Za-z]{4,}(?![\w-])", title) if w.lower() not in _TITLE_STOP]
    if len(words) < 3:
        return None
    terms = [f"{w}[ti]" for w in words[:TITLE_CLAUSE_WORDS]] + ([f"{year - 1}:{year + 1}[dp]"] if year else [])
    return "(" + " AND ".join(terms) + ")"


def _pubmed_item(record: dict) -> dict:
    """A PubMed record (sources._pubmed_parse) as the Crossref item _crossref_pick reads; a preprint as posted-content,
    which it ranks below the published paper."""
    return {"DOI": record.get("doi"), "title": [record.get("title") or ""],
            "author": [{"family": a} for a in record.get("authors") or [] if a],
            "issued": {"date-parts": [[record.get("year")]]}, "volume": record.get("volume"), "page": record.get("pages"),
            "type": "posted-content" if record.get("preprint") else "journal-article"}


def _pair_titles(entries: dict, records: list) -> dict:
    """Ref number → (lower-case DOI, its record): for each entry, the record _crossref_pick accepts among those whose
    title fits it, in the order Crossref's relevance would give: the best-fitting title first, then the year nearest
    the entry's (_crossref_pick keeps that order among equals). Records without a DOI take part, and an entry whose
    pick has none gets nothing: else the next-best title wins (on the 30 cold bioRxiv drafts, an entry for a 1998
    review, whose PubMed record has no DOI, took a book chapter by the same author; the ADA's 2010 classification took
    the 2011 edition, PubMed listing the newest first)."""
    items = [_pubmed_item(r) for r in records]
    words = lambda text: set(re.findall(r"[^\W\d_]{3,}", text.lower()))
    titles = [words(it["title"][0]) for it in items]
    out = {}
    for n, e in entries.items():
        text = e.get("ref_text") or ""
        have, years = words(text), [int(y) for y in _YEAR_RE.findall(text)]
        off = lambda i: min((abs(records[i]["year"] - y) for y in years), default=0) if records[i].get("year") else 9
        fits = [(len(t & have) / len(t), i) for i, t in enumerate(titles) if t and len(t & have) / len(t) >= 0.6]
        order = [i for _, i in sorted(fits, key=lambda f: (-f[0], off(f[1])))]
        pick = _crossref_pick([items[i] for i in order], text)
        if pick and pick["DOI"]:
            out[n] = (pick["DOI"].lower(), next(records[i] for i in order if items[i] is pick))
    return out


def title_dois(entries: dict) -> dict:
    """DOIs for the entries the chain would search in Crossref (no DOI, _searched), from PubMed's title search: ref
    number → DOI. Empty when no entry gives a clause or the search fails. The matched records are PubMed's records of
    those DOIs (sources.pm_records), so the abstract chain asks nothing more for them; not for a DOI another entry
    prints (the same paper listed twice), which the bulk index lookup asks for as before."""
    todo = {n: e for n, e in entries.items() if not _ref_doi(e) and _searched(e)}
    clauses = {n: _title_clause(e["ref_text"]) for n, e in todo.items()}
    asked = sorted({c for c in clauses.values() if c})
    if not asked:
        return {}
    pairs = _pair_titles({n: todo[n] for n, c in clauses.items() if c}, sources.pubmed_title_search(asked))
    printed = {_ref_doi(e).lower() for e in entries.values() if _ref_doi(e)}
    for doi, record in pairs.values():
        if doi not in printed:
            sources.pm_records.setdefault(doi, record)
    return {n: doi for n, (doi, _) in pairs.items()}


# ---------------------------------------------------------------------------
# Crossref's searches, started ahead of the chains
# ---------------------------------------------------------------------------
# The entries no DOI is found for before the fetches are searched in Crossref one at a time, about one a second
# (sources.CROSSREF_MIN_GAP_S). In the chain a search started only when a fetch thread reached its entry: in the 30
# cold bioRxiv runs of 2026-11-26 the first search went out 9 to 20 s into the fetches in 3 papers, and the searches
# ran 1.7 to 2.9 s apart in 5 more, the fetch threads busy elsewhere. They start at once instead, in citation order, in
# CROSSREF_LANE threads of their own; the chain takes each entry's answer when it gets there (_crossref_matched).

CROSSREF_LANE = 2   # threads: the pace, not the threads, sets the rate; 2 keep one search waiting while one is out
_crossref_ahead: dict = {}   # ref_text → Future of its _crossref_match, this paper's
# The second, year-filtered search after a miss found 4 of 89 in the 30 cold bioRxiv runs of 2026-11-26 (kept, Mikko
# 2026-11-26), and it went out straight after its first, ahead of the other entries' first searches, which find most.
# It waits in the lane until every first search has gone. An entry with no URL that both searches miss ends in Europe
# PMC's title search (fetch_deterministic_keyless), which in those runs timed out at 10 s 44 times at the end of its
# chain, the last request of the reference: it starts at the first miss instead (_title_ahead), beside the second
# search, and the chain takes its answer (_title_searched).
_title_ahead: dict = {}      # ref_text → Future of its _europepmc_by_title, started at its first Crossref miss


def _will_search(ref_entry: dict) -> bool:
    """fetch_deterministic_keyless will search Crossref for the entry: no DOI, 10+ letters or a URL, _searched."""
    text = ref_entry.get("ref_text") or ""
    return (not _ref_doi(ref_entry) and bool(ref_entry.get("url") or sum(c.isalpha() for c in text) >= 10)
            and _searched(ref_entry))


def _in_background(fn, *args) -> Future:
    """fn(*args) in a thread of its own, its requests counted to the reference and stage of the caller's thread."""
    done, ref, stage = Future(), getattr(trace_ctx, "ref", None), getattr(trace_ctx, "stage", None)

    def go():
        trace_as(ref, stage)
        try:
            done.set_result(fn(*args))
        except Exception as e:
            done.set_exception(e)
    threading.Thread(target=go, daemon=True).start()
    return done


def crossref_ahead(entries: dict) -> None:
    """Start the Crossref matches of the entries (ref number → entry, in the order the fetches take them) that the
    chain will search, CROSSREF_LANE at a time: every first search, in that order, then the second searches of the
    entries the first missed. It returns at once."""
    _crossref_ahead.clear()
    _title_ahead.clear()
    todo = [(n, e["ref_text"], bool(e.get("url"))) for n, e in entries.items() if _will_search(e)]
    lane, order = queue.PriorityQueue(), itertools.count()   # (0 first search | 1 second, order, job)

    def first(n, text, url, done):
        trace_as(int(n) if str(n).isdigit() else n, "abstract")   # its requests count to the reference
        try:
            item, years = _crossref_pick(sources.crossref_search(text), text), _crossref_years(text)
            if not item and not url:
                _title_ahead[text] = _in_background(_europepmc_by_title, text)
            if item or not years:
                done.set_result(_crossref_found(item))
            else:
                lane.put((1, next(order), lambda: second(n, text, years, done)))
        except Exception as e:
            done.set_exception(e)

    def second(n, text, years, done):
        trace_as(int(n) if str(n).isdigit() else n, "abstract")
        try:
            done.set_result(_crossref_found(_crossref_pick(sources.crossref_search(text, years), text)))
        except Exception as e:
            done.set_exception(e)

    for n, text, url in todo:
        if text not in _crossref_ahead:
            done = _crossref_ahead[text] = Future()
            lane.put((0, next(order), lambda n=n, text=text, url=url, done=done: first(n, text, url, done)))

    def work():
        # a job a thread has in hand can only add a second search, which that thread then takes: none is left over
        while True:
            try:
                _, _, job = lane.get_nowait()
            except queue.Empty:
                return
            job()
    for _ in range(min(CROSSREF_LANE, len(todo))):
        threading.Thread(target=work, name="crossref", daemon=True).start()


def _crossref_matched(ref_text: str) -> Optional[dict]:
    """_crossref_match's answer for the entry: the one started ahead (crossref_ahead), waited for, else asked now."""
    ahead = _crossref_ahead.get(ref_text)
    if ahead is None:
        return _crossref_match(ref_text)
    if not ahead.done():
        t0 = time.time()
        ahead.exception()
        trace_event("wait", "crossref_ahead", t0)
    return ahead.result()


def _title_searched(ref_text: str) -> Optional[dict]:
    """_europepmc_by_title's answer for the entry: the one started at its first Crossref miss (crossref_ahead), else
    asked now."""
    ahead = _title_ahead.get(ref_text)
    if ahead is None:
        return _europepmc_by_title(ref_text)
    if not ahead.done():
        t0 = time.time()
        ahead.exception()
        trace_event("wait", "europepmc_title_ahead", t0)
    return ahead.result()


def prefill(entries: list, wait: bool = True) -> None:
    """What can be asked for a whole paper before the per-ref chain runs (keyless path). wait=False: in the
    background; Europe PMC record lookups wait for it, everything else (Crossref matching, URLs) goes on meanwhile."""
    dois = [_ref_doi(e) for e in entries]
    sources.forget_failed_lookups()

    def bulk():
        global prefill_s
        trace_as(None, "prefill")
        t = time.time()
        try:
            try:
                sources.index_records(dois)
            finally:
                sources.index_ready.set()
            sources.europepmc_bulk([d for d in dois if d and not sources.pm_records.get(d.lower())])
        finally:
            prefill_s = round(time.time() - t, 1)
            sources.epmc_ready.set()
    sources.epmc_ready.clear()
    sources.index_ready.clear()
    if wait:
        bulk()
    else:
        threading.Thread(target=bulk, name="prefill", daemon=True).start()


prefill_s = 0.0   # the last prefill's bulk search, seconds (verify_summary.json timing)


def _fits_printed(record: Optional[dict], ref_entry: dict) -> bool:
    """A DOI's record against the reference as the paper prints it. A subtitle the citation drops is allowed
    ("It might not make a big DIF" for "It Might Not Make a Big DIF: Improved Differential Test Functioning ...")."""
    title, text = (record or {}).get("title"), ref_entry.get("ref_text")
    return not (title and text) or _title_matches_ref(title, text) or _title_matches_ref(title.split(":")[0], text)


def _printed_doi_instead(ref_entry: dict, doi: str) -> Optional[dict]:
    """The paper printed a DOI whose record is another paper, or none: 3 of 209 DOI refs on 20 test papers
    (a hormone-assay paper for a CPET study). The entry's text is matched instead; None keeps the DOI's result."""
    print(f"      [det] {doi!r} does not fit the printed entry; matching its text instead")
    alt = fetch_deterministic_keyless({**ref_entry, "doi": None, "url": None, "listed_doi": None, "matched_doi": None,
                                       "arxiv": False})   # the arXiv id is in the text: _ref_doi would give it again
    if alt and alt.get("status") == "found" and (alt.get("doi") or "").lower() != doi.lower():
        return alt
    return None


def fetch_deterministic_keyless(ref_entry: dict) -> Optional[dict]:
    """
    The abstract chain, built around the sources that work without an API key:
      no DOI → Crossref bibliographic match → DOI
      DOI    → EuropePMC → OpenAlex DOI lookup → PubMed → Crossref abstract → OpenAIRE
      URL    → fetch directly
      text   → Europe PMC title search
    """
    doi = _ref_doi(ref_entry)
    url = ref_entry.get("url")
    ref_text = ref_entry.get("ref_text")
    ref_number = ref_entry["ref_number"]

    if not doi and not url:
        alpha_count = sum(1 for c in (ref_text or "") if c.isalpha())
        if alpha_count < 10:
            return {
                "status": "not_found",
                "ref_number": ref_number,
                "path": "deterministic",
                "skip_reason": "insufficient_ref_text",
            }

    cr = None
    if not doi and _searched(ref_entry):
        print(f"      [det] crossref_match({ref_text[:70]!r})")
        cr = _crossref_matched(ref_text)
        if cr:
            doi = cr["doi"]
        else:
            pmid = re.search(r"PMID:?\s*(\d{6,})", ref_text)
            hit = pmid and _abstract_by_url(f"https://pubmed.ncbi.nlm.nih.gov/{pmid.group(1)}")
            if hit:
                print(f"      [det] resolved PMID {pmid.group(1)} via API")
                return {**hit, "path": "deterministic", "ref_number": ref_number}

    if doi:
        # First source that has the paper at all — kept so a paper that is indexed
        # but has no abstract anywhere ends as no_abstract, not LLM fallback.
        record = None
        later = _Later(doi, cr, ref_text)
        for name, lookup in _doi_lookups(doi, later):
            print(f"      [det] {name}({doi!r})")
            hit = lookup()
            if hit and hit.get("abstract") and not _abstract_fits_title(hit.get("title"), hit["abstract"]):
                print(f"      [det] {name}: abstract does not fit the title, dropped")
                hit = {**hit, "abstract": None}
            if hit and hit.get("abstract"):
                alt = None if cr or _fits_printed(hit, ref_entry) else _printed_doi_instead(ref_entry, doi)
                return alt or {**hit, "path": "deterministic", "ref_number": ref_number}
            record = record or hit

        later.start()   # neither has an abstract: the rest of the chain at once, its answers taken in order
        abstract = None
        if not sources.pm_records.get(doi.lower()):   # PubMed's record was the first lookup
            print(f"      [det] pubmed_abstract({doi!r})")
            abstract = later.get("pubmed", sources.pubmed_abstract, doi)
        abstract = abstract or (cr or {}).get("abstract")
        if not abstract and cr:
            # The Crossref DOI can be a variant no index has an abstract for
            # (conference abstract, correspondence) while the title search finds the paper.
            print(f"      [det] europepmc_title({ref_text[:70]!r})")
            epmc = later.get("title", _europepmc_by_title, ref_text)
            if epmc is not None:
                return {**epmc, "path": "deterministic", "ref_number": ref_number}
        if not abstract:
            print(f"      [det] openaire_abstract({doi!r})")
            hit = _openaire_pick(later.get("openaire", _openaire_records, doi), (record or cr or {}).get("title"))
            if hit:
                abstract, record = hit["abstract"], record or hit
        if (not abstract or not (record or cr)) and later.overtaken is not None:
            # Europe PMC was overtaken by a later step, and the chain has no abstract, or one with no record to carry it
            # (084913v1 ref 19 in the b2c and b2d cold runs: PubMed by DOI had the abstract, but with Europe PMC not
            # waited for and no OpenAlex record the chain fell through to the doi.org scrape and ended not_found, while
            # Europe PMC's bulk search held the record): wait for it after all.
            epmc = later.overtaken.result()
            if epmc and epmc.get("abstract") and _abstract_fits_title(epmc.get("title"), epmc["abstract"]):
                alt = None if cr or _fits_printed(epmc, ref_entry) else _printed_doi_instead(ref_entry, doi)
                return alt or {**epmc, "path": "deterministic", "ref_number": ref_number}
            record = record or epmc

        if record or cr:
            alt = None if cr or _fits_printed(record, ref_entry) else _printed_doi_instead(ref_entry, doi)
            return alt or {
                "status": "found",
                "doi": doi,
                "title": (record or cr).get("title"),
                "abstract": abstract,
                "content_type": "abstract",
                "path": "deterministic",
                "ref_number": ref_number,
            }
        scraped = _doi_org_scrape(doi, ref_number)
        if not cr and ref_entry.get("ref_text") and (scraped or {}).get("status") != "found":
            # nothing at the printed DOI ("10.1016/j.jacc.2010.03.080.Differential": a PDF link took the next word)
            return _printed_doi_instead(ref_entry, doi) or scraped
        return scraped

    if url:
        # PubMed / PMC / doi.org links: the indexed record, not the scraped page
        hit = _abstract_by_url(url)
        if hit:
            print(f"      [det] resolved {url!r:.70} via API")
            return {**hit, "path": "deterministic", "ref_number": ref_number}
        print(f"      [det] fetch_url({url!r})")
        content = sources.page_text(url)
        if content.startswith("Error") or _is_error_page(content):
            return {
                "status": "url_unavailable",
                "url": url,
                "reason": content[:200] if content.startswith("Error") else "error page",
                "content_type": None,
                "path": "deterministic",
                "ref_number": ref_number,
            }
        return {
            "status": "found",
            "doi": None,
            "title": url,
            "abstract": content,
            "content_type": "webpage",
            "path": "deterministic",
            "ref_number": ref_number,
        }

    if ref_text:
        print(f"      [det] europepmc_title({ref_text[:70]!r})")
        epmc = _title_searched(ref_text)
        if epmc is not None:
            return {**epmc, "path": "deterministic", "ref_number": ref_number}

    return None  # fetch_ref reports not_found


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def fetch_ref(ref_entry: dict) -> dict:
    """Abstract for one ref via the keyless chain; a miss is not_found.
    (The LLM agent fallback was removed 2026-10-29: ~14% of its abstracts were another paper.)"""
    ref_number = ref_entry["ref_number"]
    result = fetch_deterministic_keyless(ref_entry)
    if result is None:
        return {"status": "not_found", "ref_number": ref_number, "path": "deterministic",
                "reason": "no deterministic source found the reference"}
    result.setdefault("ref_number", ref_number)
    if ref_entry.get("listed_doi") and (result.get("doi") or "").lower() == ref_entry["listed_doi"]:
        result["doi_from"] = "reference_list"   # the citing paper's list in Crossref, not a search (listed_dois)
    elif ref_entry.get("matched_doi") and (result.get("doi") or "").lower() == ref_entry["matched_doi"]:
        result["doi_from"] = "title_search"     # PubMed's title search for the entries (title_dois), not Crossref's
    citing = (ref_entry.get("citing_doi") or "").lower()
    if citing and result.get("status") == "found" and (result.get("doi") or "").lower() == citing:
        # a paper does not cite itself: a title-alike entry (a manual or report by the same authors) matched the citing
        # paper, which Crossref holds too (BLT.09.067231: two WHODAS entries, 2026-11-09)
        print(f"      [det] ref {ref_number}: matched the citing paper itself ({citing}), dropped")
        return {"status": "not_found", "ref_number": ref_number, "path": "deterministic",
                "reason": "matched the citing paper itself", "doi": None}
    if result.get("content_type") == "abstract" and not _abstract_fits_title(result.get("title"), result.get("abstract")):
        result["abstract"] = None   # another document's abstract: no_abstract, not a check against the wrong text
        result["abstract_dropped"] = "does not fit the title"
    notice = result.get("status") == "found" and _CORRECTION_TITLE_RE.match(result.get("title") or "")
    if notice:
        # the reference is the notice, not the article: the paper prints its DOI or entry (QC 2026-11-09: 4 references
        # on 124 papers, 3 with "Author Correction:" in the printed entry); the report says so
        result["notice"] = notice.group(1).lower()
    if result.get("status") == "found" and result.get("doi") and not result.get("retracted"):
        marked = retraction(result["doi"])
        if marked:
            result["retracted"] = marked
    if result.get("retracted"):
        print(f"      [det] ref {ref_number}: {result.get('doi')} is marked retracted ({result['retracted']})")
    return result

