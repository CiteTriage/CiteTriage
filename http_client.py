"""
http_client.py — the HTTP layer under every fetch: the contact address and OpenAlex key, the requests-cache install,
per-host backoff (patched into HTTPAdapter.send on import), one kept connection pool, and the fetch trace.
"""

import os
import threading
import time
import requests
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit
from requests.adapters import HTTPAdapter
from urllib3.exceptions import ProtocolError

PLACEHOLDER_EMAIL = "semanticcite@local.test"


def _contact_email() -> str:
    """The address sent to Crossref, OpenAlex and Unpaywall as this client's contact: CITECHECK_EMAIL, else the first
    line of contact_email.txt beside this file (git-ignored), else a placeholder. Crossref counts its polite pool's rate
    limit per address (21 July 2026) and asks for one that works; it writes only about a problem with the traffic."""
    address = os.environ.get("CITECHECK_EMAIL", "").strip()
    path = Path(__file__).parent / "contact_email.txt"
    if not address and path.exists():
        address = next(iter(path.read_text(encoding="utf-8").split()), "")
    return address or PLACEHOLDER_EMAIL


CONTACT_EMAIL = _contact_email()


def _openalex_key() -> str:
    """OpenAlex API key: CITECHECK_OPENALEX_KEY, else the first line of openalex_key.txt beside this file (git-ignored),
    else none, and OpenAlex is asked keyless as before. A free key (an account at openalex.org, settings/api) gives $1
    of usage a day and 30 requests a second, against $0.10 keyless; lookups by DOI cost nothing either way, a filter
    call $0.0001 (2026-11-24). Sent as a header by _guarded_send only to api.openalex.org, so it is in no URL, cache
    key, log or job file."""
    key = os.environ.get("CITECHECK_OPENALEX_KEY", "").strip()
    path = Path(__file__).parent / "openalex_key.txt"
    if not key and path.exists():
        key = next(iter(path.read_text(encoding="utf-8").split()), "")
    return key


OPENALEX_KEY = _openalex_key()


# → http_cache.sqlite; CITECHECK_HTTP_CACHE names another file (a cold speed run starts an empty one)
HTTP_CACHE = os.environ.get("CITECHECK_HTTP_CACHE") or str(Path(__file__).parent / "http_cache")
HTTP_CACHE_DAYS = 30
# Responses larger than this are not stored (2026-11-09: the file had grown to 3.2 GB; 113 responses over 5 MB, mostly
# high-resolution publisher PDFs up to 62 MB, were 45% of it). They are fetched again when a paper is rerun.
HTTP_CACHE_MAX_BYTES = 5_000_000


EPMC_BULK_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


def _cacheable(response) -> bool:
    # no content: the cache's own 504 for an only_if_cached miss (cached), which is never stored. The POSTs kept are
    # the searches that stand for many GETs, keyed by their body: Europe PMC's bulk search (europepmc_bulk; a warm run
    # of a paper whose references all print a DOI waited on it every time, 7 to 50 s for 303 DOIs, with the single-DOI
    # searches it replaces cached) and PubMed's title search (pubmed_title_search). An esearch answer that is only its
    # backend's "ERROR" (a 200) is not kept: a warm run would read the failure again
    request = getattr(response, "request", None)
    url = str(getattr(request, "url", ""))
    if request is not None and request.method == "POST" and not url.startswith((EPMC_BULK_URL, PUBMED_ESEARCH_URL)):
        return False
    if url.startswith(PUBMED_ESEARCH_URL) and b'"ERROR"' in (response.content or b"")[:500]:
        return False
    return len(response.content or b"") <= HTTP_CACHE_MAX_BYTES


def _cache_key(request, **kwargs) -> str:
    """requests-cache's key for the request as sent with the placeholder address, so a contact address set later keeps
    the cached answers (Crossref, OpenAlex and Unpaywall take it as a URL parameter)."""
    from requests_cache import create_key
    from urllib.parse import quote_plus
    if CONTACT_EMAIL != PLACEHOLDER_EMAIL and request.url:
        request = request.copy()
        request.url = request.url.replace(quote_plus(CONTACT_EMAIL), quote_plus(PLACEHOLDER_EMAIL))
    return create_key(request, **kwargs)


def enable_http_cache() -> None:
    """Cache GET responses from the lookup APIs and fetched pages across runs.

    Job dirs only cache per job, so re-running a paper (baselines) or checking papers
    that cite the same works re-fetches everything and hits rate limits. This installs
    requests-cache globally: 200/404 responses up to HTTP_CACHE_MAX_BYTES are stored in
    http_cache.sqlite for HTTP_CACHE_DAYS; 429s and other errors are never stored. The
    local servers (llama.cpp, SearXNG) are excluded. Expired responses are deleted at
    each start, so the file holds about HTTP_CACHE_DAYS of use (SQLite reuses the freed
    space; it does not shrink the file). Delete the file to start fresh.
    """
    import requests_cache
    requests_cache.install_cache(
        HTTP_CACHE,
        backend="sqlite",
        expire_after=HTTP_CACHE_DAYS * 86400,
        allowable_codes=(200, 404),
        allowable_methods=("GET", "POST"),   # POST: the bulk search only (_cacheable)
        urls_expire_after={"localhost*": requests_cache.DO_NOT_CACHE, "127.0.0.1*": requests_cache.DO_NOT_CACHE},
        filter_fn=_cacheable,
        key_fn=_cache_key,
    )
    cache = requests_cache.get_cache()
    cache.delete(expired=True, vacuum=False)
    # requests-cache 1.3.3 reads through one SQLite connection shared by every thread, without a lock, and a read beside
    # another now and then misses an entry that is there (the fetch replay: 209379v1 ref 53, 1 run in 4): a warm run
    # asked the network again. Reads take the lock its writes hold; a read is about a millisecond.
    get_response, lock = cache.get_response, cache.responses._lock

    def locked_get_response(*args, **kwargs):
        with lock:
            return get_response(*args, **kwargs)
    cache.get_response = locked_get_response


def cached(url: str, **kwargs) -> Optional[requests.Response]:
    """The HTTP cache's response to this GET, or None (not cached, or no cache): nothing is sent."""
    import requests_cache
    if not requests_cache.is_installed():
        return None
    resp = requests.get(url, only_if_cached=True, **kwargs)
    return None if resp.status_code == 504 else resp   # the cache's own answer to a miss (only 200 and 404 are stored)


# ---------------------------------------------------------------------------
# Per-host backoff
# ---------------------------------------------------------------------------
# Every call site fails fast on a 429 and falls through to the next source, but without
# memory across requests the 4 prefetch workers kept asking a rate-limited or down host
# for every ref. This guard sits at the HTTP-adapter level (below requests-cache, so
# cache hits are still served): after a 429/503, or BACKOFF_CONN_FAILS connection
# failures in a row, the host is paused for its Retry-After or BACKOFF_FIRST_S, doubling
# on each repeat up to BACKOFF_MAX_S; a success resets it. While paused, requests to the
# host get a synthetic 429 without touching the network, which callers already treat as
# a miss. localhost (llama.cpp, SearXNG) is exempt.

BACKOFF_FIRST_S = 30
# Crossref is paced (_crossref_pace), so its 429 is a brief overrun, not an overloaded host: a 30 s pause held every
# reference without a DOI (13 pauses in a 71-reference paper on 2026-11-23, 11 min for 69 citations)
BACKOFF_FIRST_S_HOST = {"api.crossref.org": 2}
BACKOFF_MAX_S = 600
BACKOFF_CONN_FAILS = 3
# NCBI allows 3 requests a second without a key. One PubMed call at a time (sources._pubmed_slot) does not keep to it:
# with the later steps asked together (fetch_papers._Later) the b2d_20261126 cold run drew 5 refusals that paused the
# host and skipped 157 requests (19 in b2b). Spaced here, below the cache, so a cached answer never waits.
HOST_MIN_GAP_S = {"eutils.ncbi.nlm.nih.gov": 0.35}
_host_turn = threading.Lock()
_host_next: dict = {}
PAUSED_REASON = "host paused (backoff)"   # the synthetic 429 of a paused host
# ---------------------------------------------------------------------------
# Fetch trace: what each fetch thread spent its time on (fetch_trace.jsonl in the job, report.py --fetch-trace)
# ---------------------------------------------------------------------------
# One event per request sent (host, path without query, answer, seconds) and per wait (Crossref's pace, slots and
# pauses, PubMed's one-at-a-time slot, the prefill), tagged with the reference and stage the thread was working on
# (trace_as). A stage's time not in these is local work: PDF text, parsing. Answers from the HTTP cache are not sent,
# so they are not in it.

trace: list = []                  # events, appended from every thread
_trace_t0 = time.time()
trace_ctx = threading.local()    # .ref, .stage of the work on this thread


def trace_reset() -> None:
    """A new run: events from now on, timed from now (whole_paper.py runs many papers in one process)."""
    global _trace_t0
    trace.clear()
    _trace_t0 = time.time()


def trace_as(ref, stage: str) -> None:
    trace_ctx.ref, trace_ctx.stage = ref, stage


def trace_event(kind: str, what: str, t0: float, status=None, **extra) -> None:
    """kind: "http", "wait" or "stage"; t0 its start (time.time()); the event ends now."""
    now = time.time()
    trace.append({"ref": getattr(trace_ctx, "ref", None), "stage": getattr(trace_ctx, "stage", None),
                  "kind": kind, "what": what, "t": round(t0 - _trace_t0, 3), "s": round(now - t0, 3),
                  **({"status": status} if status is not None else {}), **extra})


class waited:
    """with waited("crossref_slot", lock): records how long the acquire took, when it took any time."""
    def __init__(self, what: str, lock):
        self.what, self.lock = what, lock

    def __enter__(self):
        t0 = time.time()
        self.lock.acquire()
        if time.time() - t0 > 0.01:
            trace_event("wait", self.what, t0)

    def __exit__(self, *exc):
        self.lock.release()

def sleep(what: str, seconds: float) -> None:
    if seconds > 0:
        t0 = time.time()
        time.sleep(seconds)
        trace_event("wait", what, t0)


_backoff_mu = threading.Lock()
_backoff: dict = {}  # host → {"until", "wait", "conn_fails", "pauses", "skipped", "codes", "retry_after"}


def host_of(url: str) -> str:
    from urllib.parse import urlsplit
    return (urlsplit(url).hostname or "").lower()


def _retry_after_s(resp) -> Optional[float]:
    try:
        return min(float(resp.headers.get("Retry-After", "")), BACKOFF_MAX_S)
    except ValueError:
        return None  # absent, or an HTTP date


def _pause_host(host: str, st: dict, why: str, retry_after: Optional[float] = None) -> None:
    """Start a pause for host (caller holds _backoff_mu)."""
    st["wait"] = retry_after or (min(st["wait"] * 2, BACKOFF_MAX_S) if st["wait"]
                                 else BACKOFF_FIRST_S_HOST.get(host, BACKOFF_FIRST_S))
    st["until"] = time.time() + st["wait"]
    st["pauses"] += 1
    print(f"      [backoff] {host}: {why} — pausing {st['wait']:.0f}s", flush=True)


CONNECT_TIMEOUT_S = 10   # a host that has not accepted in 10 s is down; Windows gives up on it only at 21 s, and a
                         # 30 s timeout let it hold the run's last citations that long (cdr.lib.unc.edu, every run)


def _pooled_send(request, **kwargs):
    """One connection pool for all hosts: requests.get opens a new TLS connection per call, 0.3 s each (Europe PMC
    search 0.45 to 0.13 s). A kept connection the server has just closed is tried once more on a new one."""
    timeout = kwargs.get("timeout")
    if isinstance(timeout, (int, float)) and timeout > CONNECT_TIMEOUT_S:
        kwargs["timeout"] = (CONNECT_TIMEOUT_S, timeout)   # the read timeout stays
    try:
        return _unguarded_send(_keepalive, request, **kwargs)
    except requests.exceptions.ConnectionError as e:
        if not (e.args and isinstance(e.args[0], ProtocolError)):
            raise
        return _unguarded_send(_keepalive, request, **kwargs)


def _guarded_send(self, request, **kwargs):
    host = host_of(request.url)
    if host in ("localhost", "127.0.0.1"):
        return _unguarded_send(self, request, **kwargs)
    with _backoff_mu:
        st = _backoff.setdefault(host, {"until": 0.0, "wait": 0.0, "conn_fails": 0, "pauses": 0, "skipped": 0,
                                        "codes": {}, "retry_after": None})
        if time.time() < st["until"]:
            st["skipped"] += 1
            trace_event("http", host + urlsplit(request.url).path[:60], time.time(), "paused")
            resp = requests.Response()
            resp.status_code, resp.reason, resp.url, resp.request = 429, PAUSED_REASON, request.url, request
            resp._content = b""
            return resp
    gap = HOST_MIN_GAP_S.get(host)
    if gap:   # requests that reach the network only: a cached answer never gets here
        with _host_turn:
            pause = _host_next.get(host, 0.0) - time.time()
            _host_next[host] = max(time.time(), _host_next.get(host, 0.0)) + gap
        sleep("host_gap", pause)
    sent = request
    if OPENALEX_KEY and host == "api.openalex.org":
        sent = request.copy()   # the key only on the copy sent: the cache stores the response's request
        sent.headers["Authorization"] = f"Bearer {OPENALEX_KEY}"
    what, t0 = host + urlsplit(request.url).path[:60], time.time()   # the path only: no address or key
    try:
        resp = _pooled_send(sent, **kwargs)
        resp.request = request
        trace_event("http", what, t0, resp.status_code)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        trace_event("http", what, t0, "timeout" if isinstance(e, requests.exceptions.Timeout) else "conn")
        with _backoff_mu:
            codes = st.setdefault("codes", {})
            codes["conn"] = codes.get("conn", 0) + 1
            st["conn_fails"] += 1
            if st["conn_fails"] >= BACKOFF_CONN_FAILS:
                st["conn_fails"] = 0
                _pause_host(host, st, f"{BACKOFF_CONN_FAILS} connection failures ({type(e).__name__})")
        raise
    with _backoff_mu:
        codes = st.setdefault("codes", {})
        codes[resp.status_code] = codes.get(resp.status_code, 0) + 1  # answered by the host, not synthetic
        if resp.status_code in (429, 503):
            st["retry_after"] = resp.headers.get("Retry-After")
            _pause_host(host, st, f"HTTP {resp.status_code}", _retry_after_s(resp))
        elif resp.status_code < 500:
            st["wait"], st["conn_fails"] = 0.0, 0
    return resp


def host_paused(host: str) -> bool:
    return host_pause_left(host) > 0


def host_pause_left(host: str) -> float:
    with _backoff_mu:
        return max(0.0, _backoff.get(host, {}).get("until", 0.0) - time.time())


def backoff_stats() -> dict:
    """{host: {"pauses", "skipped", "codes", "retry_after"}} for hosts that were paused at least once or answered with
    an error besides 404. "codes" counts the host's real answers (and "conn" for connection failures), so a rate limit
    (429, Retry-After) can be told from a block (403, resets); "skipped" requests never left the machine."""
    with _backoff_mu:
        return {h: {"pauses": s["pauses"], "skipped": s["skipped"],
                    "codes": {str(k): v for k, v in sorted(s.get("codes", {}).items(), key=str)},
                    "retry_after": s.get("retry_after")}
                for h, s in _backoff.items()
                if s["pauses"] or any(k == "conn" or (k >= 400 and k != 404) for k in s.get("codes", {}))}


_unguarded_send = HTTPAdapter.send


class _KeptAdapter(HTTPAdapter):
    """One TLS context for every connection. Without it urllib3 reads certifi's bundle again for each new connection,
    0.27 s on Windows (a cold run opens hundreds: one per publisher host)."""

    def init_poolmanager(self, *args, **kwargs):
        import certifi
        from urllib3.util.ssl_ import create_urllib3_context
        context = create_urllib3_context()   # what urllib3 makes per connection, made once
        context.load_verify_locations(certifi.where())
        super().init_poolmanager(*args, ssl_context=context, **kwargs)

    def cert_verify(self, conn, url, verify, cert):
        super().cert_verify(conn, url, verify, cert)
        if verify is True:
            conn.ca_certs = None   # the context holds them


_keepalive = _KeptAdapter(pool_connections=64, pool_maxsize=16)
HTTPAdapter.send = _guarded_send
