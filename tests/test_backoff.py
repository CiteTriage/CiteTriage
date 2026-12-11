import pytest
import requests

import fetch_papers
import http_client
import sources


class FakeNet:
    """Stands in for the real HTTPAdapter.send: returns queued statuses or raises."""

    def __init__(self, monkeypatch, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0
        monkeypatch.setattr(http_client, "_unguarded_send", self.send)
        monkeypatch.setattr(http_client, "_backoff", {})

    def send(self, adapter, request, **kw):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        status, headers = out if isinstance(out, tuple) else (out, {})
        r = requests.Response()
        r.status_code, r.headers, r.url, r._content = status, requests.structures.CaseInsensitiveDict(headers), request.url, b""
        return r


def get(url="https://api.example.org/x"):
    return requests.get(url, timeout=1)


def test_429_pauses_host_and_skips_without_network(monkeypatch):
    net = FakeNet(monkeypatch, 429)
    assert get().status_code == 429
    assert get().status_code == 429 and get().status_code == 429
    assert net.calls == 1
    assert http_client.backoff_stats() == {"api.example.org": {"pauses": 1, "skipped": 2, "codes": {"429": 1}, "retry_after": None}}


def _crossref_paused(monkeypatch, left):
    monkeypatch.setattr(sources, "_crossref_next", 0.0)
    monkeypatch.setattr(http_client, "_backoff", {"api.crossref.org": {
        "until": sources.time.time() + left, "wait": left, "conn_fails": 0, "pauses": 1, "skipped": 0}})
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if s:
            http_client._backoff["api.crossref.org"]["until"] = 0.0
    monkeypatch.setattr(sources.time, "sleep", sleep)
    return sleeps


def test_crossref_search_sits_out_a_short_pause(monkeypatch):
    sleeps = _crossref_paused(monkeypatch, 30)
    monkeypatch.setattr(http_client, "_unguarded_send", lambda *a, **k: _ok_items())
    assert sources.crossref_search("Kim Y. A title. Nature 1, 2 (2020).") == [{"DOI": "10.1/x"}]
    assert 29 < sleeps[0] <= 30


def test_crossref_search_fails_fast_on_a_long_pause(monkeypatch):
    sleeps = _crossref_paused(monkeypatch, 300)
    monkeypatch.setattr(http_client, "_unguarded_send", lambda *a, **k: pytest.fail("host is paused"))
    assert sources.crossref_search("Kim Y. A title. Nature 1, 2 (2020).") == []
    assert sleeps == []


def _ok_items():
    r = requests.Response()
    r.status_code, r._content = 200, b'{"message": {"items": [{"DOI": "10.1/x"}]}}'
    return r


def test_other_hosts_unaffected(monkeypatch):
    net = FakeNet(monkeypatch, 429, 200)
    get("https://api.example.org/x")
    assert get("https://www.ebi.ac.uk/y").status_code == 200 and net.calls == 2


def test_retry_after_and_doubling(monkeypatch):
    FakeNet(monkeypatch, (429, {"Retry-After": "7"}), 429, 503)
    get()
    st = http_client._backoff["api.example.org"]
    assert st["wait"] == 7
    st["until"] = 0
    get()
    assert st["wait"] == 14
    st["until"] = 0
    get()
    assert st["wait"] == 28


def test_success_resets_and_cap(monkeypatch):
    FakeNet(monkeypatch, 429, 200, 429)
    get()
    st = http_client._backoff["api.example.org"]
    st["until"] = 0
    get()
    assert st["wait"] == 0
    get()
    assert st["wait"] == http_client.BACKOFF_FIRST_S
    st["wait"] = http_client.BACKOFF_MAX_S
    st["until"] = 0
    http_client._pause_host("api.example.org", st, "test")
    assert st["wait"] == http_client.BACKOFF_MAX_S


def test_connection_failures_pause_after_threshold(monkeypatch):
    err = requests.exceptions.ConnectTimeout("down")
    net = FakeNet(monkeypatch, err, err, err)
    for _ in range(3):
        with pytest.raises(requests.exceptions.ConnectTimeout):
            get()
    assert get().status_code == 429 and net.calls == 3


def test_localhost_exempt(monkeypatch):
    net = FakeNet(monkeypatch, 429, 429)
    get("http://localhost:8083/health")
    get("http://localhost:8083/health")
    assert net.calls == 2 and http_client.backoff_stats() == {}


def test_a_dropped_keepalive_connection_is_tried_once_more(monkeypatch):
    dropped = requests.exceptions.ConnectionError(http_client.ProtocolError("Connection aborted."))
    net = FakeNet(monkeypatch, dropped, 200)
    assert get().status_code == 200
    assert net.calls == 2


def test_crossref_calls_are_spaced(monkeypatch):
    monkeypatch.setattr(sources, "CROSSREF_GAP_S", 0.34)
    sleeps = []
    monkeypatch.setattr(sources, "_crossref_next", 0.0)
    monkeypatch.setattr(sources.time, "sleep", sleeps.append)
    sources._crossref_pace()
    sources._crossref_pace()
    assert not sleeps[:-1] and 0 < sleeps[-1] <= sources.CROSSREF_GAP_S


def test_crossref_search_from_the_cache_takes_no_turn(tmp_path, monkeypatch):
    """A miss goes to Crossref, paced; the same search again comes from the HTTP cache, with no request and no pace."""
    import requests_cache
    from urllib3 import HTTPResponse
    calls, paces = [], []

    def send(adapter, request, **kw):
        calls.append(request.url)
        r = _ok_items()
        r.url, r.request = request.url, request
        r.raw = HTTPResponse(body=b"", status=200, request_url=request.url)
        return r
    monkeypatch.setattr(http_client, "_unguarded_send", send)
    monkeypatch.setattr(http_client, "_backoff", {})
    monkeypatch.setattr(sources, "_crossref_pace", lambda: paces.append(1))
    monkeypatch.setattr(http_client, "HTTP_CACHE", str(tmp_path / "c"))
    try:
        http_client.enable_http_cache()
        ref = "Kim Y. A title. Nature 1, 2 (2020)."
        assert sources.crossref_search(ref) == [{"DOI": "10.1/x"}]
        assert (len(calls), len(paces)) == (1, 1)
        assert sources.crossref_search(ref) == [{"DOI": "10.1/x"}]
        assert (len(calls), len(paces)) == (1, 1)
    finally:
        requests_cache.uninstall_cache()


def test_only_the_bulk_post_is_cached(tmp_path, monkeypatch):
    """Europe PMC's bulk search is kept (a warm run of an all-DOI paper waited on it each time); no other POST is."""
    import requests_cache
    from urllib3 import HTTPResponse
    calls = []

    def send(adapter, request, **kw):
        calls.append(request.url)
        r = requests.Response()
        r.status_code, r._content, r.url, r.request = 200, b'{"resultList": {"result": []}}', request.url, request
        r.headers = requests.structures.CaseInsensitiveDict({"Content-Type": "application/json"})
        r.raw = HTTPResponse(body=b"", status=200, request_url=request.url)
        return r
    monkeypatch.setattr(http_client, "_unguarded_send", send)
    monkeypatch.setattr(http_client, "_backoff", {})
    monkeypatch.setattr(http_client, "HTTP_CACHE", str(tmp_path / "c"))
    try:
        http_client.enable_http_cache()
        for _ in range(2):
            requests.post(http_client.EPMC_BULK_URL, data={"query": 'DOI:"10.1/a"'}, timeout=5)
        assert len(calls) == 1
        requests.post(http_client.EPMC_BULK_URL, data={"query": 'DOI:"10.1/b"'}, timeout=5)   # other DOIs: other key
        assert len(calls) == 2
        for _ in range(2):
            requests.post("https://api.example.org/other", data={"q": "x"}, timeout=5)
        assert len(calls) == 4
    finally:
        requests_cache.uninstall_cache()


def test_crossref_refusal_pauses_briefly_retries_and_slows(monkeypatch):
    """A 429 from Crossref pauses it 2 s, not 30; the search sits that out, asks again, and the gap grows."""
    def send(adapter, request, **kw):
        if not answers.pop(0):
            r = requests.Response()
            r.status_code, r.url, r._content = 429, request.url, b""
            r.headers = requests.structures.CaseInsensitiveDict({"x-rate-limit-limit": "3", "x-rate-limit-interval": "1s"})
            return r
        return _ok_items()
    answers = [False, True]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if s:
            http_client._backoff["api.crossref.org"]["until"] = 0.0
    monkeypatch.setattr(http_client, "_unguarded_send", send)
    monkeypatch.setattr(http_client, "_backoff", {})
    monkeypatch.setattr(sources, "_crossref_next", 0.0)
    monkeypatch.setattr(sources, "_crossref_slow", 1.0)
    monkeypatch.setattr(sources.time, "sleep", sleep)
    assert sources.crossref_search("Kim Y. A title. Nature 1, 2 (2020).") == [{"DOI": "10.1/x"}]
    assert http_client._backoff["api.crossref.org"]["pauses"] == 1 and 1 < max(sleeps) <= 2
    assert sources.CROSSREF_GAP_S == pytest.approx(sources.CROSSREF_MIN_GAP_S * sources.CROSSREF_SLOWER)


def test_crossref_back_at_the_floor_within_five_answers(monkeypatch):
    monkeypatch.setattr(sources, "_crossref_slow", 1.0)
    r = _ok_items()
    r.headers = requests.structures.CaseInsensitiveDict({"x-rate-limit-limit": "3", "x-rate-limit-interval": "1s"})
    r.status_code = 429
    sources._crossref_heed(r)
    assert sources.CROSSREF_GAP_S == pytest.approx(sources.CROSSREF_MIN_GAP_S * sources.CROSSREF_SLOWER)
    r.status_code = 200
    for _ in range(4):
        sources._crossref_heed(r)
    assert sources.CROSSREF_GAP_S > sources.CROSSREF_MIN_GAP_S
    sources._crossref_heed(r)
    assert sources.CROSSREF_GAP_S == pytest.approx(sources.CROSSREF_MIN_GAP_S)


def test_crossref_gap_follows_the_stated_limit(monkeypatch):
    monkeypatch.setattr(sources, "_crossref_slow", 1.0)
    r = _ok_items()
    r.headers = requests.structures.CaseInsensitiveDict({"x-rate-limit-limit": "1", "x-rate-limit-interval": "1s"})
    sources._crossref_heed(r)
    assert sources.CROSSREF_GAP_S == pytest.approx(sources.CROSSREF_MARGIN)   # 1 a second stated: over the floor
    r.headers["x-rate-limit-limit"] = "3"
    sources._crossref_heed(r)
    assert sources.CROSSREF_GAP_S == pytest.approx(sources.CROSSREF_MIN_GAP_S)   # 3 stated: about 1 enforced


def test_slow_europepmc_is_overtaken_by_openalex(monkeypatch):
    import threading
    gate = threading.Event()
    monkeypatch.setattr(fetch_papers, "EPMC_HEDGE_S", 0.05)
    monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: gate.wait(5) and {"abstract": "epmc"})
    monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: {"abstract": "openalex"})
    try:
        (name, lookup), _ = fetch_papers._doi_lookups("10.1/X")
        assert (name, lookup()) == ("openalex_abstract", {"abstract": "openalex"})
        assert "10.1/x" in fetch_papers._epmc_unanswered
    finally:
        gate.set()


def test_slow_europepmc_not_waited_for_once_a_later_source_has_an_abstract(monkeypatch):
    """Europe PMC slow, OpenAlex without an abstract: PubMed by DOI and OpenAIRE are asked meanwhile, and OpenAIRE's
    abstract is taken without waiting for Europe PMC."""
    import threading
    gate = threading.Event()
    monkeypatch.setattr(fetch_papers, "EPMC_HEDGE_S", 0.05)
    monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: gate.wait(5) and {"abstract": "epmc"})
    monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: {
        "status": "found", "doi": doi, "title": "Cluster validity indices compared", "abstract": None,
        "content_type": "abstract"})
    monkeypatch.setattr(sources, "pubmed_abstract", lambda doi: None)
    text = "Cluster validity indices compared at length on many data sets, with their results. " * 4
    monkeypatch.setattr(fetch_papers, "_openaire_records", lambda doi: [{"mainTitle": "T", "descriptions": [text]}])
    try:
        r = fetch_papers.fetch_deterministic_keyless({"ref_number": 1, "doi": "10.1/X", "ref_text": None})
        assert r["abstract"] == text.strip() and "10.1/x" in fetch_papers._epmc_unanswered
    finally:
        gate.set()


def test_slow_europepmc_waited_for_when_no_later_source_has_one(monkeypatch):
    import threading
    gate = threading.Event()
    monkeypatch.setattr(fetch_papers, "EPMC_HEDGE_S", 0.05)
    monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: gate.wait(5) and {
        "status": "found", "doi": doi, "title": "T", "abstract": "From Europe PMC.", "content_type": "abstract"})
    monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: None)
    monkeypatch.setattr(sources, "pubmed_abstract", lambda doi: None)
    monkeypatch.setattr(fetch_papers, "_openaire_records", lambda doi: (threading.Timer(0.1, gate.set).start(), [])[1])
    r = fetch_papers.fetch_deterministic_keyless({"ref_number": 1, "doi": "10.1/y", "ref_text": None})
    assert r["abstract"] == "From Europe PMC." and "10.1/y" not in fetch_papers._epmc_unanswered


def test_overtaken_europepmc_waited_for_when_the_chain_refuses_the_later_answer(monkeypatch):
    """A later step counted as having an abstract (so Europe PMC was not waited for), but the chain's own check refused
    it: Europe PMC's answer is waited for after all (084913v1 ref 19, b2c_20261126: it ended not_found)."""
    import threading
    gate = threading.Event()
    monkeypatch.setattr(fetch_papers, "EPMC_HEDGE_S", 0.05)
    monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: gate.wait(5) and {
        "status": "found", "doi": doi, "title": "T", "abstract": "From Europe PMC.", "content_type": "abstract"})
    monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: None)
    monkeypatch.setattr(sources, "pubmed_abstract", lambda doi: None)
    monkeypatch.setattr(fetch_papers, "_openaire_records", lambda doi: [{"mainTitle": "T", "descriptions": ["d"]}])
    picks = iter([{"title": "T", "abstract": "x" * 400}])   # found() accepts it, the chain's pick then refuses it
    monkeypatch.setattr(fetch_papers, "_openaire_pick", lambda records, title: next(picks, None))
    threading.Timer(0.3, gate.set).start()
    r = fetch_papers.fetch_deterministic_keyless({"ref_number": 1, "doi": "10.1/z", "ref_text": None})
    assert r["status"] == "found" and r["abstract"] == "From Europe PMC."


def test_overtaken_europepmc_carries_a_later_abstract_with_no_record(monkeypatch):
    """PubMed by DOI has the abstract, but there is no record (OpenAlex none, Europe PMC overtaken): Europe PMC's answer
    is waited for, not the doi.org scrape (084913v1 ref 19, b2d_20261126)."""
    import threading
    gate = threading.Event()
    monkeypatch.setattr(fetch_papers, "EPMC_HEDGE_S", 0.05)
    monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: gate.wait(5) and {
        "status": "found", "doi": doi, "title": "T", "abstract": "From Europe PMC.", "content_type": "abstract"})
    monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: None)
    monkeypatch.setattr(sources, "pubmed_abstract", lambda doi: "From PubMed.")
    monkeypatch.setattr(fetch_papers, "_openaire_records", lambda doi: [])
    monkeypatch.setattr(fetch_papers, "_doi_org_scrape", lambda doi, n: {"status": "not_found"})
    threading.Timer(0.3, gate.set).start()
    r = fetch_papers.fetch_deterministic_keyless({"ref_number": 1, "doi": "10.1/w", "ref_text": None})
    assert r["status"] == "found" and r["abstract"] == "From Europe PMC."


def test_prompt_europepmc_keeps_its_place(monkeypatch):
    asked = []
    monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: {"abstract": "epmc"})
    monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: asked.append(doi))
    (name, lookup), _ = fetch_papers._doi_lookups("10.1/x")
    assert (name, lookup(), asked) == ("europepmc_abstract", {"abstract": "epmc"}, [])


def test_contact_address_keeps_the_cache_key(monkeypatch):
    monkeypatch.setattr(http_client, "CONTACT_EMAIL", "a+b@example.org")
    url = "https://api.crossref.org/works?query.bibliographic=x&mailto="
    sent = requests.Request("GET", url + "a%2Bb%40example.org").prepare()
    before = requests.Request("GET", url + "semanticcite%40local.test").prepare()
    assert http_client._cache_key(sent) == http_client._cache_key(before)
    assert sent.url.endswith("a%2Bb%40example.org")   # the request itself is unchanged


def test_contact_address_from_the_environment(monkeypatch):
    monkeypatch.setenv("CITECHECK_EMAIL", " someone@example.org ")
    assert http_client._contact_email() == "someone@example.org"


def test_openalex_key_sent_as_header_only_to_openalex(monkeypatch):
    seen = []
    net = FakeNet(monkeypatch, 200, 200)
    real = net.send
    monkeypatch.setattr(http_client, "_unguarded_send", lambda a, r, **k: seen.append(dict(r.headers)) or real(a, r, **k))
    monkeypatch.setattr(http_client, "OPENALEX_KEY", "k123")
    resp = get("https://api.openalex.org/works/doi:10.1/x")
    get("https://api.crossref.org/works")
    assert seen[0]["Authorization"] == "Bearer k123" and "Authorization" not in seen[1]
    assert "Authorization" not in resp.request.headers   # what the cache stores: no key


def test_ncbi_requests_spaced_below_the_cache(monkeypatch):
    """NCBI's 3 a second keyless: requests that reach the network leave HOST_MIN_GAP_S apart; other hosts do not wait."""
    import time
    FakeNet(monkeypatch, 200, 200, 200, 200)
    monkeypatch.setattr(http_client, "_host_next", {})
    t0 = time.time()
    get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi")
    get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi")
    assert time.time() - t0 >= http_client.HOST_MIN_GAP_S["eutils.ncbi.nlm.nih.gov"] * 0.95
    t1 = time.time()
    get(); get()
    assert time.time() - t1 < 0.1
