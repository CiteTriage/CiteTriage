import pytest

import fetch_papers
import sources
import verdict


@pytest.fixture(autouse=True)
def fresh_fetch_state(monkeypatch):
    """No Crossref spacing between mocked calls, and no Europe PMC, OpenAlex or PubMed record left from another test."""
    monkeypatch.setattr(sources, "CROSSREF_GAP_S", 0)
    monkeypatch.setattr(sources, "epmc_records", {})
    monkeypatch.setattr(sources, "_epmc_asked", {})
    monkeypatch.setattr(fetch_papers, "_crossref_ahead", {})
    monkeypatch.setattr(fetch_papers, "_title_ahead", {})
    monkeypatch.setattr(fetch_papers, "_epmc_unanswered", set())
    monkeypatch.setattr(sources, "_oa_works", {})
    monkeypatch.setattr(sources, "pm_records", {})
    # no network: the PubMed path is tested on its own in test_fetch; the rest of the tests take Europe PMC's, as before
    monkeypatch.setattr(sources, "pubmed_record", lambda doi: None)
    monkeypatch.setattr(fetch_papers, "retraction", lambda doi: None)   # no network; tested on its own in test_fetch
    sources.pmc_fulltext_xml.cache_clear()
    monkeypatch.setattr(verdict, "_fragment_cache", {})
    monkeypatch.setattr(verdict, "fragment", lambda claim, ref, url=None: 0.0)   # no network; tested on its own in test_verdict
