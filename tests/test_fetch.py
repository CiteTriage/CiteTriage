"""Unit tests for fetch_papers.py and sources.py — no network, no LLM."""
import pytest
import fetch_papers
import http_client
import sources
from sources import reconstruct_abstract
from fetch_papers import (
    _abstract_by_url,
    _strip_tags,
    _extract_title_from_ref,
    _strip_journal_suffix,
    _title_matches_ref,
    retraction,   # bound before conftest stubs it
)


# ---------------------------------------------------------------------------
# _strip_journal_suffix
# ---------------------------------------------------------------------------

class TestStripJournalSuffix:
    def test_year_semicolon(self):
        # Single-pass: strips at year marker, journal abbreviation before it may remain
        result = _strip_journal_suffix("Some title. Nat Med. 2024;30(4):986")
        assert result == "Some title. Nat Med"

    def test_named_journal(self):
        # Named journal after ". " is stripped
        assert _strip_journal_suffix("Some title. Nature. 2020") == "Some title"

    def test_abbreviated_journal(self):
        # ". Nat. " pattern — abbreviated journal with period IS stripped
        assert _strip_journal_suffix("Some title. Nat. Commun") == "Some title"

    def test_no_suffix(self):
        assert _strip_journal_suffix("Just a plain title") == "Just a plain title"

    def test_year_comma(self):
        # Strips at year comma; short journal abbreviation may remain
        result = _strip_journal_suffix("Title here. J Clin. 2019,")
        assert result == "Title here. J Clin"


# ---------------------------------------------------------------------------
# _extract_title_from_ref
# ---------------------------------------------------------------------------

class TestExtractTitleFromRef:
    def test_single_initial_vancouver(self):
        # Single-letter initials: "Ravaud P. Title."
        # Note: _strip_journal_suffix is single-pass, so "Nat Commun" may remain
        # (strips at ". 2023;" but not the preceding journal abbreviation).
        ref = "Tran VT, Porcher R, Pane I, Ravaud P. Course of post COVID-19 disease symptoms over time. Nat Commun. 2023;14(1):2144."
        title = _extract_title_from_ref(ref)
        assert title.startswith("Course of post COVID-19")
        assert "2023" not in title  # year stripped

    def test_two_letter_initials_vancouver(self):
        # Two-letter initials "BA." — regression test for the year-skip fix
        ref = "Bannister BA. Post-infectious disease syndrome. Postgrad Med J. 1988;64(753):559-67."
        title = _extract_title_from_ref(ref)
        assert title == "Post-infectious disease syndrome"

    def test_ej_initials(self):
        # "EJ." at end of author list — no word boundary before J, falls to fallback
        ref = "Al-Aly Z, Davis H, McCorkell L, Iwasaki A, Topol EJ. Long COVID science, research and policy. Nat Med. 2024;30(4):986-96."
        title = _extract_title_from_ref(ref)
        assert title.startswith("Long COVID science")
        assert "Nat Med" not in title

    def test_et_al_ref(self):
        ref = "Stephenson T, et al. A 24-month National Cohort Study. Lancet. 2022;399:1226."
        title = _extract_title_from_ref(ref)
        assert "A 24-month National Cohort Study" in title

    def test_no_initials_fallback(self):
        # Consortium-style ref with no author initials
        ref = "WHO Collaborators. Global burden of disease. N Engl J Med. 2020;383:1248."
        title = _extract_title_from_ref(ref)
        assert "Global burden" in title

    def test_title_truncated_at_120(self):
        long_title = "A" * 200
        ref = f"Smith J. {long_title}. Nature. 2021."
        title = _extract_title_from_ref(ref)
        assert len(title) <= 120

    def test_journal_abbrev_j_not_mistaken_for_initial(self):
        # "Med J." in journal name must not cause year to be returned as title
        ref = "Smith AB. Real title here. Postgrad Med J. 2001;77(1):1-5."
        title = _extract_title_from_ref(ref)
        assert title.startswith("Real title here")
        assert "2001" not in title


# ---------------------------------------------------------------------------
# _title_matches_ref
# ---------------------------------------------------------------------------

class TestTitleMatchesRef:
    def test_exact_substring(self):
        assert _title_matches_ref("Long COVID outcomes", "Smith J. Long COVID outcomes. 2021")

    def test_short_title_rejected(self):
        # A record titled with just the journal name is a substring of the ref_text.
        assert not _title_matches_ref("J. Neurol.", "Hejbøl EK et al. Myopathy as a cause of fatigue. Eur. J. Neurol. 29 (2022).")

    def test_word_overlap_pass(self):
        # >60% overlap
        assert _title_matches_ref(
            "Long COVID outcomes at one year",
            "Mizrahi B et al. Long covid outcomes at one year after mild SARS-CoV-2. BMJ."
        )

    def test_non_ascii_words_count(self):
        # A Turkish chapter matched a haemodialysis paper: ASCII-only words left "covid" alone, a 100% overlap
        assert not _title_matches_ref(
            "Covid-19 ve Böbrek",
            "Sipahi S, et al. Characteristics and mortality determinants of COVID-19 patients undergoing Haemodialysis. "
            "Turk. 2021;51:421–7.")
        assert _title_matches_ref("Psyykkisen työkyvyn arviointi", "Tuisku K. Psyykkisen työkyvyn arviointi. 2022.")

    def test_word_overlap_fail(self):
        # Completely different title
        assert not _title_matches_ref(
            "Quantum entanglement in superconductors",
            "Smith J. Long COVID outcomes. Nat Med. 2021."
        )

    def test_empty_title(self):
        assert not _title_matches_ref("", "Smith J. Long COVID outcomes.")

    def test_empty_ref(self):
        assert not _title_matches_ref("Long COVID outcomes", "")

    def test_short_words_only_empty_set(self):
        # A title made entirely of short words (<3 chars) has an empty title_words set.
        # The substring check fires first: "in" IS in the ref, but "in" alone is
        # not in ref_lower as a standalone word match — actually substring check
        # would catch "in" if ref starts with "in ". Use a title that is NOT a
        # substring and has only short words → title_words empty → False.
        assert not _title_matches_ref("ab cd", "Completely different text about something.")


# ---------------------------------------------------------------------------
# reconstruct_abstract  — OpenAlex inverted index → string
# ---------------------------------------------------------------------------

class TestReconstructAbstract:
    def test_basic(self):
        idx = {"Hello": [0], "world": [1]}
        assert reconstruct_abstract(idx) == "Hello world"

    def test_ordering(self):
        idx = {"second": [1], "first": [0], "third": [2]}
        assert reconstruct_abstract(idx) == "first second third"

    def test_multiple_positions(self):
        idx = {"the": [0, 3], "cat": [1], "sat": [2]}
        assert reconstruct_abstract(idx) == "the cat sat the"

    def test_empty(self):
        assert reconstruct_abstract({}) is None

    def test_none(self):
        assert reconstruct_abstract(None) is None

    def test_sparse_positions(self):
        # Gap at position 1 — word at pos 2 still placed correctly
        idx = {"first": [0], "third": [2]}
        result = reconstruct_abstract(idx)
        assert result == "first third"


# ---------------------------------------------------------------------------
# _crossref_match
# ---------------------------------------------------------------------------

class TestCrossrefMatch:
    REF = ("Fan R, Cheng Z, Huang Z, Yang Y. TREM-1, TREM-2 and their association with "
           "disease severity in patients with COVID-19. Ann Med. 2023;55(2):2269558.")
    TITLE = "TREM-1, TREM-2 and their association with disease severity in patients with COVID-19"

    def _match(self, monkeypatch, items, ref=None):
        class Resp:
            status_code, reason, headers = 200, "OK", {}
            def raise_for_status(self): pass
            def json(self): return {"message": {"items": items}}
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Resp())
        return fetch_papers._crossref_match(ref or self.REF)

    def test_published_preferred_over_preprint(self, monkeypatch):
        items = [
            {"DOI": "10.21203/rs.3.rs-1/v1", "title": [self.TITLE], "type": "posted-content",
             "author": [{"family": "Fan"}]},
            {"DOI": "10.1080/published", "title": [self.TITLE], "type": "journal-article",
             "author": [{"family": "Fan"}]},
        ]
        assert self._match(monkeypatch, items)["doi"] == "10.1080/published"

    def test_preprint_used_when_only_match(self, monkeypatch):
        items = [{"DOI": "10.21203/rs.3.rs-1/v1", "title": [self.TITLE],
                  "type": "posted-content", "author": [{"family": "Fan"}]}]
        assert self._match(monkeypatch, items)["doi"] == "10.21203/rs.3.rs-1/v1"

    def test_author_mismatch_rejected(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": [self.TITLE], "type": "journal-article",
                  "author": [{"family": "Campling"}, {"family": "Sharpe"}]}]
        assert self._match(monkeypatch, items) is None

    def test_no_authors_accepted_on_title(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": [self.TITLE], "type": "journal-article"}]
        assert self._match(monkeypatch, items)["doi"] == "10.1/x"

    def test_title_mismatch_rejected(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": ["Junction conditions for null boundaries"],
                  "type": "journal-article", "author": [{"family": "Fan"}]}]
        assert self._match(monkeypatch, items) is None

    def test_correction_notice_skipped(self, monkeypatch):
        items = [
            {"DOI": "10.1/corr", "title": ["Correction: " + self.TITLE], "type": "journal-article",
             "author": [{"family": "Fan"}], "issued": {"date-parts": [[2023]]}},
            {"DOI": "10.1/article", "title": [self.TITLE], "type": "journal-article",
             "author": [{"family": "Fan"}], "issued": {"date-parts": [[2023]]}},
        ]
        assert self._match(monkeypatch, items)["doi"] == "10.1/article"

    def test_component_and_peer_review_skipped(self, monkeypatch):
        items = [{"DOI": "10.1/fig", "title": [self.TITLE], "type": t, "author": [{"family": "Fan"}]}
                 for t in ("component", "peer-review")]
        assert self._match(monkeypatch, items) is None

    def test_year_mismatch_rejected(self, monkeypatch):
        # Same author, near-identical title, different paper: Raj 2006 vs Raj 2013.
        ref = ("Raj, S. R. The postural tachycardia syndrome (POTS): pathophysiology, diagnosis & "
               "management. Indian Pacing Electrophysiol. J. 6, 84-99 (2006).")
        items = [{"DOI": "10.1/raj2013", "title": ["Postural Tachycardia Syndrome (POTS)"],
                  "type": "journal-article", "author": [{"family": "Raj"}], "issued": {"date-parts": [[2013]]}}]
        assert self._match(monkeypatch, items, ref) is None

    def test_year_off_by_one_accepted(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": [self.TITLE], "type": "journal-article",
                  "author": [{"family": "Fan"}], "issued": {"date-parts": [[2022]]}}]
        assert self._match(monkeypatch, items)["doi"] == "10.1/x"

    def test_titleless_ref_matched_by_volume_and_page(self, monkeypatch):
        ref = "Y. I. Kim et al., Cell Host Microbe 27, 704–709.e2 (2020)."
        items = [{"DOI": "10.1/other", "title": ["Science that Inspires"], "volume": "27", "page": "155-156",
                  "type": "journal-article", "issued": {"date-parts": [[2020]]}},
                 {"DOI": "10.1/kim", "title": ["Infection and Rapid Transmission of SARS-CoV-2 in Ferrets"],
                  "volume": "27", "page": "704-709.e2", "type": "journal-article",
                  "author": [{"family": "Kim", "sequence": "first"}, {"family": "Si", "sequence": "additional"}],
                  "issued": {"date-parts": [[2020]]}}]
        assert self._match(monkeypatch, items, ref)["doi"] == "10.1/kim"

    def test_titleless_ref_needs_first_author(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": ["A different paper at the same volume and page"], "volume": "27",
                  "page": "704-709", "type": "journal-article",
                  "author": [{"family": "Lee", "sequence": "first"}, {"family": "Kim", "sequence": "additional"}],
                  "issued": {"date-parts": [[2020]]}}]
        assert self._match(monkeypatch, items, "Y. I. Kim et al., Cell Host Microbe 27, 704 (2020).") is None

    def test_titleless_ref_first_author_is_a_whole_word(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": ["A different paper at the same volume and page"], "volume": "27",
                  "page": "704-709", "type": "journal-article", "author": [{"family": "Li", "sequence": "first"}],
                  "issued": {"date-parts": [[2020]]}}]
        assert self._match(monkeypatch, items, "M. Lipsitch et al., Cell Host Microbe 27, 704 (2020).") is None

    def test_titleless_ref_needs_year(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": ["A different paper at the same volume and page"], "volume": "27",
                  "page": "704-709", "type": "journal-article", "author": [{"family": "Kim", "sequence": "first"}],
                  "issued": {"date-parts": [[2015]]}}]
        assert self._match(monkeypatch, items, "Y. I. Kim et al., Cell Host Microbe 27, 704 (2020).") is None

    def test_located_record_beats_later_edition(self, monkeypatch):
        ref = ("American Diabetes Association. Standards of medical care in diabetes, older adults. "
               "Diabetes Care. 2016;39(Suppl 1):S81–5.")
        org = [{"name": "American Diabetes Association", "sequence": "first"}]
        items = [{"DOI": "10.2337/dc18-s011", "title": ["11. Older Adults: Standards of Medical Care in Diabetes—2018"],
                  "volume": "41", "page": "S119-S125", "author": org, "type": "journal-article",
                  "issued": {"date-parts": [[2017]]}},
                 {"DOI": "10.2337/dc16-s013", "title": ["10. Older Adults"], "volume": "39", "page": "S81-S85",
                  "author": org, "type": "journal-article", "issued": {"date-parts": [[2015]]}}]
        assert self._match(monkeypatch, items, ref)["doi"] == "10.2337/dc16-s013"

    def test_located_record_overrides_wrong_year_in_ref(self, monkeypatch):
        ref = ("Prejean J, et al: Estimated HIV incidence in the United States, 2006–2009. "
               "PLoS One 2009, 6:e17502.")
        items = [{"DOI": "10.1371/journal.pone.0017502", "title": ["Estimated HIV Incidence in the United States, 2006–2009"],
                  "volume": "6", "page": "e17502", "author": [{"family": "Prejean", "sequence": "first"}],
                  "type": "journal-article", "issued": {"date-parts": [[2011]]}}]
        assert self._match(monkeypatch, items, ref)["doi"] == "10.1371/journal.pone.0017502"

    def test_year_limited_search_after_a_miss(self, monkeypatch):
        calls = []
        ref = "Mercado, N. B. et al. Single-shot Ad26 vaccine protects in rhesus macaques Nature 586 583 588 (2020)"
        hit = {"DOI": "10.1038/m", "title": ["Single-shot Ad26 vaccine protects in rhesus macaques"],
               "type": "journal-article", "author": [{"family": "Mercado"}], "issued": {"date-parts": [[2020]]}}

        class Resp:
            status_code, reason, headers = 200, "OK", {}
            def __init__(self, items): self.items = items
            def raise_for_status(self): pass
            def json(self): return {"message": {"items": self.items}}

        def get(url, params, **kw):
            calls.append(params.get("filter"))
            return Resp([hit] if params.get("filter") else [])
        monkeypatch.setattr(sources.requests, "get", get)
        assert fetch_papers._crossref_match(ref)["doi"] == "10.1038/m"
        assert calls == [None, "from-pub-date:2019,until-pub-date:2021"]

    def test_bare_doi_url_treated_as_doi(self, monkeypatch):
        seen = []
        monkeypatch.setattr(fetch_papers, "_europepmc_abstract",
                            lambda doi: seen.append(doi) or {"status": "found", "doi": doi, "title": "T",
                                                             "abstract": "An abstract.", "content_type": "abstract"})
        r = fetch_papers.fetch_deterministic_keyless(
            {"ref_number": 1, "doi": None, "ref_text": None, "url": "https://10.1016/j.cell.2020.08.012"})
        assert seen == ["10.1016/j.cell.2020.08.012"] and r["abstract"] == "An abstract."

    def test_searches_started_ahead(self, monkeypatch):
        """crossref_ahead searches the entries the chain would search, each first search in order, then the second
        (year-filtered) searches of the misses; the chain takes those answers. A miss without a URL has its Europe PMC
        title search started at once."""
        import threading
        searched, gate = [], threading.Event()

        def search(text, years=None):
            gate.wait(5)
            searched.append((text[0], years))
            return [{"hit": text[0]}] if text[0] in "AD" else []
        monkeypatch.setattr(sources, "crossref_search", search)
        monkeypatch.setattr(fetch_papers, "_crossref_pick",
                            lambda items, text: {"DOI": "10.1/" + items[0]["hit"], "title": ["T"]} if items else None)
        titled = []
        monkeypatch.setattr(fetch_papers, "_europepmc_by_title", lambda text: titled.append(text[0]) or {"abstract": text[0]})
        monkeypatch.setattr(fetch_papers, "CROSSREF_LANE", 1)   # one thread: the order is the lane's
        long = "Smith J. A long enough entry about red blood cells. J Biol 2010;"
        entries = {"1": {"ref_text": "A " + long}, "2": {"ref_text": "B " + long},
                   "3": {"ref_text": "X " + long, "doi": "10.9/printed"}, "4": {"ref_text": "Short."},
                   "5": {"ref_text": "Y " + long, "matched_doi": "10.9/pubmed"},
                   "6": {"ref_text": "C Smith J. An entry with no year at all, about red cells. J Biol;"},
                   "7": {"ref_text": "D " + long}, "8": {"ref_text": "E " + long, "url": "https://example.org/e"}}
        fetch_papers.crossref_ahead(entries)
        gate.set()
        assert fetch_papers._crossref_matched("D " + long)["doi"] == "10.1/D"
        assert fetch_papers._crossref_matched("A " + long)["doi"] == "10.1/A"
        assert fetch_papers._crossref_matched("B " + long) is None and fetch_papers._crossref_matched("E " + long) is None
        assert fetch_papers._crossref_matched(entries["6"]["ref_text"]) is None
        assert searched == [("A", None), ("B", None), ("C", None), ("D", None), ("E", None),
                            ("B", (2009, 2011)), ("E", (2009, 2011))]   # the second searches after every first
        assert fetch_papers._title_searched("B " + long) == {"abstract": "B"}
        assert sorted(titled) == ["B", "C"]   # not E, which has a URL; each once

    def test_title_search_started_ahead_is_the_chains(self, monkeypatch):
        from concurrent.futures import Future
        text = "Smith J. A long enough entry about red blood cells. J Biol 2010;"
        monkeypatch.setattr(fetch_papers, "_crossref_matched", lambda t: None)
        monkeypatch.setattr(fetch_papers, "_europepmc_by_title", lambda t: pytest.fail("asked again"))
        ahead = Future()
        ahead.set_result({"status": "found", "doi": None, "title": "T", "abstract": "From the title search.",
                          "content_type": "abstract"})
        monkeypatch.setattr(fetch_papers, "_title_ahead", {text: ahead})
        r = fetch_papers.fetch_deterministic_keyless({"ref_number": 1, "doi": None, "url": None, "ref_text": text})
        assert r["abstract"] == "From the title search."

    def test_pmid_in_ref_text_used_after_crossref_miss(self, monkeypatch):
        monkeypatch.setattr(fetch_papers, "_crossref_match", lambda t: None)
        monkeypatch.setattr(fetch_papers, "_abstract_by_url",
                            lambda u: {"status": "found", "doi": "10.1/y", "title": u, "abstract": "An abstract.",
                                       "content_type": "abstract"})
        r = fetch_papers.fetch_deterministic_keyless(
            {"ref_number": 1, "doi": None, "url": None,
             "ref_text": "Yau JW et al. Diabetes care DC: 2012 35(3): 556 [PMID: 22301125]"})
        assert r["title"] == "https://pubmed.ncbi.nlm.nih.gov/22301125"

    def test_jats_abstract_stripped(self, monkeypatch):
        items = [{"DOI": "10.1/x", "title": [self.TITLE], "type": "journal-article",
                  "abstract": "<jats:p>" + "TREM levels were higher in severe disease. " * 3 + "</jats:p>"}]
        abstract = self._match(monkeypatch, items)["abstract"]
        assert "<" not in abstract and abstract.startswith("TREM levels")


# ---------------------------------------------------------------------------
# _strip_tags
# ---------------------------------------------------------------------------

class TestStripTags:
    def test_europepmc_markup(self):
        assert _strip_tags("<h4>Background</h4>Rovunaptabin <i>neutralises</i>") == "Background Rovunaptabin neutralises"

    def test_comparison_signs_survive(self):
        assert _strip_tags("p < 0.05 in patients aged <65 and n > 30") == "p < 0.05 in patients aged <65 and n > 30"

    def test_empty(self):
        assert _strip_tags(None) is None
        assert _strip_tags("<p></p>") is None


# ---------------------------------------------------------------------------
# _abstract_by_url (mocked)
# ---------------------------------------------------------------------------

class MockResponse:
    def __init__(self, status_code, data):
        self.status_code = status_code
        self._data = data

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


class TestAbstractByUrl:
    def test_pmc_url_resolved_via_api(self, monkeypatch):
        import fetch_papers
        monkeypatch.setattr(sources, "page_text", lambda u: pytest.fail("should not scrape"))
        seen = {}
        def fake_get(url, params=None, **kw):
            seen["query"] = params["query"]
            return MockResponse(200, {"resultList": {"result": [{
                "doi": "10.1001/jamainternmed.2023.0750", "title": "Risk factors",
                "abstractText": "<h4>Importance</h4>PCC is complex."}]}})
        monkeypatch.setattr(sources.requests, "get", fake_get)
        r = _abstract_by_url("https://pmc.ncbi.nlm.nih.gov/articles/PMC10037203/")
        assert seen["query"] == "PMCID:PMC10037203"
        assert r["abstract"] == "Importance PCC is complex."
        assert r["doi"] == "10.1001/jamainternmed.2023.0750"

    def test_pubmed_url_query(self, monkeypatch):
        import fetch_papers
        seen = {}
        def fake_get(url, params=None, **kw):
            seen["query"] = params["query"]
            return MockResponse(200, {"resultList": {"result": []}})
        monkeypatch.setattr(sources.requests, "get", fake_get)
        assert _abstract_by_url("https://pubmed.ncbi.nlm.nih.gov/36951834/") is None
        assert seen["query"] == "EXT_ID:36951834 AND SRC:MED"

    @pytest.mark.parametrize("url", ["http://www.ncbi.nlm.nih.gov/pubmed/19684046?dopt=Abstract",
                                     "http://www.ncbi.nlm.nih.gov/sites/entrez?cmd=Retrieve&db=PubMed"
                                     "&list_uids=19684046&dopt=Abstract"])
    def test_url_ref_resolved_by_pmid(self, monkeypatch, url):
        # BMC reference lists link the old PubMed URL forms; scraped, they ended as webpage_ref
        import fetch_papers
        seen = {}
        def fake_get(u, params=None, **kw):
            seen["query"] = params["query"]
            return MockResponse(200, {"resultList": {"result": [{
                "doi": "10.1093/humrep/dep287", "title": "The epidemiology of infertility",
                "abstractText": "Background."}]}})
        monkeypatch.setattr(sources.requests, "get", fake_get)
        monkeypatch.setattr(sources, "page_text", lambda u: pytest.fail("should not scrape"))
        r = fetch_papers.fetch_deterministic_keyless({"ref_number": 2, "url": url, "doi": None, "ref_text": None})
        assert seen["query"] == "EXT_ID:19684046 AND SRC:MED"
        assert r["content_type"] == "abstract" and r["doi"] == "10.1093/humrep/dep287"

    def test_pubmed_link_read_from_pubmeds_record_first(self, monkeypatch):
        monkeypatch.setattr(sources, "pubmed_by_pmid", lambda pmid: {"pmid": pmid, "doi": "10.1/x", "title": "T",
                                                                     "abstract": "An abstract."} if pmid == "16438812" else None)
        monkeypatch.setattr(sources, "europepmc_search", lambda *a, **k: pytest.fail("PubMed answered"))
        r = _abstract_by_url("https://pubmed.ncbi.nlm.nih.gov/16438812/")
        assert r == {"status": "found", "doi": "10.1/x", "title": "T", "abstract": "An abstract.", "content_type": "abstract"}

    def test_error_page_is_not_a_found_page(self, monkeypatch):
        """A 403 from a link's page was stored as a found web page reading "403 403 Forbidden"."""
        import fetch_papers
        class R:
            status_code, headers, text = 403, {"content-type": "text/html"}, "<h1>403</h1> 403 Forbidden"
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: R())
        assert sources.page_text("https://example.org/x") == "Error fetching URL: HTTP 403"
        monkeypatch.setattr(sources, "page_text", lambda u: "Access denied. You do not have access to this page. " * 10)
        r = fetch_papers.fetch_deterministic_keyless({"ref_number": 3, "url": "https://example.org/y", "doi": None,
                                                      "ref_text": None})
        assert r["status"] == "url_unavailable" and r["reason"] == "error page"


@pytest.mark.parametrize("entry, doi", [
    ({"url": "https://arxiv.org/abs/1910.10683", "ref_text": "Raffel C. Exploring the limits."}, "10.48550/arXiv.1910.10683"),
    ({"ref_text": "Marcus G. The next decade in AI. arXiv preprint arXiv:2002.06177, 2020."}, "10.48550/arXiv.2002.06177"),
    ({"ref_text": "Kingma D, Ba J. Adam. arXiv:1412.6980v9."}, "10.48550/arXiv.1412.6980"),
    ({"doi": "10.1/printed", "ref_text": "X. arXiv:1412.6980."}, "10.1/printed"),   # a printed DOI first
    ({"ref_text": "Smith J. A paper on arXiv mirrors. 2020."}, None)])
def test_arxiv_id_gives_its_doi(entry, doi):
    assert fetch_papers._ref_doi(entry) == doi


def test_text_search_after_an_unfitting_arxiv_record_does_not_take_the_id_again():
    """_printed_doi_instead searches the entry's text with its DOIs cleared; the arXiv id in that text gave the same
    DOI again, and the search recursed until Python stopped it (3 citations, 2026-12-13)."""
    entry = {"ref_text": "Thorne J. Avoiding catastrophic forgetting. ArXiv, abs/2004.14366, 2020.", "url": None}
    assert fetch_papers._ref_doi({**entry, "arxiv": False}) is None


def test_title_after_et_al_keeps_first_word():
    ref = "Crunfli, F. et al. Morphological, cellular, and molecular basis of brain infection in COVID-19 patients. Proc. Natl. Acad. Sci. USA 119, e2200960119 (2022)."
    assert fetch_papers._extract_title_from_ref(ref).startswith("Morphological, cellular")


def test_crossref_family_field_with_more_than_the_surname():
    title = "Ancient genomes reveal cosmopolitan ancestry and maternal kinship patterns at post-Roman Worth Matravers, Dorset"
    ref = "Foody, M. G. B. et al. " + title + ". Antiquity 99, 1356–1371 (2025)."
    item = {"DOI": "10.1/x", "title": [title], "type": "journal-article", "issued": {"date-parts": [[2025]]}, "author": [{"family": "B. Foody"}]}
    assert fetch_papers._crossref_pick([item], ref)["DOI"] == "10.1/x"
    item["author"] = [{"family": "van der Foo"}]   # particles alone are not a shared surname
    assert fetch_papers._crossref_pick([item], ref.replace("Foody", "Vanhoo")) is None


class TestEuropepmcRecords:
    RECORD = {"id": "1", "doi": "10.1/ABC", "pmcid": "PMC1", "title": "T", "abstractText": "A"}

    def test_search_times_out_at_5_s(self, monkeypatch):
        """A single search gives up after EPMC_SEARCH_TIMEOUT_S (5 s): later answers were rarely the kept abstract."""
        sent = {}

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"resultList": {"result": [TestEuropepmcRecords.RECORD]}}

        def get(url, **kw):
            sent.update(kw)
            return Resp()
        monkeypatch.setattr(sources.requests, "get", get)
        assert sources.europepmc_search('DOI:"10.1/abc"', 1) == [self.RECORD]
        assert sent["timeout"] == sources.EPMC_SEARCH_TIMEOUT_S == 5

    def test_slow_bulk_search_hedged(self, monkeypatch):
        """The bulk search not done in EPMC_HEDGE_S: OpenAlex's abstract goes first, the bulk is not waited for."""
        monkeypatch.setattr(fetch_papers, "EPMC_HEDGE_S", 0.05)
        oa = {"status": "found", "doi": "10.1/abc", "title": "T", "abstract": "From OpenAlex.", "content_type": "abstract"}
        monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda doi: oa)
        sources.epmc_ready.clear()
        try:
            lookups = fetch_papers._doi_lookups("10.1/abc")
            assert lookups[0][0] == "openalex_abstract" and lookups[0][1]() is oa
        finally:
            sources.epmc_records["10.1/abc"] = None
            sources.epmc_ready.set()   # the Europe PMC lookup left waiting reads the memo and ends

    def test_one_live_search_per_doi(self, monkeypatch):
        """A lookup while the DOI's search is out waits for it; one after it failed raises without asking again."""
        import threading
        gate, searched = threading.Event(), []

        def search(query, page_size):
            searched.append(query)
            gate.wait(5)
            raise sources.requests.exceptions.Timeout("slow")
        monkeypatch.setattr(sources, "europepmc_search", search)
        errors = []

        def look():
            try:
                sources.europepmc_record("10.1/abc")
            except Exception as e:
                errors.append(e)
        first, second = threading.Thread(target=look), threading.Thread(target=look)
        first.start()
        while not searched:
            pass
        second.start()
        second.join(0.2)
        assert second.is_alive()                       # waiting on the first one's search
        gate.set()
        first.join(5), second.join(5)
        look()
        assert len(searched) == 1 and len(errors) == 3
        sources.forget_failed_lookups()                # the next paper asks again
        look()
        assert len(searched) == 2

    def _post(self, monkeypatch, results, status=200):
        class Resp:
            status_code = status

            def raise_for_status(self):
                if status >= 400:
                    raise RuntimeError(status)

            def json(self):
                return {"resultList": {"result": results}}
        calls = []
        monkeypatch.setattr(sources.requests, "post", lambda url, data, **k: calls.append(data) or Resp())
        return calls

    def test_bulk_fills_hits_and_misses_and_abstract_needs_no_call(self, monkeypatch):
        calls = self._post(monkeypatch, [self.RECORD])
        sources.europepmc_bulk(["10.1/abc", "10.1/none", None])
        assert len(calls) == 1 and 'DOI:"10.1/abc" OR DOI:"10.1/none"' == calls[0]["query"]
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: pytest.fail("should not search"))
        assert fetch_papers._europepmc_abstract("10.1/ABC")["abstract"] == "A"
        assert fetch_papers._europepmc_abstract("10.1/none") is None

    def test_failed_or_empty_batch_leaves_the_single_lookup(self, monkeypatch):
        self._post(monkeypatch, [], status=500)
        sources.europepmc_bulk(["10.1/abc"])
        assert sources.epmc_records == {}
        self._post(monkeypatch, [])
        sources.europepmc_bulk(["10.1/abc"])
        assert sources.epmc_records == {}

    def test_lookup_waits_for_the_background_prefill(self, monkeypatch):
        """prefill(wait=False) runs the bulk search in the background; a record lookup made meanwhile waits for it and
        sends no search of its own, as when the fetches started only after it."""
        import threading
        gate, posted = threading.Event(), []

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"resultList": {"result": [self.record]}}
        Resp.record = self.RECORD

        def post(url, data, **k):
            posted.append(data)
            gate.wait(5)
            return Resp()
        monkeypatch.setattr(sources.requests, "post", post)
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: pytest.fail("should not search"))
        monkeypatch.setattr(sources, "index_records", lambda dois: None)   # OpenAlex names no PMID for it
        fetch_papers.prefill([{"doi": "10.1/abc"}], wait=False)
        got = []
        reader = threading.Thread(target=lambda: got.append(sources.europepmc_record("10.1/ABC")))
        reader.start()
        reader.join(0.2)
        assert reader.is_alive() and not got          # waiting for the bulk search
        gate.set()
        reader.join(5)
        assert got == [self.RECORD] and len(posted) == 1
        assert sources.epmc_ready.is_set()

    def test_batches_read_in_order(self, monkeypatch):
        """Sent together, read as one after the other: a record two batches both return goes to the first batch's."""
        monkeypatch.setattr(sources, "EPMC_BATCH", 1)
        first, second = dict(self.RECORD, id="first"), dict(self.RECORD, id="second")

        class Resp:
            def __init__(self, r):
                self.r = r

            def raise_for_status(self):
                pass

            def json(self):
                return {"resultList": {"result": [self.r]}}
        import time as _t

        def post(url, data, **k):
            if "10.1/abc" in data["query"]:
                _t.sleep(0.2)                        # the first batch answers last
                return Resp(first)
            return Resp(second)
        monkeypatch.setattr(sources.requests, "post", post)
        sources.europepmc_bulk(["10.1/abc", "10.1/abd"])
        assert sources.epmc_records["10.1/abc"]["id"] == "first"


def test_long_title_is_cut_at_a_word():
    title = _extract_title_from_ref("Guo, L. et al. Prolonged indoleamine 2,3-dioxygenase-2 activity and associated cellular "
                                    "stress in post-acute sequelae of SARS-CoV-2 infection. EBioMedicine 94, 104729 (2023).")
    assert title.endswith("sequelae of SARS-CoV-2")


class TestAbstractFitsTitle:
    DSM_ES = ("En la actualidad es importante detectar a tiempo la depresión, con el fin de llevar un tratamiento oportuno "
              "y mejorar la calidad de vida de las personas, este proceso de evaluación o detección requiere el uso de "
              "herramientas o test para llegar a un diagnóstico correcto por parte de profesionales de la salud mental")

    def test_wrong_documents_dropped(self):
        f = fetch_papers._abstract_fits_title
        assert not f("Questionnaire surveys: sources of bias",
                     "Intracranial neurophysiological recordings require chronic implants to provide transcranial access")
        assert not f("Symptom burden in transplant-ineligible patients with newly diagnosed myeloma", "Not available.")
        # OpenAlex's DSM-5 record carries a Spanish thesis's abstract; "diagnóstico" and "mental" still match
        assert not f("Diagnostic and Statistical Manual of Mental Disorders", self.DSM_ES)

    def test_right_documents_kept(self):
        f = fetch_papers._abstract_fits_title
        assert f("Attention Is All You Need", "The dominant sequence transduction models are based on complex "
                 "recurrent or convolutional neural networks that include an encoder and a decoder, with attention")
        assert f("Depression.", "Major depression is a common illness")   # under 3 title words: no share test
        assert f("Sensibilidade e especificidade do Patient Health Questionnaire-9 (PHQ-9) entre adultos",
                 "Com o objetivo de estudar a validade do Patient Health Questionnaire-9 (PHQ-9) no rastreio de episódio "
                 "depressivo maior na população geral, conduziu-se um estudo de base populacional em Pelotas, Brasil, "
                 "com adultos sorteados por amostragem em múltiplos estágios")
        assert f("https://doi.org/10.3389/fpsyg.2022.1022203", "Frontiers | Risk factors for worsening")
        assert f(None, "x") and f("A title of a paper", None)

    def test_next_source_tried_and_fetch_ref_drops(self, monkeypatch):
        monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda d: None)
        monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda d: {
            "status": "found", "doi": d, "title": "Diagnostic and Statistical Manual of Mental Disorders",
            "abstract": self.DSM_ES, "content_type": "abstract"})
        monkeypatch.setattr(sources, "pubmed_abstract", lambda d: None)
        monkeypatch.setattr(fetch_papers, "_openaire_records", lambda d: [])
        r = fetch_papers.fetch_ref({"ref_number": 4, "doi": "10.1176/appi.books.9780890425596"})
        assert r["status"] == "found" and r["abstract"] is None   # indexed, no abstract that fits: no_abstract
        monkeypatch.setattr(fetch_papers, "fetch_deterministic_keyless", lambda e: {
            "status": "found", "title": "Questionnaire surveys: sources of bias", "content_type": "abstract",
            "abstract": "Intracranial neurophysiological recordings require chronic implants to provide access"})
        r = fetch_papers.fetch_ref({"ref_number": 5, "doi": "10.1/x"})
        assert r["abstract"] is None and r["abstract_dropped"]


class TestOpenAIRE:
    TITLE = "An extensive comparative study of cluster validity indices"
    REAL = ("Abstract The validation of the results obtained by clustering algorithms is a fundamental part of the "
            "clustering process. The most used approaches for cluster validation are based on internal cluster validity "
            "indices. Although many indices have been proposed, there is no recent extensive comparative study of their "
            "performance. In this paper we show the results of an experimental work that compares 30 cluster validity "
            "indices in many different environments with different characteristics.")

    def answer(self, monkeypatch, descriptions, title=TITLE):
        class R:
            def raise_for_status(self): pass
            def json(self): return {"results": [{"mainTitle": title, "descriptions": descriptions}]}
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: R())

    def test_stubs_dropped_abstract_kept(self, monkeypatch):
        self.answer(monkeypatch, ["zbMATH Open Web Interface contents unavailable due to conflicting licenses.",
                                  "<jats:p>" + self.REAL + "</jats:p>"])
        hit = fetch_papers._openaire_abstract("10.1016/j.patcog.2012.07.021", None)
        assert hit["title"] == self.TITLE and hit["abstract"].startswith("The validation")
        self.answer(monkeypatch, ["International audience"])
        assert fetch_papers._openaire_abstract("10.1/x", None) is None

    def test_another_documents_text_dropped(self, monkeypatch):
        self.answer(monkeypatch, [self.REAL])
        assert fetch_papers._openaire_abstract("10.1/x", "Somatic symptom burden and distress in post COVID-19") is None

    def test_fills_chain_after_pubmed(self, monkeypatch):
        monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda d: None)
        monkeypatch.setattr(fetch_papers, "_openalex_abstract", lambda d: {
            "status": "found", "doi": d, "title": self.TITLE, "abstract": None, "content_type": "abstract"})
        monkeypatch.setattr(sources, "pubmed_abstract", lambda d: None)
        monkeypatch.setattr(fetch_papers, "_openaire_records", lambda d: [{"mainTitle": self.TITLE, "descriptions": [self.REAL]}])
        r = fetch_papers.fetch_ref({"ref_number": 21, "doi": "10.1016/j.patcog.2012.07.021"})
        assert r["status"] == "found" and r["abstract"] == self.REAL[len("Abstract "):]


# ---------------------------------------------------------------------------
# HTTP cache: size cap and expiry
# ---------------------------------------------------------------------------

def test_http_cache_skips_large_and_drops_expired(tmp_path, monkeypatch):
    import requests
    import requests_cache
    from datetime import datetime, timedelta, timezone
    from urllib3 import HTTPResponse

    def response(url, size):
        r = requests.Response()
        r.status_code, r._content, r.url = 200, b"x" * size, url
        r.request = requests.Request("GET", url).prepare()
        r.raw = HTTPResponse(body=b"", status=200, request_url=url)
        return r

    monkeypatch.setattr(http_client, "HTTP_CACHE", str(tmp_path / "c"))
    monkeypatch.setattr(http_client, "HTTP_CACHE_MAX_BYTES", 100)
    assert http_client._cacheable(response("https://a/1", 100))
    assert not http_client._cacheable(response("https://a/2", 101))
    try:
        http_client.enable_http_cache()
        cache = requests_cache.get_cache()
        past = datetime.now(timezone.utc) - timedelta(days=1)
        cache.save_response(response("https://a/old", 10), expires=past)
        cache.save_response(response("https://a/new", 10))
        assert len(cache.responses) == 2
        http_client.enable_http_cache()   # the next run's start
        assert len(requests_cache.get_cache().responses) == 1
    finally:
        requests_cache.uninstall_cache()


def test_a_reference_is_never_the_citing_paper(monkeypatch):
    found = {"status": "found", "doi": "10.2471/BLT.09.067231", "title": "Developing the WHODAS 2.0", "abstract": "x " * 40,
             "content_type": "abstract"}
    monkeypatch.setattr(fetch_papers, "fetch_deterministic_keyless", lambda e: dict(found))
    entry = {"ref_number": 40, "ref_text": "Üstün TB et al. Measuring health and disability: manual for WHODAS 2.0. WHO; 2010."}
    assert fetch_papers.fetch_ref({**entry, "citing_doi": "10.2471/blt.09.067231"})["status"] == "not_found"
    assert fetch_papers.fetch_ref({**entry, "citing_doi": "10.1/another"})["status"] == "found"
    assert fetch_papers.fetch_ref(entry)["status"] == "found"


def test_retraction_marked_by_europepmc(monkeypatch):
    monkeypatch.setattr(sources.requests, "get", lambda *a, **kw: pytest.fail("no request: the record is in hand"))
    for record, marked in [({"source": "MED", "pubTypeList": {"pubType": ["Retracted Publication", "Journal Article"]}}, "europepmc"),
                           ({"commentCorrectionList": {"commentCorrection": [{"type": "Retraction in"}]}}, "europepmc"),
                           ({"commentCorrectionList": {"commentCorrection": [{"type": "Comment in"}]}}, None),
                           (None, None)]:
        monkeypatch.setattr(sources, "europepmc_record", lambda d, r=record: r)
        assert retraction("10.1/a") == marked


def test_crossref_meeting_abstract_not_the_paper():
    ref = ("Carvelli J, Demaria O, Vély F, et al. Association of COVID-19 inflammation with activation of the C5a-C5aR1 "
           "axis. Nature. Published online July 29, 2020.")
    item = {"DOI": "10.1136/jitc-2020-sitc2020.0483", "type": "proceedings-article", "issued": {"date-parts": [[2020]]},
            "title": ["483 Association of COVID-19 inflammation with activation of the C5a-C5aR1 axis"], "author": [{"family": "Carvelli"}]}
    assert fetch_papers._crossref_pick([item], ref) is None
    assert fetch_papers._meeting_abstract("1053 poster EFFECTS OF CARBON ION BEAM", "sai, s. effects of carbon ion beam.")
    assert not fetch_papers._meeting_abstract("XBP1 promotes triple-negative breast cancer", "chen x. _xbp1_ promotes triple-negative breast cancer.")
    for title, ref in [("2017 ERS/ATS standards for single-breath carbon monoxide uptake in the lung.", "Graham BL, et al. ERS/ATS standards for single-breath carbon monoxide uptake in the lung. Eur Respir J 2017."),
                       ("18 F-FDG brain PET hypometabolism in post-SARS-CoV-2 infection", "Guedj E, et al. F-FDG brain PET hypometabolism in post-SARS-CoV-2 infection. Eur J Nucl Med Mol Imaging 2021."),
                       ("100 years of insulin", "Smith J. 100 years of insulin. Lancet 2021.")]:
        assert not fetch_papers._meeting_abstract(title, ref.lower()), title


_PUBMED_RECORD = sources.pubmed_record   # the real one: conftest replaces it in every test
_EFETCH_XML = b"""<?xml version="1.0"?><PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<ArticleTitle>A <i>trial</i> of things.</ArticleTitle><Abstract>
<AbstractText Label="BACKGROUND">Things <sup>2</sup> matter.</AbstractText><AbstractText Label="METHODS">We counted.</AbstractText>
</Abstract><PublicationTypeList><PublicationType>Journal Article</PublicationType><PublicationType>Retracted Publication</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pubmed">111</ArticleId><ArticleId IdType="pmc">PMC9</ArticleId>
</ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""


class _Resp(MockResponse):
    def __init__(self, data=None, content=b""):
        super().__init__(200, data)
        self.content = content


class TestPubmedRecords:
    """DOI → OpenAlex's PMID → PubMed's record, in place of Europe PMC's copy of it."""

    def _net(self, monkeypatch, works):
        calls = []

        def get(url, params=None, **k):
            calls.append(url)
            if url.endswith("efetch.fcgi"):
                assert params["id"] == "111"
                return _Resp(content=_EFETCH_XML)
            return _Resp(data={"results": works})
        monkeypatch.setattr(sources.requests, "get", get)
        monkeypatch.setattr(sources, "pubmed_record", _PUBMED_RECORD)
        return calls

    def test_parse(self):
        import xml.etree.ElementTree as ET
        r = sources._pubmed_parse(ET.fromstring(_EFETCH_XML).find("PubmedArticle"))
        assert r == {"pmid": "111", "title": "A trial of things.", "abstract": "Background Things 2 matter. Methods We counted.",
                     "pmcid": "PMC9", "retracted": True, "doi": None, "year": None, "authors": [], "volume": None,
                     "pages": None, "preprint": False}

    def test_index_records_one_call_each(self, monkeypatch):
        calls = self._net(monkeypatch, [
            {"id": "W1", "doi": "https://doi.org/10.1/a", "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/111"}},
            {"id": "W2", "doi": "https://doi.org/10.1/b", "ids": {}}])
        sources.index_records(["10.1/A", "10.1/b", "10.1/c"])
        assert len(calls) == 2
        assert sources.pm_records["10.1/a"]["pmcid"] == "PMC9"
        assert sources.pm_records["10.1/b"] is None and sources._oa_works["10.1/c"] is None
        assert sources.pubmed_record("10.1/a")["pmid"] == "111" and len(calls) == 2   # no new call

    def test_lookups_take_pubmed_and_skip_europepmc(self, monkeypatch):
        self._net(monkeypatch, [{"id": "W1", "doi": "https://doi.org/10.1/a", "ids": {"pmid": "111"}}])
        monkeypatch.setattr(fetch_papers, "_europepmc_abstract", lambda doi: pytest.fail("Europe PMC asked"))
        sources.index_records(["10.1/a"])
        (name, first), _ = fetch_papers._doi_lookups("10.1/a")
        hit = first()
        assert name == "pubmed_record" and hit["abstract"].startswith("Background Things") and hit["retracted"] == "pubmed"

    def test_no_pmid_leaves_europepmc(self, monkeypatch):
        self._net(monkeypatch, [])
        sources.index_records(["10.1/z"])
        assert sources.pubmed_record("10.1/z") is None


def _pm(pmid, doi, title, year, authors=("Smith",), volume=None, pages=None):
    return {"pmid": pmid, "doi": doi, "title": title, "year": year, "authors": list(authors), "volume": volume,
            "pages": pages, "preprint": False, "abstract": "An abstract.", "pmcid": None, "retracted": False}


class TestTitleSearch:
    """Entries without a DOI: one PubMed title search for many, matched as Crossref's results are (title_dois)."""

    def test_clause_from_the_title_and_year(self):
        assert fetch_papers._title_clause("Altschul SF, Gish W. 1990. Basic local alignment search tool. J Mol Biol 215: "
                                          "403-410.") == "(Basic[ti] AND local[ti] AND alignment[ti] AND search[ti] AND 1989:1991[dp])"
        assert fetch_papers._title_clause("Han, Z. (2003). Myogenic differentiation of stem cells in culture. Dev Biol 12, "
                                          "3-9.") == "(Myogenic[ti] AND differentiation[ti] AND stem[ti] AND cells[ti] AND 2002:2004[dp])"
        assert fetch_papers._title_clause("Brunel N, Hakim V. Optimal information storage and the distribution of synaptic "
                                          "weights. Neuron. 2004;43:745-57.") ==             "(Optimal[ti] AND information[ti] AND storage[ti] AND distribution[ti] AND 2003:2005[dp])"
        assert fetch_papers._title_clause("Robinson J, Marsh SGE. The IMGT/HLA Database. Nucleic Acids Res 2013;41:D1222-7.") is None

    def test_clause_from_a_quoted_title_and_the_year_in_parentheses(self):
        assert fetch_papers._title_clause(
            "Chris S. Clarkson et al. ‘Adaptive introgression between Anopheles sibling species eliminates a major genomic "
            "island’. In: Nature Com _munications 5 (2014). issn: 2041-1723.") == \
            "(Adaptive[ti] AND introgression[ti] AND Anopheles[ti] AND sibling[ti] AND 2013:2015[dp])"
        assert fetch_papers._title_clause(
            "J. Nam and A. H. Tewfik, “Detection of gradual transitions in video sequences using B-spline interpolation,” "
            "IEEE Transactions on Multimedia, vol. 7, no. 4, pp. 667–679, 2005.") == \
            "(Detection[ti] AND gradual[ti] AND transitions[ti] AND video[ti] AND 2004:2006[dp])"
        # quotes after the year: a title within the title, not the entry's own
        assert fetch_papers._title_clause(
            "Harte, J., and A. J. Rominger. 2013. Taxon Categories and the Universal Species-Area Relationship: A Comment on "
            "Šizling et al., “Between Geometry and Biology.” The American Naturalist 181: 282–284.").startswith("(Taxon[ti]")

    TEXT = "Brunel N, Hakim V. Optimal information storage and the distribution of synaptic weights. Neuron. 2004;43:745-57."

    def test_pairs_the_fitting_record(self):
        recs = [_pm("1", "10.1/other", "Synaptic plasticity in the cerebellum", 2004, ("Brunel",)),
                _pm("2", "10.1/right", "Optimal information storage and the distribution of synaptic weights", 2004, ("Brunel",))]
        got = fetch_papers._pair_titles({"7": {"ref_text": self.TEXT}}, recs)
        assert got == {"7": ("10.1/right", recs[1])}

    def test_no_shared_author_no_pair(self):
        recs = [_pm("2", "10.1/x", "Optimal information storage and the distribution of synaptic weights", 2004, ("Jones",))]
        assert fetch_papers._pair_titles({"7": {"ref_text": self.TEXT}}, recs) == {}

    def test_equal_titles_go_to_the_nearest_year(self):
        recs = [_pm(str(y), f"10.1/{y}", "Optimal information storage and the distribution of synaptic weights", y, ("Brunel",))
                for y in (2005, 2004, 2003)]   # PubMed lists the newest first
        assert fetch_papers._pair_titles({"7": {"ref_text": self.TEXT}}, recs)["7"][0] == "10.1/2004"

    def test_best_record_without_a_doi_gives_nothing(self):
        recs = [_pm("1", "10.1/chapter", "Synaptic weights and storage in the cerebellum", 2004, ("Brunel",)),
                _pm("2", None, "Optimal information storage and the distribution of synaptic weights", 2004, ("Brunel",))]
        assert fetch_papers._pair_titles({"7": {"ref_text": self.TEXT}}, recs) == {}

    def test_one_post_per_fifty_clauses_then_efetch(self, monkeypatch):
        posts, gets = [], []

        def post(url, data=None, **k):
            posts.append(data["term"])
            return _Resp(data={"esearchresult": {"idlist": ["111"]}})

        def get(url, params=None, **k):
            gets.append(params["id"])
            return _Resp(content=_EFETCH_XML)
        monkeypatch.setattr(sources.requests, "post", post)
        monkeypatch.setattr(sources.requests, "get", get)
        recs = sources.pubmed_title_search([f"(w{i}[ti])" for i in range(60)])
        assert len(posts) == 2 and posts[0].count(" OR ") == 49 and gets == ["111"] and recs[0]["pmid"] == "111"

    def test_backend_error_sent_once_more(self, monkeypatch):
        """PubMed's search backend failing is a 200 with only "ERROR" in the result: one more try, not a lost batch."""
        answers = [{"esearchresult": {"ERROR": "Search Backend failed: ... returned 502 status."}},
                   {"esearchresult": {"idlist": ["111"]}}]
        monkeypatch.setattr(sources, "PUBMED_RETRY_S", 0)
        monkeypatch.setattr(sources.requests, "post", lambda url, data=None, **k: _Resp(data=answers.pop(0)))
        monkeypatch.setattr(sources.requests, "get", lambda url, params=None, **k: _Resp(content=_EFETCH_XML))
        recs = sources.pubmed_title_search(["(a[ti])"])
        assert not answers and recs[0]["pmid"] == "111"

    def test_backend_error_not_cached(self):
        import requests
        r = requests.Response()
        r.status_code, r._content = 200, b'{"header":{},"esearchresult":{"ERROR":"Search Backend failed"}}'
        r.request = requests.Request("POST", sources.PUBMED_ESEARCH_URL, data={"term": "a"}).prepare()
        assert not http_client._cacheable(r)
        r._content = b'{"header":{},"esearchresult":{"count":"1","idlist":["111"]}}'
        assert http_client._cacheable(r)

    def test_failed_search_gives_nothing(self, monkeypatch):
        def post(*a, **k):
            raise sources.requests.exceptions.ConnectionError("down")
        monkeypatch.setattr(sources.requests, "post", post)
        assert sources.pubmed_title_search(["(a[ti])"]) == []

    def test_title_dois_only_for_entries_crossref_would_search(self, monkeypatch):
        asked = []
        rec = _pm("2", "10.1/Right", "Optimal information storage and the distribution of synaptic weights", 2004, ("Brunel",))
        monkeypatch.setattr(sources, "pubmed_title_search", lambda clauses: asked.extend(clauses) or [rec])
        entries = {"1": {"ref_text": self.TEXT}, "2": {"ref_text": self.TEXT, "doi": "10.9/printed"},
                   "3": {"ref_text": "Short."}, "4": {"ref_text": "Some web page about synaptic weights and storage",
                                                       "url": "https://example.org/page"}}
        assert fetch_papers.title_dois(entries) == {"1": "10.1/right"} and len(asked) == 1
        assert sources.pm_records["10.1/right"] is rec   # the abstract chain reads it, asks nothing

    def test_matched_doi_marked(self, monkeypatch):
        monkeypatch.setattr(fetch_papers, "fetch_deterministic_keyless", lambda e: {
            "status": "found", "doi": fetch_papers._ref_doi(e), "title": "Optimal information storage",
            "abstract": "Weights.", "content_type": "abstract"})
        r = fetch_papers.fetch_ref({"ref_number": 7, "ref_text": self.TEXT, "matched_doi": "10.1/right"})
        assert r["doi"] == "10.1/right" and r["doi_from"] == "title_search"


class TestListedDois:
    """The citing paper's reference list in Crossref gives DOIs to entries printed without one."""

    ITEMS = [
        {"key": "ref1", "DOI": "10.1/a", "unstructured": "Smith J, Jones K. Thermometry in living cells. Nature 2013;500:54-58."},
        {"key": "ref2", "DOI": "10.1/b", "author": "Lee", "year": "2010", "volume": "12", "first-page": "345",
         "journal-title": "Cell Stem Cell"},
        {"key": "ref3", "unstructured": "A report without a DOI. WHO 2019."},
    ]

    def test_pairs_by_text_each_once(self):
        entries = {"1": {"ref_text": "Smith J, Jones K. Thermometry in living cells. Nature. 2013;500:54–58"},
                   "2": {"ref_text": "Lee S, et al. Cell Stem Cell 12, 345 (2010)."},
                   "3": {"ref_text": "World Health Organization. A report without a DOI. Geneva; 2019."},
                   "4": {"ref_text": "Smith J, Jones K. Thermometry in living cells. Nature. 2013;500:54–58"}}
        got = fetch_papers._pair_listed(entries, self.ITEMS)
        assert got in ({"1": "10.1/a", "2": "10.1/b"}, {"4": "10.1/a", "2": "10.1/b"})   # one entry each, no DOI-less item

    def test_unrelated_entry_not_paired(self):
        assert fetch_papers._pair_listed({"1": {"ref_text": "Brown T. Grazing on alpine meadows. Ecology 1998;79:1-9."}},
                                         self.ITEMS) == {}

    def test_listed_doi_used_as_printed_and_marked(self, monkeypatch):
        seen = {}

        def chain(entry):
            seen["doi"] = fetch_papers._ref_doi(entry)
            return {"status": "found", "doi": "10.1/A", "title": "Thermometry in living cells", "abstract": "Cells are warm.",
                    "content_type": "abstract"}
        monkeypatch.setattr(fetch_papers, "fetch_deterministic_keyless", chain)
        r = fetch_papers.fetch_ref({"ref_number": 1, "ref_text": "Smith J. Thermometry in living cells.", "listed_doi": "10.1/a"})
        assert seen["doi"] == "10.1/a" and r["doi_from"] == "reference_list"

    def test_text_less_list_pairs_by_position(self, monkeypatch):
        items = [{"key": "B1", "unstructured": "World Health Organization. Guidance. 2021."},
                 {"key": "B2", "DOI": "10.1/x"}, {"key": "B3", "DOI": "10.1/y"}]

        class R:
            def raise_for_status(self): pass
            def json(self): return {"message": {"reference": items}}
        monkeypatch.setattr(sources.requests, "get", lambda *a, **k: R())
        entries = {"1": {"ref_text": "World Health Organization. Guidance. 2021."}, "2": {"ref_text": "Zhou F. Clinical course."},
                   "3": {"ref_text": "Guan W. Clinical characteristics.", "doi": "10.9/printed"}}
        assert fetch_papers.listed_dois("10.5/paper", entries) == {"2": "10.1/x"}   # 3 prints its own
        assert fetch_papers.listed_dois("10.5/paper", {**entries, "4": {"ref_text": "Extra."}}) == {}   # counts differ

