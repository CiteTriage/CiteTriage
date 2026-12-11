import pytest
import fetch_full_text
import sources
from fetch_full_text import fetch_fulltext_deterministic


class _Resp:
    def __init__(self, text="", status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


JATS = "<article><front><title>Journal front</title></front><body><p>%s</p></body><back><ref-list><ref>Other paper</ref></ref-list></back></article>" % ("Body sentence here. " * 40)


class TestPmcBucket:
    def test_manuscript_from_bucket_when_europepmc_fails(self, monkeypatch):
        urls = []

        def get(url, **kw):
            urls.append(url)
            if "fullTextXML" in url:
                return _Resp(status=500)
            if url == sources.PMC_BUCKET:
                return _Resp("<Key>PMC1.1/PMC1.1.xml</Key><Key>PMC1.1/f1.jpg</Key><Key>PMC1.2/PMC1.2.xml</Key>")
            return _Resp(JATS)
        monkeypatch.setattr(fetch_full_text.requests, "get", get)
        text = sources.pmc_fulltext_xml("PMC1")
        assert urls[-1].endswith("PMC1.2/PMC1.2.xml")   # latest version
        assert text.startswith("Body sentence") and "Other paper" not in text and "Journal front" not in text

    def test_not_in_bucket(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text.requests, "get", lambda url, **kw: _Resp(status=500) if "fullTextXML" in url else _Resp("<ListBucketResult/>"))
        assert sources.pmc_fulltext_xml("PMC1") is None

    def test_doi_query_is_quoted(self, monkeypatch):
        seen = {}

        def get(url, **kw):
            seen.update(kw["params"])
            return type("R", (_Resp,), {"json": lambda self: {"resultList": {"result": []}}})()
        monkeypatch.setattr(fetch_full_text.requests, "get", get)
        fetch_full_text._europepmc_fulltext("10.1016/s0140-6736(20)30183-5")
        assert seen["query"] == 'DOI:"10.1016/s0140-6736(20)30183-5"'


def _unpaywall_json(body):
    return lambda url, **kw: type("R", (_Resp,), {"json": lambda self: body})()


class TestUnpaywallLocations:
    BODY = {"best_oa_location": {"url_for_pdf": "https://publisher.example/a.pdf"},
            "oa_locations": [{"url_for_pdf": "https://publisher.example/a.pdf"}, {"url_for_pdf": "https://repo.example/a.pdf"},
                             {"url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123/"}, {"url": "https://publisher.example/landing"}]}

    def test_all_copies_best_first(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text.requests, "get", _unpaywall_json(self.BODY))
        urls, miss, pages = sources.unpaywall("10.1/x")
        assert urls == ["https://publisher.example/a.pdf", "https://repo.example/a.pdf", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123/"]
        assert not miss
        assert pages == ["https://publisher.example/a.pdf", "https://repo.example/a.pdf",
                         "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123/", "https://publisher.example/landing"]

    def test_landing_pages_only_is_a_miss(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text.requests, "get", _unpaywall_json({"oa_locations": [{"url": "https://publisher.example/landing"}]}))
        assert sources.unpaywall("10.1/x") == ([], True, ["https://publisher.example/landing"])

    def test_second_copy_used_when_first_refused(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: (None, True))
        monkeypatch.setattr(sources, "unpaywall", lambda d: (["https://a.example/x.pdf", "https://b.example/x.pdf"], False, []))
        monkeypatch.setattr(fetch_full_text, "fetch_pdf_text", lambda u: "Error: HTTP 403" if "a.example" in u else "text " * 200)
        r = fetch_fulltext_deterministic({"ref_number": 1, "doi": "10.1/x"})
        assert r["source"] == "unpaywall" and r["status"] == "found"

    def test_pmc_location_read_as_xml(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: (None, True))
        monkeypatch.setattr(sources, "unpaywall", lambda d: (["https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123/"], False, []))
        monkeypatch.setattr(fetch_full_text, "fetch_pdf_text", lambda u: pytest.fail("should use the XML"))
        monkeypatch.setattr(sources, "pmc_fulltext_xml", lambda pmcid: pmcid + " " + "x" * 2000)
        assert fetch_fulltext_deterministic({"ref_number": 1, "doi": "10.1/x"})["text"].startswith("PMC123 ")

    def test_pmc_paper_without_machine_copy_gives_its_link(self, monkeypatch):
        # PMC8146298: in PMC's COVID-19 collection, no bucket copy, Europe PMC XML 500, E-utilities refuses
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: (None, False))
        monkeypatch.setattr(sources, "europepmc_record", lambda d: {"pmcid": "PMC8146298"})
        monkeypatch.setattr(sources, "unpaywall", lambda d: ([], True, []))
        monkeypatch.setattr(sources, "openalex_oa_url", lambda d: None)
        r = fetch_fulltext_deterministic({"ref_number": 5, "doi": "10.1/x"})
        assert r["status"] == "not_found" and r["pmc_url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC8146298/"
        monkeypatch.setattr(sources, "europepmc_record", lambda d: {})
        assert fetch_fulltext_deterministic({"ref_number": 5, "doi": "10.1/x"}) is None

    def test_no_europepmc_for_a_paper_openalex_names_in_neither_pubmed_nor_pmc(self, monkeypatch):
        monkeypatch.setattr(sources, "europepmc_record", lambda d: pytest.fail("should not ask Europe PMC"))
        monkeypatch.setitem(sources._oa_works, "10.1/x", {"ids": {"openalex": "W1", "doi": "https://doi.org/10.1/x"}})
        assert fetch_full_text._pmcid("10.1/X") == (None, True)
        monkeypatch.setitem(sources._oa_works, "10.1/x", {"ids": {"openalex": "W1", "pmcid": "PMC9"}})
        monkeypatch.setattr(sources, "europepmc_record", lambda d: {"pmcid": "PMC9"})
        assert fetch_full_text._pmcid("10.1/x") == ("PMC9", True)

    def test_blocked_publisher_is_a_link_not_a_request(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: (None, True))
        monkeypatch.setattr(sources, "europepmc_record", lambda d: {})
        monkeypatch.setattr(sources, "openalex_oa_url", lambda d: None)
        pdf = "https://onlinelibrary.wiley.com/doi/pdf/10.1/x"
        monkeypatch.setattr(sources, "unpaywall", lambda d: ([pdf], False, [pdf]))
        monkeypatch.setattr(fetch_full_text, "fetch_pdf_text", lambda u: pytest.fail("a blocked host must not be requested"))
        r = fetch_fulltext_deterministic({"ref_number": 2, "doi": "10.1/x"})
        assert r["status"] == "not_found" and r["links"] == [pdf]

    def test_other_hosts_still_requested_and_links_kept_on_not_oa(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: (None, True))
        monkeypatch.setattr(sources, "unpaywall", lambda d: ([], True, ["https://repo.example/record/1"]))
        r = fetch_fulltext_deterministic({"ref_number": 2, "doi": "10.1/x"})
        assert r["status"] == "not_oa" and r["links"] == ["https://repo.example/record/1"]
        assert not fetch_full_text._no_script_host("https://repo.example/a.pdf")
        assert fetch_full_text._no_script_host("https://www.cell.com/a.pdf")
        assert not fetch_full_text._no_script_host("https://notcell.com/a.pdf")

    def test_library_file_is_used_before_any_request(self, monkeypatch, tmp_path):
        import fitz
        assert fetch_full_text.library_name("10.1016/J.Cell.2020(01)X:1") == "10.1016_j.cell.2020(01)x_1"
        monkeypatch.setattr(fetch_full_text, "LIBRARY", tmp_path)
        (tmp_path / "10.1_x.txt").write_text("Library text. " * 100, encoding="utf-8")
        doc = fitz.open(); doc.new_page().insert_text((72, 72), "\n".join(["Pdf words and more pdf words."] * 40)); doc.save(tmp_path / "10.1_y.pdf")
        (tmp_path / "10.1_short.md").write_text("too short")
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: pytest.fail("no request when the library has it"))
        r = fetch_fulltext_deterministic({"ref_number": 3, "doi": "10.1/x"})
        assert r["status"] == "found" and r["source"] == "library" and r["text"].startswith("Library text.")
        assert fetch_fulltext_deterministic({"ref_number": 4, "doi": "10.1/y"})["text"].startswith("Pdf words")
        monkeypatch.undo()
        monkeypatch.setattr(fetch_full_text, "LIBRARY", tmp_path)
        assert fetch_full_text._library_text("10.1/short") == (None, None) == fetch_full_text._library_text("10.1/none")

    def test_library_file_that_is_another_paper_is_not_read(self, monkeypatch, tmp_path):
        import fitz
        monkeypatch.setattr(fetch_full_text, "LIBRARY", tmp_path)
        citing = fitz.open()
        citing.new_page().insert_text((72, 72), "Fatigue across physical and mental health conditions\n" + "Body text.\n" * 60)
        citing.new_page().insert_text((72, 72), "More body.\n" * 60)
        citing.new_page().insert_text((72, 72), "References\n64. Valko PO. Validation of the fatigue severity scale in a\n"
                                                "Swiss cohort. Sleep 2008. doi:10.1093/sleep/31.11.1601")
        citing.save(tmp_path / "10.1093_sleep_31.11.1601.pdf")
        entry = {"ref_number": 64, "doi": "10.1093/sleep/31.11.1601", "title": "Validation of the fatigue severity scale in a Swiss cohort",
                 "ref_text": "Valko PO, et al. Validation of the fatigue severity scale in a Swiss cohort. Sleep 2008;31:1601."}
        text, rejected = fetch_full_text._library_text(entry["doi"], [entry["title"]])
        assert text is None and rejected == {"file": "10.1093_sleep_31.11.1601.pdf", "size": (tmp_path / "10.1093_sleep_31.11.1601.pdf").stat().st_size}
        valko = fitz.open()
        valko.new_page().insert_text((72, 72), "SLEEP 2008\nValidation of the Fatigue Severity\nScale in a Swiss Cohort\n" + "Words.\n" * 40)
        valko.new_page().insert_text((72, 72), "More words in the paper.\n" * 40)
        valko.save(tmp_path / "10.1093_sleep_31.11.1601.pdf")
        assert fetch_full_text._library_text(entry["doi"], [entry["title"]])[0].startswith("SLEEP 2008")
        assert fetch_full_text.is_the_reference("doi: 10.1093/ sleep/31.11.1601 page header", entry["doi"], [])

    def test_pdf_without_pdf_headers_is_parsed(self, monkeypatch):
        import fitz
        doc = fitz.open(); doc.new_page().insert_text((72, 72), "Parsed words"); pdf = doc.tobytes()
        resp = type("R", (), {"status_code": 200, "headers": {"content-type": "application/octet-stream"}, "content": pdf, "text": "%PDF-garbage"})()
        monkeypatch.setattr(fetch_full_text.requests, "get", lambda *a, **k: resp)
        assert fetch_full_text.fetch_pdf_text("https://repo.example/download?id=1").startswith("Parsed words")


class FakeResponse:
    def __init__(self, data=None, status=200):
        self.data, self.status_code = data, status

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class TestOpenalexOaUrl:
    def _url(self, monkeypatch, oa, best=None):
        monkeypatch.setattr(fetch_full_text.requests, "get",
                            lambda *a, **k: FakeResponse({"open_access": oa, "best_oa_location": best}))
        return sources.openalex_oa_url("10.1/x")

    def test_pmc_url_kept(self, monkeypatch):
        url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/"
        assert self._url(monkeypatch, {"any_repository_has_fulltext": True, "oa_url": url}) == url

    def test_landing_page_gives_way_to_pdf_url(self, monkeypatch):
        oa = {"any_repository_has_fulltext": True, "oa_url": "https://repo.example.org/record/1"}
        assert self._url(monkeypatch, oa, {"pdf_url": "https://repo.example.org/1.pdf"}) == "https://repo.example.org/1.pdf"
        assert self._url(monkeypatch, oa, {"pdf_url": None}) is None

    def test_no_repository_copy(self, monkeypatch):
        assert self._url(monkeypatch, {"any_repository_has_fulltext": False, "oa_url": "https://x.org/PMC1"}) is None


def test_jats_text_drops_latex_and_processing_meta():
    body = "y" * 600
    xml = ('<article><processing-meta><restricted-by>pmc</restricted-by></processing-meta><body><p>' + body +
           '<tex-math>\documentclass{minimal}</tex-math></p></body></article>')
    assert sources._jats_text(xml) == body


def test_no_europepmc_xml_after_a_bucket_miss(monkeypatch):
    asked = []
    monkeypatch.setattr(fetch_full_text.requests, "get", lambda url, **k: asked.append(url) or _Resp("<ListBucketResult/>"))
    assert sources.pmc_fulltext_xml("PMC1") is None
    assert asked == [sources.PMC_BUCKET]


def test_jats_text_drops_peer_review_sub_articles():
    # PLOS: reviewer reports and author replies follow the article as <sub-article> (PMC9521913: 37% of the text)
    body = "z" * 600
    xml = ('<article><body><p>' + body + '</p></body><sub-article article-type="aggregated-review-documents">'
           '<body><p>Reviewer #1: the authors claim too much.</p></body></sub-article>'
           '<sub-article article-type="author-comment"><body><p>Response to Reviewers</p></body></sub-article></article>')
    assert sources._jats_text(xml) == body


class TestNotThePaper:
    ABSTRACT = ("Long COVID affects many people after infection. We followed a cohort of adults for two years and measured "
                "fatigue, breathlessness and cognitive symptoms at each visit, finding that most improved slowly over time.")
    PAPER = ("Persistent symptoms after COVID-19 in a two-year cohort\n" + ABSTRACT + " Introduction. " + "Body text. " * 300)

    def test_wrong_copies(self):
        f = fetch_full_text.not_the_paper
        title = "Persistent symptoms after COVID-19 in a two-year cohort"
        assert f("Making sure you&#39;re not a bot! Loading... " + "x " * 600, "10.1/x", title, self.ABSTRACT)
        assert f("��\x00\x10JFIF\x00\x01" * 300, "10.1/x", title, self.ABSTRACT) == "not text"
        assert f("Supplementary information Additional file 1. " + "y " * 600, "10.1/x", title, self.ABSTRACT, True)
        assert f("A short erratum. " * 5, "10.1/x", title, self.ABSTRACT, True) == "shorter than the abstract"
        assert f("Tri-Council Policy Statement: Ethical Conduct for Research Involving Humans. " * 80, "10.1/x", title,
                 self.ABSTRACT) == "neither its title nor its abstract"

    def test_right_copies(self):
        f = fetch_full_text.not_the_paper
        title = "Persistent symptoms after COVID-19 in a two-year cohort"
        assert f(self.PAPER, "10.1/x", title, self.ABSTRACT) is None
        assert f("You are using an outdated browser. " + self.PAPER, "10.1/x", title, self.ABSTRACT) is None   # banner
        assert f("Introduction. " + "Body text. " * 300, "10.1/x", title, self.ABSTRACT, by_pmcid=True) is None
        assert f("Introduction. " + "Body text. " * 300, "10.1/x", title, None) is None   # nothing to compare with
        letter = "Dear Editor, " + self.ABSTRACT + " More of the letter. " * 700   # a long index abstract, a real letter
        assert f(letter, "10.1/x", title, letter + " Highlights. " * 300, by_pmcid=True) is None

    def test_next_copy_tried(self, monkeypatch):
        monkeypatch.setattr(fetch_full_text, "_europepmc_fulltext", lambda d: (None, True))
        monkeypatch.setattr(sources, "unpaywall", lambda d: (["https://a.example/x.pdf", "https://b.example/x.pdf"], False, []))
        monkeypatch.setattr(fetch_full_text, "fetch_pdf_text", lambda u: "Making sure you're not a bot! " * 30 if "a.example" in u
                            else self.PAPER)
        r = fetch_fulltext_deterministic({"ref_number": 1, "doi": "10.1/x", "abstract": self.ABSTRACT,
                                          "title": "Persistent symptoms after COVID-19 in a two-year cohort"})
        assert r["status"] == "found" and r["text"] == self.PAPER
        assert r["rejected_copies"] == [{"source": "unpaywall", "url": "https://a.example/x.pdf", "why": "an error or bot-check page"}]
