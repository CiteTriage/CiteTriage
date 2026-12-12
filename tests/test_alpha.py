"""alpha/server.py --dev routes: any job folder under jobs/ opens read-only, nothing outside it, nothing without --dev."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("flask")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "alpha"))
import server  # noqa: E402


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    job = tmp_path / "jobs" / "run_x" / "job_1"
    (job / "citations").mkdir(parents=True)
    (job / "input.json").write_text(json.dumps({"source_pdf": "C:/papers/paper one.pdf", "refs": {}, "citations": []}))
    (job / "config.json").write_text(json.dumps({"source_pdf": "C:/papers/paper one.pdf"}))
    (job / "report.md").write_text("# report")
    (tmp_path / "secret.txt").write_text("x")
    monkeypatch.setattr(server, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(server, "DEV", True)
    server.app.secret_key = "test"
    return server.app.test_client()


def test_lists_and_opens_any_job(jobs):
    listing = jobs.get("/dev").get_data(as_text=True)
    assert "run_x/job_1" in listing and "paper one.pdf" in listing
    page = jobs.get("/dev/job/run_x/job_1")
    assert page.status_code == 200
    assert "Delete this report" not in page.get_data(as_text=True)


def test_nothing_outside_jobs(jobs):
    assert jobs.get("/dev/job/run_x/job_1/../../..").status_code == 404
    assert jobs.get("/dev/job/run_x").status_code == 404   # no input.json: not a job folder


def test_live_site_has_no_dev_routes(jobs, monkeypatch):
    monkeypatch.setattr(server, "DEV", False)
    assert jobs.get("/dev").status_code == 302                  # to the login page
    with jobs.session_transaction() as s:
        s["ok"] = True
    assert jobs.get("/dev").status_code == 404
    assert jobs.get("/dev/job/run_x/job_1").status_code == 404
    assert jobs.post("/dev/quit").status_code == 404


def test_your_pdfs_tab_shows_before_and_now(tmp_path):
    job = tmp_path / "job"
    (job / "citations").mkdir(parents=True)
    (job / "input.json").write_text(json.dumps({"source_pdf": "p.pdf", "refs": {"1": {"doi": "10.1/a", "ref_text": "Ani A. Paper. 2020."}},
                                                "citations": [{"ref_number": 1, "claim": "A [1]."}]}))
    (job / "config.json").write_text(json.dumps({"read_cut": 0.33, "read_cut_abstract": 0.39}))
    (job / "citations" / "000_ref001.json").write_text(json.dumps(
        {"citation_index": 0, "ref_number": 1, "claim": "A [1].", "verdict": "SCORED", "flag_score": 0.1, "source": "abstract+full_text",
         "skipped": False, "evidence": [], "before_library": {"flag_score": 0.9, "source": "abstract", "skipped": False, "skip_reason": None}}))
    v = server.report_view(job)
    assert [(c["number"], c["before"], c["now"]) for c in v["rechecked"]] == [(1, "0.90 in Flagged: abstract only", "0.10 in Not flagged")]
    assert v["passed"][0]["rows"][0]["before"] == "0.90 in Flagged: abstract only"   # also in its usual tab
    with server.app.test_request_context():
        page = server.render_template("job.html", m={"filename": "p.pdf", "state": "done", "runs": 1}, v=v, progress="",
                                      elapsed=0, survey="", shown=5, base="/r/x", readonly=True)
    assert 'data-tab="yourpdfs"' in page and "Before: 0.90 in Flagged: abstract only · now: 0.10 in Not flagged" in page


def test_one_card_per_sentence(tmp_path):
    job = tmp_path / "job"
    (job / "citations").mkdir(parents=True)
    claim = "Patients completed ten PROMs.[1, 2, 3, 4]"
    (job / "input.json").write_text(json.dumps({"source_pdf": "p.pdf", "refs": {}, "citations": []}))
    (job / "config.json").write_text(json.dumps({"read_cut": 0.33, "read_cut_abstract": 0.39}))
    rows = [(1, 0.8, "abstract"), (2, 0.9, "abstract+full_text"), (3, 0.6, "abstract"), (4, 0.1, "abstract+full_text"), (5, 0.5, "abstract")]
    for i, (n, score, source) in enumerate(rows):
        (job / "citations" / f"{i:03d}_ref{n:03d}.json").write_text(json.dumps(
            {"citation_index": i, "ref_number": n, "claim": claim if n < 5 else "Another sentence [5].", "verdict": "SCORED",
             "flag_score": score, "source": source, "skipped": False, "evidence": [], "cited_with": 3 if n < 5 else 0}))
    v = server.report_view(job)
    # the sentence is in the tab of its highest score, with all its CHECK references; the one below the cut is named
    assert [[r["ref"] for r in s["rows"]] for s in v["full"]] == [[2, 1, 3]] and [len(s["rows"]) for s in v["abstract"]] == [1]
    assert v["full"][0]["elsewhere"] == "[4] (0.10, under Not flagged)" and v["full"][0]["together"] == 3
    with server.app.test_request_context():
        page = server.render_template("job.html", m={"filename": "p.pdf", "state": "done", "runs": 1}, v=v, progress="",
                                      elapsed=0, survey="", shown=5, base="/r/x", readonly=True)
    assert page.count(claim) == 2   # once in Full text, once in Not flagged
    assert "Also cited in this sentence: [4] (0.10, under Not flagged)." in page


def test_a_rejected_pdf_is_named(tmp_path):
    job = tmp_path / "job"
    (job / "citations").mkdir(parents=True); (job / "fulltext").mkdir(); (job / "refs").mkdir()
    (job / "input.json").write_text(json.dumps({"source_pdf": "p.pdf", "refs": {"64": {"doi": "10.1093/sleep/31.11.1601", "ref_text": "Valko PO. Validation of the FSS. Sleep 2008."}},
                                                "citations": [{"ref_number": 64, "claim": "A [64]."}]}))
    (job / "config.json").write_text(json.dumps({"read_cut": 0.33, "read_cut_abstract": 0.39}))
    (job / "refs" / "064.json").write_text(json.dumps({"status": "found", "doi": "10.1093/sleep/31.11.1601", "title": "Validation of the FSS"}))
    (job / "fulltext" / "064.json").write_text(json.dumps({"status": "not_found", "library_rejected": {"file": "10.1093_sleep_31.11.1601.pdf", "size": 9}}))
    (job / "citations" / "000_ref064.json").write_text(json.dumps(
        {"citation_index": 0, "ref_number": 64, "claim": "A [64].", "verdict": "SCORED", "flag_score": 0.7, "source": "abstract",
         "skipped": False, "evidence": [], "before_library": {"flag_score": 0.7, "source": "abstract", "skipped": False, "skip_reason": None}}))
    v = server.report_view(job)
    assert v["rejected"] == [{"n": 64, "title": "Validation of the FSS"}] and v["open_refs"][0]["rejected"]
    with server.app.test_request_context():
        page = server.render_template("job.html", m={"filename": "p.pdf", "state": "done", "runs": 2}, v=v, progress="",
                                      elapsed=0, survey="", shown=5, base="/r/x", readonly=True)
    assert "The PDF you added for <b>[64]</b>" in page and "the PDF you added is not this paper" in page


def test_upload_takes_pdf_and_docx_by_content(tmp_path):
    import io
    import zipfile
    from werkzeug.datastructures import FileStorage

    def upload(name, data):
        return server._paper_suffix(FileStorage(io.BytesIO(data), filename=name))

    docx = io.BytesIO()
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", "<w:document/>")
    assert upload("a.pdf", b"%PDF-1.7 ...") == ".pdf"
    assert upload("draft.docx", docx.getvalue()) == ".docx"
    assert upload("a.xml", b'<?xml version="1.0"?><!DOCTYPE article><article dtd-version="1.2">') == ".xml"
    assert upload("notes.md", b"# Draft\n\nText [1].") == ".md"
    assert upload("draft.doc", b"\xd0\xcf\x11\xe0 old Word") == ""
    assert upload("fake.docx", b"PK\x03\x04 not a zip") == ""
    assert upload("a.xlsx.docx", _zip({"xl/workbook.xml": "<x/>"})) == ""
    assert server._safe_name("My draft v2.docx", ".docx") == "My draft v2.docx"


def _zip(files):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_same_paper_twice_told_apart_by_upload_time(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WORK", tmp_path)
    monkeypatch.setattr(server, "DEV", True)
    server.app.secret_key = "test"
    times = {"a": server.time.mktime((2026, 11, 10, 15, 16, 0, 0, 0, -1)),
             "b": server.time.mktime((2026, 11, 10, 15, 21, 0, 0, 0, -1))}
    for jid, t in times.items():
        (tmp_path / jid).mkdir()
        (tmp_path / jid / "meta.json").write_text(json.dumps(
            {"id": jid, "filename": "draft.docx", "state": "done", "created": t, "kind": "check", "runs": 1}))
    client = server.app.test_client()
    with client.session_transaction() as s:
        s["jobs"] = ["a", "b"]
    home = client.get("/").get_data(as_text=True)
    assert "10 Nov 15:16" in home and "10 Nov 15:21" in home


def _pdf_bytes(title: str) -> bytes:
    """A one-page PDF with a title line and enough body text (over 500 characters) to count as a paper."""
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 800), title + "\n\n" + "Methods and results of the study were reported. " * 20, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def test_a_reference_pdf_that_is_not_that_paper_is_refused_at_upload(tmp_path, monkeypatch):
    import io
    jid = "A" * 16
    job = tmp_path / jid / "jobs" / "job_1"
    (job / "citations").mkdir(parents=True); (job / "refs").mkdir(); (job / "fulltext").mkdir()
    (job / "input.json").write_text(json.dumps({"source_pdf": "p.pdf", "refs": {"64": {"doi": "10.1093/sleep/31.11.1601",
        "ref_text": "Valko PO, Bassetti CL. Validation of the fatigue severity scale in a Swiss cohort. Sleep 2008;31:1601-7."}},
        "citations": [{"ref_number": 64, "claim": "A [64]."}]}))
    (job / "config.json").write_text(json.dumps({"read_cut": 0.33}))
    (job / "refs" / "064.json").write_text(json.dumps({"status": "found", "doi": "10.1093/sleep/31.11.1601",
                                                       "title": "Validation of the Fatigue Severity Scale in a Swiss Cohort"}))
    (tmp_path / jid / "meta.json").write_text(json.dumps({"id": jid, "filename": "p.pdf", "state": "done", "created": 0,
                                                          "kind": "check", "runs": 1, "job": "jobs/job_1"}))
    monkeypatch.setattr(server, "WORK", tmp_path)
    monkeypatch.setattr(server, "DEV", True)
    monkeypatch.setattr(server, "_pending", [])
    server.app.secret_key = "test"
    client = server.app.test_client()
    library = tmp_path / jid / "library" / "10.1093_sleep_31.11.1601.pdf"

    wrong = _pdf_bytes("Persistent symptoms after COVID-19: a cohort study of outpatients")
    r = client.post(f"/r/{jid}/pdfs", data={"ref_64": (io.BytesIO(wrong), "other.pdf")}, content_type="multipart/form-data",
                    follow_redirects=True)
    page = r.get_data(as_text=True)
    assert "other.pdf is not [64] Validation of the Fatigue Severity Scale in a Swiss Cohort" in page
    assert not library.exists() and server._pending == []

    right = _pdf_bytes("Validation of the Fatigue Severity Scale in a Swiss Cohort")
    client.post(f"/r/{jid}/pdfs", data={"ref_64": (io.BytesIO(right), "valko.pdf")}, content_type="multipart/form-data")
    assert library.exists() and server._pending == [jid]


def test_developer_view_only_in_the_dev_copy(jobs, monkeypatch):
    job = server.JOBS / "run_x" / "job_1"
    (job / "refs").mkdir(); (job / "fulltext").mkdir()
    (job / "input.json").write_text(json.dumps({"source_pdf": "p.pdf", "refs": {"1": {"doi": "10.1/a", "ref_text": "Ani A. A printed entry. 2020."},
                                                                               "2": {"ref_text": "Bo B. Lost paper. 2019."}},
                                                "citations": [{"ref_number": 1, "claim": "A [1]."}, {"ref_number": 2, "claim": "B [2]."}]}))
    (job / "config.json").write_text(json.dumps({"read_cut": 0.33, "read_cut_abstract": 0.39}))
    (job / "verify_summary.json").write_text(json.dumps({"timing": {"total_wall_s": 12.5, "http_backoff": {}}}))
    (job / "refs" / "001.json").write_text(json.dumps({"status": "found", "doi": "10.1/a", "title": "A paper", "abstract": "Text."}))
    (job / "refs" / "002.json").write_text(json.dumps({"status": "not_found", "reason": "no deterministic source found the reference"}))
    (job / "fulltext" / "001.json").write_text(json.dumps({"status": "not_oa", "reason": "no_oa_url"}))
    (job / "citations" / "000_ref001.json").write_text(json.dumps(
        {"citation_index": 0, "ref_number": 1, "claim": "A [1].", "verdict": "SCORED", "flag_score": 0.8, "source": "abstract",
         "skipped": False, "evidence": [], "kev_claim": "A [1].", "kev": {"overstates": 0.8}}))
    (job / "citations" / "001_ref002.json").write_text(json.dumps(
        {"citation_index": 1, "ref_number": 2, "claim": "B [2].", "verdict": "SCORED", "flag_score": None, "skipped": True,
         "skip_reason": "ref_not_found", "evidence": []}))
    page = jobs.get("/dev/debug/run_x/job_1").get_data(as_text=True)
    assert "Developer view" in page and "Ani A. A printed entry. 2020." in page and "overstates 0.800" in page
    assert "12.5 s" in page and "no deterministic source found the reference" in page and "not_oa · no_oa_url" in page
    assert "Developer view" not in jobs.get("/dev/job/run_x/job_1").get_data(as_text=True)
    monkeypatch.setattr(server, "DEV", False)
    with jobs.session_transaction() as s:
        s["ok"] = True
    assert jobs.get("/dev/debug/run_x/job_1").status_code == 404


def test_reading_links_named_by_what_they_are():
    assert server._link_label("free copy", "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/") == "PMC page"
    assert server._link_label("free copy", "https://hdl.handle.net/1/2") == "repository copy (hdl.handle.net)"
    assert server._link_label("free copy", "https://pure.eur.nl/ws/files/1.pdf") == "repository copy (pure.eur.nl)"
    assert server._link_label("free copy", "https://www.nature.com/articles/x") == "publisher page (nature.com)"
    assert server._link_label("free copy", "https://doi.org/10.1/b") == "DOI link"
    assert server._link_label("search", "https://scholar.google.com/scholar?q=x") == "Scholar search"
    assert server._link_label("DOI", "https://doi.org/10.1/a") == "DOI"
