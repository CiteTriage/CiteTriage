import json

import pytest
import fetch_full_text
import report
import sources
import verdict
import verify_citations

FRAGMENT = verdict.fragment   # the real one; conftest stubs it

ABSTRACT = "Fatigue was common after infection. Most patients recovered within a year."
FULL_TEXT = (
    "Introduction\n\n"
    "Fatigue was common after infection.\n"
    "We recruited 412 adults from three hospitals in 2021 and followed them for two years.\n"
    "Exercise capacity fell by 20% in patients with post-exertional malaise.\n"
    "Statistical analyses were performed in R.\n"
    "Mitochondrial respiration was reduced in muscle biopsies from patients with malaise.\n"
)


PDF_TEXT = (
    "BMJ: first published as 10.1136/bmj.m3026\n"
    "Patients who recovered slowly were offered addi-\n"
    "tional telephone support from community\n"
    "teams. Most returned to work within a year.\n"
    "BMJ: first published as 10.1136/bmj.m3026\n"
    "A second page of findings about breathlessness\n"
    "after COVID-19 in primary care settings.\n"
    "BMJ: first published as 10.1136/bmj.m3026\n"
    "References\n"
    "1. Smith J. Another paper about telephone support in primary care. BMJ 2020.\n"
)


class TestSentences:
    def test_drops_short(self):
        ss = verdict.sentences(FULL_TEXT)
        assert "Introduction Fatigue was common after infection." in ss   # no newlines kept: one run
        assert "We recruited 412 adults from three hospitals in 2021 and followed them for two years." in ss

    def test_pdf_lines_joined_headers_and_refs_dropped(self):
        ss = verdict.sentences(PDF_TEXT)
        assert ss == ["Patients who recovered slowly were offered additional telephone support from community teams.",
                      "Most returned to work within a year.",
                      "A second page of findings about breathlessness after COVID-19 in primary care settings."]

    def test_long_run_cut_into_chunks(self):
        ss = verdict.sentences(" ".join(["word%d" % i for i in range(300)]))
        assert len(ss) > 1 and all(len(s) <= 420 for s in ss)


class TestRetrieve:
    def test_best_matches_in_document_order_skipping_abstract(self):
        claim = "Patients with post-exertional malaise had lower exercise capacity and reduced mitochondrial respiration [12]."
        got = verdict.retrieve(claim, ABSTRACT, FULL_TEXT, k=2)
        texts = [s for _, s in got]
        assert texts == ["Exercise capacity fell by 20% in patients with post-exertional malaise.",
                         "Mitochondrial respiration was reduced in muscle biopsies from patients with malaise."]
        assert sorted(r for r, _ in got) == [0, 1]

    def test_abstract_sentence_never_retrieved(self):
        got = verdict.retrieve("Fatigue was common after infection [3].", ABSTRACT, FULL_TEXT, k=10)
        assert "Fatigue was common after infection." not in [s for _, s in got]

    def test_empty_text(self):
        assert verdict.retrieve("claim", ABSTRACT, "") == []

    def test_preprint_footer_not_a_passage(self):
        # medRxiv's page footer, the long line inside a sentence a page break split (PMC8212884's reference 11), and
        # bioRxiv's on one line on a web page
        page = ("bioRxiv preprint\nThe copyright holder for this preprint\nthis version posted May 1, 2020.\n"
                "All rights reserved. No reuse allowed without permission.\n")
        text = FULL_TEXT + "More Asians were infected in the cohort (est. 0.32, women;\n" + page + \
            "(which was not certified by peer review) is the author/funder, who has granted medRxiv a license to display " \
            "the preprint in perpetuity.\n" + page + "est. 0.32, men) than in the county.\n" + page + \
            "NOTE: This preprint reports new research that has not been certified by peer review and should not be used " \
            "to guide clinical practice.\n"
        got = [s for _, s in verdict.retrieve("Asians were infected more often in the cohort [4].", ABSTRACT, text, k=10)]
        assert "More Asians were infected in the cohort (est. 0.32, women; est. 0.32, men) than in the county." in got
        assert not any(w in s for s in got for w in ("author/funder", "peer review", "reuse", "copyright", "posted"))
        web = ("Mice were infected with the virus. Copyright The copyright holder for this preprint is the author/funder, who has "
               "granted bioRxiv a license to display the preprint in perpetuity. It is made available under a CC-BY 4.0 "
               "International license . Lungs were taken.")
        assert verdict.sentences(web) == ["Mice were infected with the virus.", "Copyright Lungs were taken."]


class TestMarkClaim:
    @pytest.mark.parametrize("claim, ref, expected", [
        ("exertion[1][,][8][,][10].", 8, "exertion[1]."),                      # split superscripts
        ("malaise[23][–][26], we measured", 24, "malaise[1], we measured"),     # split range
        ("opinions [5, 7, 10, 12] and [3].", 10, "opinions [1] and [2]."),      # other groups numbered
        ("functioning [2–4].", 3, "functioning [1]."),
        ("over time (2, 3).", 3, "over time [1]."),                             # parenthesised style
        ("PNAS style ( 3, 24, 28 ) here", 24, "PNAS style [1] here"),
        ("a[1][2] b", 2, "a[1] b"),
    ])
    def test_cited_group_becomes_1(self, claim, ref, expected):
        assert verdict.mark_claim(claim, ref) == (expected, 1)

    def test_paren_left_alone_when_target_in_brackets(self):
        assert verdict.mark_claim("infection [1]. Rates in 2021 (3) rose", 1) == ("infection [1]. Rates in 2021 (3) rose", 1)

    def test_unfound_ref_unchanged(self):
        assert verdict.mark_claim("no marker here", 5) == ("no marker here", 5)

    def test_author_year(self):
        claim = "Shown in 2015 (Allan et al., 2007; Caskey et al., 2015, 2017) and by Lee (2020)."
        markers = ["Allan et al., 2007", "Caskey et al., 2015", "2017", "Lee (2020)"]
        assert verdict.mark_claim(claim, 12, "2017", markers) == \
            ("Shown in 2015 ([2]; [3], [1]) and by [4].", 1)
        assert verdict.mark_claim(claim, 3, "Lee (2020)", markers) == \
            ("Shown in 2015 ([2]; [3], [4]) and by [1].", 1)

    def test_author_year_marker_not_in_claim(self):
        assert verdict.mark_claim("no such text", 4, "Smith, 2010") == ("no such text", 4)


def test_reference_text_format():
    assert verdict.reference_text(ABSTRACT, []) == ABSTRACT
    assert verdict.reference_text(ABSTRACT, [(1, "B."), (0, "A.")]) == ABSTRACT + "\n\nFrom the full text:\n- B.\n- A."


class TestScore:
    @pytest.fixture(autouse=True)
    def params(self, monkeypatch):
        monkeypatch.setattr(verdict, "_params", {
            "features": ["states", "overstates"],
            "inputs": {"top10": {"mean": [0.5, 0.5], "sd": [0.25, 0.25], "w": [-1.0, 1.0, 0.0], "cut": 0.5}}})

    def test_logit_of_standardised_answers(self):
        assert verdict.score({"states": 0.1, "overstates": 0.8}, "top10") == pytest.approx(2.8)

    def test_text_stating_it_scores_lower(self):
        assert verdict.score({"states": 0.9, "overstates": 0.2}, "top10") < verdict.score(
            {"states": 0.1, "overstates": 0.8}, "top10")


def test_regression_pair_covers_both_inputs():
    p = json.loads((verdict.PARAMS_PATH.parent / "verdict_params_d3mini.json").read_text(encoding="utf-8"))
    for input_type in ("abstract", "top10"):
        q = p["inputs"][input_type]
        assert len(q["mean"]) == len(q["sd"]) == len(p["features"]) == len(q["w"]) - 1


def test_default_pair_scores_the_one_question_as_it_is(monkeypatch):
    p = json.loads(verdict.PARAMS_PATH.read_text(encoding="utf-8"))
    assert p["features"] == p["ask"] == ["overstates"] and "inputs" not in p and p["claim_only"] is False
    assert p["read_cut"] < p["read_cut_abstract"] and "first_cut" not in p
    assert [b[0] for b in p["score_bands"]] == sorted(b[0] for b in p["score_bands"]) and 0 < p["score_bands_bad"] < 1
    monkeypatch.setattr(verdict, "_params", p)
    assert verdict.score({"overstates": 0.37, "methods_claimonly": 0.9}, "top10") == 0.37


def test_one_question_pair_asks_no_claim_only_questions(monkeypatch):
    monkeypatch.setattr(verdict, "_params", {"features": ["overstates"], "ask": ["overstates"], "claim_only": False})
    posted = []
    monkeypatch.setattr(verdict, "_post", lambda url, body: posted.append(body) or {"overstates": {"noul": 0.4}})
    out = verdict.ask_model({"ref_number": 1, "claim": "X [1].", "abstract": "Y."}, "http://x")
    assert out == {"overstates": 0.4} and len(posted) == 1


def test_entry_pair_shows_the_reference_entry_above_its_text(monkeypatch):
    posted = []
    monkeypatch.setattr(verdict, "_post", lambda url, body: posted.append(body) or {"overstates": {"noul": 0.4}})
    item = {"ref_number": 1, "claim": "We used the BH method [1].", "abstract": "FDR."}
    for pair in ({"ask": ["overstates"], "claim_only": False}, {"ask": ["overstates"], "claim_only": False, "entry": True}):
        monkeypatch.setattr(verdict, "_params", pair)
        entry = verdict.entry_text("Benjamini Y, Hochberg Y. **Controlling the false discovery rate.** JRSS B 1995.")
        verdict.ask_model({**item, "entry": entry}, "http://x")
    without, with_entry = posted[0]["state"], posted[1]["state"]
    assert "REFERENCE 1:" not in without and without == verdict.STATE.format(ref=1, claim=item["claim"], abstract="FDR.")
    assert ('"We used the BH method [1]."\n\nREFERENCE 1:\nBenjamini Y, Hochberg Y. Controlling the false discovery rate. '
            'JRSS B 1995.\n\nREFERENCE TEXT') in with_entry
    assert verdict.entry_text(None) is None


def test_europepmc_front_matter_and_ref_list_dropped(monkeypatch):
    class Resp:
        text = ("<article><front><journal-id>Nat Med</journal-id><issn>1078-8956</issn>"
                "<article-title>Long COVID</article-title></front><body><p>" + "Body text. " * 100 + "</p></body>"
                "<back><ref-list id=\"rl1\"><ref><mixed-citation>Ani N. Post-COVID-19 condition. 2023.</mixed-citation>"
                "</ref></ref-list></back></article>")

        def raise_for_status(self):
            pass
    listing = type("Listing", (Resp,), {"text": "<Key>PMC1.1/PMC1.1.xml</Key>"})
    monkeypatch.setattr(fetch_full_text.requests, "get", lambda url, **k: listing() if url == sources.PMC_BUCKET else Resp())
    text = sources.pmc_fulltext_xml("PMC1")
    assert text.startswith("Body text.") and "1078-8956" not in text and "Ani N" not in text


STORED_ANSWERS = {"states": 0.1, "overstates": 0.8, "same_topic": 0.9, "methods_claimonly": 0.1, "wrong_doc": 0.1}


def _job(tmp_path, results, model="Kev-4B (verdict.py)", input_data=None):
    """A job dir holding these citation results."""
    (tmp_path / "citations").mkdir()
    (tmp_path / "config.json").write_text(json.dumps(
        {"job_id": "job_x", "timestamp": "2026-10-29T12:00:00", "checker_model": model, **_CUT}))
    (tmp_path / "input.json").write_text(json.dumps({"source_pdf": "paper.pdf", **(input_data or {})}))
    for r in results:
        (tmp_path / "citations" / ("%03d.json" % r["citation_index"])).write_text(json.dumps(r))
    return tmp_path


def _scored(i, score, **fields):
    return {"citation_index": i, "ref_number": i + 1, "claim": "Claim %d [%d]." % (i, i + 1), "verdict": "SCORED",
            "flag_score": score, "source": "abstract+full_text", "evidence": ["Evidence for %d." % i], "kev": STORED_ANSWERS,
            "skipped": False, "skip_reason": None, **fields}


def _skipped(i, reason):
    return {"citation_index": i, "ref_number": i + 1, "claim": "Skipped %d." % i, "verdict": None, "skipped": True,
            "skip_reason": reason}


_CUT = {}


@pytest.fixture
def read_cut():
    """The job config's read_cut and note, of the test's choosing."""
    _CUT.clear()
    return _CUT.update


def test_report_sorts_citations_by_read_cut(tmp_path, read_cut):
    read_cut(read_cut=0.1, read_cut_note="Expected to let through few bad citations.")
    results = [_scored(i, s) for i, s in enumerate([0.9, -1.2, 2.5, 0.1, -0.4])]
    results[2]["kev"] = dict(STORED_ANSWERS, methods_claimonly=0.7)
    md = report.generate(_job(tmp_path, results + [_skipped(5, "no_abstract")]))
    assert "| CHECK | 3 |" in md and "| NOT CHECKED | 1 |" in md and "| NO PROBLEM FOUND | 2 |" in md
    assert "| **Total** | **6** |" in md and "Expected to let through few bad citations." in md
    read, rest = md.split("## CHECK (3)")[1].split("## NOT CHECKED (1)")
    assert read.index("#1  ·  Citation 3") < read.index("#2  ·  Citation 1") < read.index("#3  ·  Citation 4")  # at the cut
    assert "- Evidence for 2." in read and "May be a methods citation" in read and "text states it 0.10" in read
    passed = rest.split("## NO PROBLEM FOUND (2)")[1]
    assert passed.index("- #4 · Citation 5 · Ref [5] · score -0.40 · Claim 4 [5].") < passed.index("- #5 · Citation 2 ·")
    assert "CHECK FIRST" not in md and "CHECK IF TIME" not in md and "supported" not in md.lower() and " fine" not in md.lower()


def test_report_tiers_group_citations_by_reference(tmp_path, read_cut):
    read_cut(read_cut=0.0, first_cut=1.0)   # an old job's first_cut is ignored
    results = [_scored(0, 2.0), _scored(1, 0.5), _scored(2, 1.5, ref_number=1), _scored(3, -1.0), _scored(4, 1.0)]
    job = _job(tmp_path, results + [_skipped(5, "no_abstract")], input_data={"refs": {"1": {"doi": "10.1/a"}}})
    (job / "refs").mkdir()
    (job / "refs" / "005.json").write_text(json.dumps({"title": "A fetched title"}))
    md = report.generate(job)
    assert "| CHECK | 4 |" in md and "| NOT CHECKED | 1 |" in md and "| NO PROBLEM FOUND | 1 |" in md
    assert "CHECK FIRST" not in md and "CHECK IF TIME" not in md and "read CHECK from the top" in md
    check = md.split("## CHECK (4)")[1].split("## NOT CHECKED")[0]
    assert "### Ref [1]  ·  doi:10.1/a  ·  2 citations" in check and "### Ref [5]  ·  A fetched title" in check
    assert check.index("#1  ·  Citation 1") < check.index("#2  ·  Citation 3") < check.index("#3  ·  Citation 5") < check.index("#4  ·  Citation 2")
    assert "4 citations of 3 references" in check

    out = report.compact(job)
    assert "paper.pdf: 6 citations, CHECK 4, NOT CHECKED 1, NO PROBLEM FOUND 1" in out
    assert "1 | [1] | +2.00 | Claim 0 [1]. | Evidence for 0." in out and "Claim 1 [2]." in out and "Claim 3 [4]." not in out
    assert "--citation N" in out

    (job / "refs" / "001.json").write_text(json.dumps({"abstract": "The whole abstract."}))
    assert "Abstract:\nThe whole abstract." in report.citation_detail(job, 1)
    assert report.citation_detail(job, 2).startswith("CHECK  ·  Ref [2]")
    assert report.citation_detail(job, 4).startswith("NO PROBLEM FOUND  ·  Ref [4]")
    assert "no abstract" in report.citation_detail(job, 6) and "No citation 9" in report.citation_detail(job, 9)


def test_report_not_checked_gives_plain_reasons(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    results = [_skipped(i, reason) for i, reason in enumerate(
        ["ref_not_found", "no_abstract", "webpage_ref", "methods_citation", "error: Kev-4B at http://x: timeout"])]
    results.append({"citation_index": 5, "ref_number": 6, "claim": "No outcome.", "verdict": None, "skipped": False})
    md = report.generate(_job(tmp_path, results, input_data={"refs": {"1": {"ref_text": "Smith J. A title. 2020."}}}))
    for line in ["- Citation 1 · Ref [1] · reference not found · Skipped 0.", "- Citation 2 · Ref [2] · no abstract ·",
                 "- Citation 3 · Ref [3] · web page only ·", "- Citation 4 · Ref [4] · methods citation ·",
                 "- Citation 5 · Ref [5] · error · Skipped 4.", "- Citation 6 · Ref [6] · not scored · No outcome."]:
        assert line in md
    assert "| CHECK | 0 |" in md and "| NOT CHECKED | 6 |" in md and "| NO PROBLEM FOUND | 0 |" in md


def test_report_without_a_reference_list_says_so_and_lists_nothing(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    md = report.generate(_job(tmp_path, [_skipped(i, "ref_not_found") for i in range(3)]))
    assert "No reference list was found in the paper text." in md and "3 citations" in md
    assert "Citation 1" not in md and "## Summary" not in md


def test_report_citations_a_run_left_out_are_not_checked(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    cited = [{"ref_number": 1, "claim": "Claim 0 [1]."}, {"ref_number": 2, "claim": "Never reached [2]."}]
    md = report.generate(_job(tmp_path, [_scored(0, -1.0)], input_data={"citations": cited}))
    assert "- Citation 2 · Ref [2] · not run in this job · Never reached [2]." in md
    assert "| NOT CHECKED | 1 |" in md and "| **Total** | **2** |" in md


def test_report_says_what_a_citation_was_checked_on(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    md = report.generate(_job(tmp_path, [
        _scored(0, 1.0, source="abstract", evidence=[], full_text_status="not_oa"),
        _scored(1, 1.0, source="webpage", evidence=[]),
        _scored(2, 1.0),
        _scored(3, -1.0, source="abstract", evidence=[]),
        _scored(4, -1.0, source="webpage", evidence=[])]))
    read, passed = md.split("## NO PROBLEM FOUND")
    assert "*Note: checked on abstract only (full text: not_oa).*" in read and "*Note: checked on a web page.*" in read
    assert read.count("Note:") == 2
    assert "· score -1.00 · checked on abstract only · Claim 3 [4]." in passed
    assert "· score -1.00 · checked on a web page · Claim 4 [5]." in passed


def test_report_lists_references_without_a_citation(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    refs = {"1": {"doi": "10.1/a"}, "2": {"doi": "10.1/b"}, "10": {"url": "https://x.org/y"},
            "3": {"ref_text": "Smith J. A paper. 2020."}, "4": {"doi": None, "url": None, "ref_text": None}}
    md = report.generate(_job(tmp_path, [_scored(0, 1.0)],
                              input_data={"refs": refs, "citations": [{"ref_number": 1, "claim": "Claim 0 [1]."}]}))
    section = md.split("## No citation found in the text (4)")[1]
    assert "- [2] doi:10.1/b\n- [3] Smith J. A paper. 2020.\n- [4] (empty entry)\n- [10] https://x.org/y" in section
    assert "[1] doi:10.1/a" not in md


def test_report_without_read_cut_ranks_and_passes_nothing(tmp_path, read_cut):
    read_cut()
    md = report.generate(_job(tmp_path, [_scored(0, -3.0), _scored(1, 2.0), _skipped(2, "no_abstract")]))
    assert "The read cutoff is not set" in md and "| RANKED, CUTOFF NOT SET | 2 |" in md
    assert "NO PROBLEM FOUND" not in md and "| CHECK |" not in md and "| NOT CHECKED | 1 |" in md
    assert md.index("#1  ·  Citation 2") < md.index("#2  ·  Citation 1")     # everything in full, none as a pass


def test_report_fixed_cut_old_jobs_use_their_scores(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    md = report.generate(_job(tmp_path, [_scored(0, 1.0, verdict="FLAGGED"), _scored(1, -1.0, verdict="NOT_FLAGGED")]))
    assert "| CHECK | 1 |" in md and "| NO PROBLEM FOUND | 1 |" in md


def test_report_checker_jobs_keep_their_layout(tmp_path):
    results = [{"citation_index": 0, "ref_number": 1, "claim": "C", "verdict": "SUPPORTED", "confidence_score": 0.9,
                "source": "abstract", "reasoning": "Because."}, _skipped(1, "no_abstract")]
    md = report.generate(_job(tmp_path, results, model="hf.co/sebsigma/SemanticCite-Checker-Qwen3-4B:Q4_K_M"))
    assert "| Verdict | Count |" in md and "## SUPPORTED (1)" in md and "## SKIPPED (1)" in md
    assert "### Citation 1  ·  Ref [1]  conf 0.90  [abstract]" in md and "*Skipped: no_abstract*" in md
    assert "| CHECK |" not in md and "NOT CHECKED" not in md


@pytest.mark.parametrize("claim, expected", [
    ("Indeed, obesity is characterized by resistance to FGF21[1] and there is notable interest in FGF21 as a therapy.[2]",
     "Indeed, obesity is characterized by resistance to FGF21[1]."),
    ("Obese mice have reduced striatal D2 receptors ([1]), a deficit which has been shown to impair the ability to inhibit ([2]).",
     "Obese mice have reduced striatal D2 receptors ([1])."),
    ("Aging is marked by a progressive deterioration of cells over time ([1]; [2]), which contributes to metabolic diseases ([3]).",
     "Aging is marked by a progressive deterioration of cells over time ([1]; [2])."),
    ("Kim et al.[1] demonstrated airborne transmission in ferrets.", None),                        # subject before the marker
    ("Previous work by Smith and colleagues [1] has shown that X reduces Y in mice and rats.", None),
    ("A long sentence with the claim before the marker and then a report [1] showed that it held.", None),
    ("Rates of infection were high in the first wave of the pandemic [1].", None),                  # nothing after it
    ("Rates of infection were high in the first wave [1] (Figure 1A).", None),                     # a short tail
    ("no marker here at all in this rather long sentence", None),
])
def test_cut_claim(claim, expected):
    assert verdict.cut_claim(claim) == (expected or claim)


@pytest.mark.parametrize("claim,expected", [
    ("Post-COVID-19 condi- tions and neurode- generative disease [1].", "Post-COVID-19 conditions and neurodegenerative disease [1]."),
    ("The replica\xad tion of HCV [1].", "The replication of HCV [1]."),
    ("The findings sug‑ gest a role [1].", "The findings suggest a role [1]."),
    ("In low- and middle-income countries, pre- or post-exposure [1].", None),
    ("Complement- mediated injury and well- being [1].", "Complement-mediated injury and well-being [1]."),
    ("IL-6 and 10- 20 mg [1].", None),
])
def test_join_breaks(claim, expected):
    assert verdict.join_breaks(claim) == (expected or claim)


# --- Refs without an abstract: pages and full texts ---

PAGE = ("Long COVID affects about two million people in the United Kingdom according to the survey. " * 30)
ANSWERS = dict.fromkeys(list(verdict.NOUL) + ["methods_claimonly", "category_claimonly"], 0.1)
ANSWERS.update(verdict5="SUPPORTED", verdict5_probs={})
CITATION = {"ref_number": 3, "claim": "Long COVID affects two million people in the UK [3]."}
REFS = {"3": {"doi": None, "url": "https://www.ons.gov.uk/survey", "ref_text": None}}
PAGE_REF = {"status": "found", "content_type": "webpage", "title": "https://www.ons.gov.uk/survey", "abstract": "nav"}


def _verify(monkeypatch, tmp_path, ref_result, text=PAGE, wrong_doc=0.1, refs=REFS, citation=CITATION):
    monkeypatch.setattr(verify_citations, "fetch_page", lambda url, n: (
        {"status": "found", "text": text, "source": "webpage"} if text else {"status": "not_found"}))
    monkeypatch.setattr(verify_citations, "fetch_fulltext_deterministic", lambda e: (
        {"status": "found", "text": text, "source": "europepmc"} if text else None))
    asked = []
    monkeypatch.setattr(verdict, "ask_model", lambda item, url, **kw: asked.append(item) or {**ANSWERS, "wrong_doc": wrong_doc})
    return verify_citations.verify_citation(0, citation, tmp_path, refs, ref_result), asked


def test_webpage_ref_scored_on_page_text(monkeypatch, tmp_path):
    r, asked = _verify(monkeypatch, tmp_path, PAGE_REF)
    assert r["verdict"] == "SCORED" and r["source"] == "webpage"
    assert asked[0]["abstract"].startswith("From the full text:\n- Long COVID")


def test_printed_entry_reaches_the_model(monkeypatch, tmp_path):
    monkeypatch.setattr(verdict, "_params", {**verdict.params(), "entry": True})
    refs = {"3": {"doi": None, "url": "https://www.ons.gov.uk/survey", "ref_text": "ONS. **Long COVID survey.** 2023."}}
    r, asked = _verify(monkeypatch, tmp_path, PAGE_REF, refs=refs)
    assert asked[0]["entry"] == r["kev_entry"] == "ONS. Long COVID survey. 2023."


def test_year_goes_into_the_task_line(monkeypatch):
    posted = []
    monkeypatch.setattr(verdict, "_post", lambda url, body: posted.append(body) or {"overstates": {"noul": 0.4}})
    monkeypatch.setattr(verdict, "_params", {"ask": ["overstates"], "claim_only": False})
    item = {"ref_number": 1, "claim": "Arrays are still cheaper [1].", "abstract": "Arrays cost less."}
    verdict.ask_model(item, "http://x")
    verdict.ask_model({**item, "year": 2011, "context": "Sequencing costs fell."}, "http://x")
    assert posted[0]["state"] == verdict.STATE.format(ref=1, **{k: item[k] for k in ("claim", "abstract")})
    assert posted[1]["state"].startswith("TASK: check whether a cited reference supports the sentence that cites it. "
                                         "The citing paper is from 2011; judge the sentence as of then.\n\nPRECEDING TEXT")


def test_prev_gate_gives_the_sentence_before(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(verdict, "standalone", lambda claim, ref, url=None: seen.append(claim) or alone)
    monkeypatch.setattr(verify_citations, "PAPER_YEAR", 2020)
    cit = {**CITATION, "prev_sentence": "The ONS runs a monthly survey [2]."}
    monkeypatch.setattr(verdict, "_params", {**verdict.params(), "prev_gate": 0.5, "year": True})
    for alone, context in ((0.2, "The ONS runs a monthly survey."), (0.9, None)):   # P(no) 0.8 and 0.1 against the gate 0.5
        r, asked = _verify(monkeypatch, tmp_path, PAGE_REF, citation=cit)
        assert r["standalone"] == alone and r["kev_context"] == asked[0]["context"] == context
        assert r["kev_year"] == asked[0]["year"] == 2020
    assert seen == [CITATION["claim"]] * 2   # the claim as printed: fragment's state, asked in its request
    monkeypatch.setattr(verdict, "_params", {k: v for k, v in verdict.params().items() if k not in ("prev_gate", "year")})
    r, asked = _verify(monkeypatch, tmp_path, PAGE_REF, citation=cit)
    assert len(seen) == 2 and r["standalone"] is None and r["kev_context"] is None and asked[0]["year"] is None


def test_context_text_drops_numbered_markers():
    assert verdict.context_text("Vpx degrades SAMHD1 [126,127]. Smith (2020) agreed (3, 4). In all 14% (15,776) (1,2).") == (
        "Vpx degrades SAMHD1. Smith (2020) agreed. In all 14% (15,776).")


def test_webpage_ref_without_text_stays_skipped(monkeypatch, tmp_path):
    r, asked = _verify(monkeypatch, tmp_path, PAGE_REF, text=None)
    assert r["skip_reason"] == "webpage_ref" and not asked


def test_short_page_stays_skipped(monkeypatch, tmp_path):
    r, asked = _verify(monkeypatch, tmp_path, PAGE_REF, text="Page not found. " * 10)
    assert r["skip_reason"] == "webpage_ref" and not asked


def test_page_wrong_doc_answer_stays_skipped(monkeypatch, tmp_path):
    r, _ = _verify(monkeypatch, tmp_path, PAGE_REF, wrong_doc=0.9)
    assert r["skipped"] and r["skip_reason"] == "webpage_ref"


def test_no_abstract_scored_on_full_text(monkeypatch, tmp_path):
    rec = {"status": "found", "content_type": "abstract", "doi": "10.1/x", "abstract": None}
    r, asked = _verify(monkeypatch, tmp_path, rec)
    assert r["verdict"] == "SCORED" and r["source"] == "full_text"
    assert asked[0]["abstract"].startswith("From the full text:")


def test_no_abstract_without_full_text_stays_skipped(monkeypatch, tmp_path):
    rec = {"status": "found", "content_type": "abstract", "doi": "10.1/x", "abstract": None}
    r, asked = _verify(monkeypatch, tmp_path, rec, text=None)
    assert r["skip_reason"] == "no_abstract" and not asked


def test_abstract_path_unchanged(monkeypatch, tmp_path):
    rec = {"status": "found", "content_type": "abstract", "doi": "10.1/x", "abstract": ABSTRACT}
    r, asked = _verify(monkeypatch, tmp_path, rec)
    assert r["source"] == "abstract+full_text" and asked[0]["abstract"].startswith(ABSTRACT)


class _Resp:
    def __init__(self, status, text):
        self.status_code, self.text, self.headers = status, text, {"content-type": "text/html"}


@pytest.mark.parametrize("url,status,text,found", [
    ("https://www.ons.gov.uk/survey", 200, "<p>Survey results.</p>" * 20, True),
    ("https://www.cdc.gov/gone", 404, "<p>Page Not Found</p>" * 200, False),
    ("https://site.org/x", 200, "<p>Just a moment... Enable JavaScript and cookies to continue</p>", False),
    ("http://www.rcpsych.ac.uk", 200, "<p>Royal College</p>" * 200, False),
])
def test_fetch_page(monkeypatch, url, status, text, found):
    monkeypatch.setattr(fetch_full_text.requests, "get", lambda *a, **k: _Resp(status, text))
    assert (fetch_full_text.fetch_page(url, 3)["status"] == "found") is found


@pytest.mark.parametrize("reason,redone", [
    ("error: decision model at http://x:8083: timeout", True),
    ("error: Kev-4B at http://x:8083: timeout", True),  # jobs from before the wording change
    ("error: decision model at http://other:8083: timeout", False),
    ("ref_not_found", False),
    (None, False),
])
def test_server_errors_redone_on_resume(reason, redone):
    assert verify_citations._is_server_error({"skip_reason": reason}, "http://x:8083") is redone


def test_localhost_errors_redone_on_127():   # jobs from before the default URL moved
    assert verify_citations._is_server_error({"skip_reason": "error: decision model at http://localhost:8083: x"},
                                          "http://127.0.0.1:8083")


def test_resume_rereads_a_reference_saved_in_library_since(monkeypatch, tmp_path):
    lib = tmp_path / "library"; lib.mkdir(); job = tmp_path / "job"; (job / "refs").mkdir(parents=True); (job / "fulltext").mkdir()
    monkeypatch.setattr(verify_citations, "library_files", lambda doi, ref_text=None: sorted(lib.glob(doi.replace("/", "_") + ".*")) if doi else [])
    (job / "refs" / "001.json").write_text(json.dumps({"status": "found", "doi": "10.1/a"}))
    refs = {"2": {"doi": "10.1/b"}}
    assert not verify_citations._new_in_library(1, job, refs, "unpaywall")
    (lib / "10.1_a.pdf").write_bytes(b"%PDF")
    (lib / "10.1_b.md").write_text("text")
    assert verify_citations._new_in_library(1, job, refs, "unpaywall") and verify_citations._new_in_library(1, job, refs, None)
    assert verify_citations._new_in_library(2, job, refs, None)            # DOI from the paper's entry, no refs/ record
    assert not verify_citations._new_in_library(1, job, refs, "library")   # already read from it
    (job / "fulltext" / "001.json").write_text(json.dumps({"status": "not_found", "retrieval_fetch": True}))
    monkeypatch.setattr(verify_citations, "fetch_fulltext_deterministic", lambda e: {"status": "found", "source": "library", "text": "x"})
    assert verify_citations._load_or_fetch_fulltext(1, {"doi": "10.1/a"}, refs, job)["source"] == "library"


def test_page_result_carries_answers_for_the_report(monkeypatch, tmp_path):
    r, _ = _verify(monkeypatch, tmp_path, PAGE_REF)
    assert r["source"] == "webpage" and r["kev"]["wrong_doc"] == 0.1


def test_d3_prompt_is_the_prompt_the_server_builds():
    assert verdict.d3_prompt("S", "Q?") == (
        "<|im_start|>system\n" + verdict.D3_SYSTEM + "<|im_end|>\n<|im_start|>user\nState:\nS\n\nQuestion:\nQ?\n\nOptions:\n"
        "A: No / false\nB: Yes / true\n\nReply with only the code of the best option.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_readout_score_is_a_logit_on_the_standardised_vector(monkeypatch):
    p = {"mean": verdict.np.array([1.0, 0.0]), "sd": verdict.np.array([2.0, 1.0]), "w": verdict.np.array([1.0, -1.0]), "b": 0.5}
    monkeypatch.setattr(verdict, "_readout", p)
    assert verdict.readout_logit([3.0, 2.0]) == pytest.approx(1.0 - 2.0 + 0.5)
    assert verdict.score({"readout": -0.5}, "top10") == -0.5


def test_shipped_readout_weights_and_cuts():
    p = verdict.readout()
    assert len(p["w"]) == len(p["mean"]) == len(p["sd"]) == 2048 and p["read_cut"] is not None
    assert set(verdict.cuts("readout")) == set(verdict.cuts("stock")) == {"read_cut", "read_cut_abstract", "read_cut_note", "score_bands", "score_bands_bad",
                                                                       "calibration", "calibration_abstract", "calibration_bad"}
    assert verdict.cuts("readout")["read_cut"] != verdict.cuts("stock")["read_cut"]


def test_stock_is_the_default_scorer():
    assert verify_citations.SCORER == "stock"
    parser = verify_citations.argparse.ArgumentParser()
    verify_citations.add_options(parser)
    assert parser.parse_args([]).scorer == "stock" and parser.parse_args(["--scorer", "readout"]).scorer == "readout"


def test_claim_only_pass_fills_the_note_and_rewrites_the_file(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(verdict, "claim_only", lambda f, url: asked.append(f) or {"methods_claimonly": 0.9, "category_claimonly": 0.1})
    done = {"citation_index": 1, "ref_number": 7, "verdict": "SCORED", "kev_claim": "Done [1].", "kev": {"readout": 1.0, "methods_claimonly": 0.2}}
    todo = {"citation_index": 2, "ref_number": 8, "verdict": "SCORED", "kev_claim": "Todo [1].", "kev": {"readout": 0.0}}
    verify_citations.claim_only_pass([done, todo, _skipped(3, "no_abstract")], tmp_path, "http://x")
    assert [f["claim"] for f in asked] == ["Todo [1]."] and asked[0]["ref"] == 1
    assert json.loads((tmp_path / "002_ref008.json").read_text())["kev"]["methods_claimonly"] == 0.9


def test_report_renders_readout_citations_without_stock_answers(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    md = report.generate(_job(tmp_path, [_scored(0, 2.0, kev={"readout": 2.0}), _scored(1, 0.5, kev={"readout": 0.5, "methods_claimonly": 0.8})]))
    assert "Answers:" not in md and "May be a methods citation" in md


def test_missing_numbers():
    text = "Of 1,204 patients, 23.5% had fatigue in 2020; the odds ratio was 1.8."
    assert verdict.missing_numbers("Fatigue affected 23.5% of 1204 patients [1].", text) == []
    assert verdict.missing_numbers("Fatigue affected 40% of patients in 2021 [1, 2].", text) == ["40%"]
    assert verdict.missing_numbers("We used the 6MWT and IL-6 (ref. 63) [1].", text) == []


def test_missing_number_does_not_change_the_tier():
    a, b = {"citation_index": 0, "flag_score": -1.0}, {"citation_index": 1, "flag_score": -1.0, "missing_numbers": ["40%"]}
    assert report._outcomes([a, b], -0.5)["NO_PROBLEM"] == [a, b]


def test_missing_number_is_noted():
    r = {"citation_index": 0, "flag_score": 0.0, "claim": "x", "kev": {}, "evidence": [], "missing_numbers": ["40%"]}
    assert "*Not in the text checked: 40%.*" in "\n".join(report._read_entry(r))
    row = {**r, "kev": {"category_claimonly": 0.6}}   # a table row
    assert "Not in the text checked" not in "\n".join(report._read_entry(row))


def test_detail_shows_pmc_link_and_group_partners(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    claim = "Symptoms are common in the general population [4, 8]."
    (tmp_path / "fulltext").mkdir()
    (tmp_path / "fulltext" / "001.json").write_text(json.dumps({"status": "not_found", "pmc_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"}))
    results = [_scored(0, 1.0, claim=claim, source="abstract", evidence=[], full_text_status="not_found"),
               _scored(1, -0.5, claim=claim, evidence=["Also present in the general population."]),
               _skipped(2, "no_abstract")]
    out = report.citation_detail(_job(tmp_path, results), 1)
    assert "Full text not read; open it: free copy: https://pmc.ncbi.nlm.nih.gov/articles/PMC1/" in out
    assert "Other references cited in this sentence:" in out
    assert "Citation 2 · Ref [2]" in out and "closest passage: Also present in the general population." in out
    assert "Citation 3" not in out   # another sentence


def test_links_to_open_a_reference_the_checker_could_not_read(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    (tmp_path / "fulltext").mkdir(); (tmp_path / "refs").mkdir()
    (tmp_path / "fulltext" / "001.json").write_text(json.dumps(
        {"status": "not_found", "links": ["https://onlinelibrary.wiley.com/doi/10.1/a"], "pmc_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"}))
    refs = {"1": {"doi": "10.1/a"}, "2": {"url": "https://x.org/y"}, "3": {"ref_text": "Smith J. A paper on things. 2020."}, "4": {}}
    job = _job(tmp_path, [], input_data={"refs": refs})
    assert report._reading_links(job, {"refs": refs}, 1) == [
        ("free copy", "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"), ("free copy", "https://onlinelibrary.wiley.com/doi/10.1/a"),
        ("DOI", "https://doi.org/10.1/a")]
    assert report._reading_links(job, {"refs": refs}, 2) == [("link in the paper", "https://x.org/y")]
    assert report._reading_links(job, {"refs": refs}, 3)[0][1].startswith("https://scholar.google.com/scholar?q=Smith")
    assert report._reading_links(job, {"refs": refs}, 4) == []
    (tmp_path / "fulltext" / "002.json").write_text(json.dumps({"links": [
        "https://www.ncbi.nlm.nih.gov/pmc/articles/9088601", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9088601/", "https://doi.org/10.1/b"]}))
    refs["2"]["doi"] = "10.1/b"
    assert report._reading_links(job, {"refs": refs}, 2) == [
        ("free copy", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9088601/"), ("DOI, free to read", "https://doi.org/10.1/b"),
        ("link in the paper", "https://x.org/y")]


def test_report_and_compact_list_links_for_abstract_only_references(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    refs = {"1": {"doi": "10.1/a"}, "2": {"doi": "10.1/b"}}
    results = [_scored(0, 1.0, source="abstract", evidence=[]), _scored(1, 0.9, ref_number=2)]
    job = _job(tmp_path, results, input_data={"refs": refs})
    md = report.generate(job)
    assert "*Full text not read; open it: DOI: https://doi.org/10.1/a · a copy you get: save as library/10.1_a.pdf*" in md
    assert "https://doi.org/10.1/b" not in md   # read on the full text
    out = report.compact(job)
    assert "Full text not read for these references" in out and "| DOI: https://doi.org/10.1/a · a copy you get: save as library/10.1_a.pdf" in out
    assert "10.1/b" not in out


def test_open_list_puts_the_reference_with_most_citations_at_stake_first(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    refs = {"1": {"doi": "10.1/a"}, "2": {"doi": "10.1/b"}, "3": {"doi": "10.1/c"}, "4": {"doi": "10.1/d"}}
    ab = dict(source="abstract", evidence=[])
    results = [_scored(0, 0.9, ref_number=1, **ab),                                    # ref 1: one flag, the highest score
               _scored(1, 0.5, ref_number=2, **ab), _scored(2, 0.4, ref_number=2, **ab),   # ref 2: two flags
               {**_skipped(3, "no_abstract"), "ref_number": 3}, {**_skipped(4, "no_abstract"), "ref_number": 3},
               {**_skipped(5, "no_abstract"), "ref_number": 3},                          # ref 3: three not checked
               _scored(6, 0.8, ref_number=4)]                                            # ref 4: read on the full text
    job = _job(tmp_path, results, input_data={"refs": refs})
    groups, _ = report._grouped(report._results(job), {"refs": refs}, json.loads((job / "config.json").read_text()))
    assert report._open_refs(groups["CHECK"], groups["NOT_CHECKED"]) == [(3, 0, 3), (2, 2, 0), (1, 1, 0)]
    out = report.compact(job)
    tail = out[out.index("Full text not read"):]
    assert tail.index("[3]") < tail.index("[2]") < tail.index("[1]") and "[4]" not in tail
    assert "| 3 not checked |" in tail and "| 2 flagged on the abstract |" in tail
    md = report.generate(job)
    assert "## Full text to get (3)" in md and "- [3] doi:10.1/c | 3 not checked | DOI: https://doi.org/10.1/c" in md


def test_compact_says_stop_when_nothing_was_checked(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    job = _job(tmp_path, [_skipped(i, "ref_not_found") for i in range(3)], input_data={"refs": {}})
    out = report.compact(job)
    assert "3 citations, none could be checked" in out and "ref_not_found, 3 times" in out
    assert "No reference list was found" in out and "Stop and tell the user" in out and "CHECK:" not in out


def test_agent_report_from_verdict_lines(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    results = [_scored(i, 1.0 - i / 10) for i in range(10)] + [_scored(10, -2.0), _skipped(11, "no_abstract")]
    job = _job(tmp_path, results, input_data={"refs": {"2": {"doi": "10.1/b"}}})
    lines = [{"citation": 1, "verdict": "cannot_check", "flag": False, "quote": "q", "note": "Teaser only."},
             {"citation": 2, "verdict": "unsupported", "flag": True, "quote": "Return to work.", "note": "Off topic."},
             {"citation": 3, "verdict": "not_a_citation", "flag": False, "quote": "FSS[2] =", "note": "Footnote."}]
    lines += [{"citation": n, "verdict": "supported", "flag": False, "quote": "q", "note": ""} for n in range(4, 12)]
    (job / "agent_verdicts.jsonl").write_text("\n".join(json.dumps(l) for l in lines), encoding="utf-8")
    md = report.agent_report(job, "Two problems.")
    assert md == (job / "agent_report.md").read_text(encoding="utf-8")
    assert md.startswith("# Citation check: paper.pdf\n\nTwo problems.\n")
    assert "Read 11 of 12 citations (CHECK 10 of 10, NO PROBLEM FOUND 1 of 1); stopped after k = 8" in md
    assert '## Flagged (1)\n- Citation 2 (ref 2, doi:10.1/b): Off topic. Source: "Return to work."' in md
    assert "## Not citations (1)\n- Citation 3: Footnote." in md
    assert "- Ref 1 (" in md and "citation 1. Teaser only." in md and "citation 12. tool: no abstract" in md
    assert "## Not read" not in md
    assert "stopped before k = 9" in report.agent_report(job, "x", k=9)


def test_check_lists_full_text_before_abstract_only():
    a = {"citation_index": 0, "flag_score": 3.0, "source": "abstract"}
    b = {"citation_index": 1, "flag_score": 1.0, "source": "abstract+full_text"}
    c = {"citation_index": 2, "flag_score": 2.0, "source": "abstract+full_text"}
    assert report._outcomes([a, b, c], -0.5)["CHECK"] == [c, b, a]


def test_abstract_only_citations_have_their_own_read_cut():
    a = {"citation_index": 0, "flag_score": 0.4, "source": "abstract"}
    b = {"citation_index": 1, "flag_score": 0.4, "source": "abstract+full_text"}
    out = report._outcomes([a, b], 0.36, read_cut_abstract=0.43)
    assert out["CHECK"] == [b] and out["NO_PROBLEM"] == [a]
    assert report._outcomes([a, b], 0.36)["CHECK"] == [b, a]   # a job without the key: one cut


def test_score_note_from_the_pair_bands(tmp_path, read_cut):
    read_cut(read_cut=0.36, read_cut_abstract=0.43, score_bands=[[0.0, 0.36, 700, 0.1], [0.36, 1.0, 1500, 0.5], [0.9, 1.0, 0, None]],
             score_bands_bad=0.37)
    job = _job(tmp_path, [_scored(0, 0.8), _scored(1, 0.2)])
    note = "Share bad by score on the labelled set (37% bad): 0–0.36 10% · 0.36–1 50%; lower on real papers"
    md = report.generate(job)
    assert note in md and "the cutoff is 0.36 (0.43 on the abstract only)" in md and "P(yes)" in md and "log-odds" not in md
    assert note in report.compact(job)


def test_report_splits_check_by_input_type(tmp_path, read_cut):
    read_cut(read_cut=-1.0)
    results = [_scored(0, 2.0, source="abstract", evidence=[]), _scored(1, 1.0)]
    job = _job(tmp_path, results)
    md = report.generate(job)
    assert md.index("Checked on the full text (1)") < md.index("Checked on the abstract only (1)")
    c = report.compact(job)
    assert "(1 on the abstract only)" in c and c.index("| 1.00 |") < c.index("-- checked on the abstract only") < c.index("| +2.00 |")


_CAL = dict(calibration=[-0.225, 1.549], calibration_abstract=[-0.717, 0.893], calibration_bad=0.37)


def test_chance_rises_with_the_score_and_differs_by_read():
    scores = (0.0, 0.1, 0.33, 0.5, 0.8, 0.95, 1.0)
    full = [report.chance({"flag_score": s, "source": "abstract+full_text"}, _CAL) for s in scores]
    abstract = [report.chance({"flag_score": s, "source": "abstract"}, _CAL) for s in scores]
    assert full == sorted(full) and abstract == sorted(abstract) and all(0 <= p <= 1 for p in full + abstract)
    assert full[4] == pytest.approx(0.87, abs=0.01) and abstract[4] == pytest.approx(0.63, abs=0.01)
    assert report.chance({"flag_score": None}, _CAL) is None


def test_chance_from_the_job_else_its_pair_else_none():
    pair = json.loads((verdict.PARAMS_PATH.parent / "verdict_params_d3mini_entry.json").read_text(encoding="utf-8"))
    r = {"flag_score": 0.8, "source": "abstract+full_text"}
    assert report.chance(r, {"params": "verdict_params_d3mini_entry.json"}) == report.chance(r, pair) is not None
    assert report.chance(r, {"params": "verdict_params_d3mini.json"}) is None              # an older pair: raw shown
    assert report.chance(r, {"params": "verdict_params_d3mini_entry.json", "scorer": "readout"}) is None
    assert report.chance(r, {"params": "verdict_params_d3mini_entry.json", "calibration": None}) is None   # copied: none
    assert report.chance(r, {}) is None


def test_report_shows_chances_and_sorts_the_mixed_list_by_them(tmp_path, read_cut):
    read_cut(read_cut=0.9, read_cut_abstract=0.95, score_bands=[[0.0, 1.0, 10, 0.3]], score_bands_bad=0.37, **_CAL)
    results = [_scored(0, 0.7, source="abstract", evidence=[]), _scored(1, 0.6), _scored(2, 0.95)]
    job = _job(tmp_path, results)
    md = report.generate(job)
    note = "Each score is the estimated probability that the citation is inaccurate, calibrated on the human-labelled citations of the Citation-Integrity dataset."
    assert note in md and "Share bad by score" not in md and "the cutoff is 96% (87% on the abstract only)" in md
    passed = md[md.index("## NO PROBLEM FOUND"):]
    assert passed.index("Citation 2 · Ref [2] · score 60%") < passed.index("Citation 1 · Ref [1] · score 51%")   # raw 0.6 < 0.7
    c = report.compact(job)
    assert note in c and "3 | [3] | 99% |" in c


def test_cited_with():
    assert verdict.cited_with("Cancer is cured by apples [1], oranges [2] or mangos [3].", 2) == 0
    assert verdict.cited_with("Cancer is cured by fruit [1-3].", 2) == 2
    assert verdict.cited_with("Cancer is cured by fruit [1,4].", 4) == 1
    assert verdict.cited_with("Cancer is cured by fruit [1][2].", 1) == 1        # run of brackets is one group
    assert verdict.cited_with("Cancer is cured by fruit (1, 2, 3).", 3) == 2
    assert verdict.cited_with("Apples [1,2] and oranges [3].", 3) == 0
    assert verdict.cited_with("No marker here.", 1) == 0
    ay = ["Smith, 2019", "Jones, 2020"]
    assert verdict.cited_with("Cured by fruit (Smith, 2019; Jones, 2020).", 1, "Smith, 2019", ay) == 1
    assert verdict.cited_with("Cured by fruit (NHEJ; Smith, 2019; Jones, 2020).", 2, "Jones, 2020", ay) == 1
    assert verdict.cited_with("Smith, 2019 found apples; Jones, 2020 found pears.", 1, "Smith, 2019", ay) == 0  # two groups
    ay = ["Smith et al. (2019)", "Jones (2020)"]
    assert verdict.cited_with("Smith et al. (2019) and Jones (2020) found fruit.", 1, "Smith et al. (2019)", ay) == 0  # narrative
    assert verdict.cited_with("Cured by fruit (Smith, 2019).", 1, marker="Smith, 2019") == 0


def test_cited_with_shown():
    r = {"citation_index": 0, "ref_number": 7, "flag_score": 1.0, "claim": "x [5-7]", "evidence": ["p"], "cited_with": 2}
    assert report._line(r) == "1 | [7] (with 2 others) | 1.00 | x [5-7] | p"
    assert report._line({**r, "flag_score": -1.5}).startswith("1 | [7] (with 2 others) | -1.50 |")   # older pairs: log-odds
    assert report._line({**r, "cited_with": 0}).startswith("1 | [7] | ")
    entry = {**r, "kev": {}, "source": "abstract+full_text"}
    assert any("Cited together with 2 other references" in l for l in report._read_entry(entry))


def test_compact_lists_other_citations_of_a_reference_once(tmp_path, read_cut):
    read_cut(read_cut=0.5)
    results = [_scored(0, 0.9, ref_number=3), _scored(1, 0.8), _scored(2, 0.7, ref_number=3), _scored(3, 0.2, ref_number=3)]
    out = report.compact(_job(tmp_path, results + [{**_skipped(4, "no_abstract"), "ref_number": 3}]))
    assert out.count("also cites [3]:") == 1
    assert '   also cites [3]: in CHECK 3; below the cut 4 (0.20) "Claim 3 [4]."; not checked 5' in out
    assert out.index("1 | [3]") < out.index("also cites [3]") < out.index("2 | [2]")


def test_compact_lists_a_sentence_once(tmp_path, read_cut):
    read_cut(read_cut=0.5)
    claim = "Patients completed ten PROMs [1-3]."
    results = [{**_scored(i, score, ref_number=i + 1), "claim": claim} for i, score in enumerate((0.7, 0.9, 0.6))] + [_scored(3, 0.8, ref_number=4)]
    out = report.compact(_job(tmp_path, results))
    assert out.count(claim) == 1
    assert out.index("2 | [2] | 0.90 | " + claim) < out.index("   same sentence: 1 | [1] | 0.70 | Evidence for 0.")         < out.index("   same sentence: 3 | [3] | 0.60 |") < out.index("4 | [4] | 0.80")


def test_different_entries_on_one_doi_are_reported(tmp_path):
    (tmp_path / "refs").mkdir()
    for n, doi in ((31, "10.2471/BLT.09.067231"), (40, "10.2471/blt.09.067231"), (5, "10.1/a"), (6, "10.1/a"), (7, None)):
        (tmp_path / "refs" / f"{n:03d}.json").write_text(json.dumps({"status": "found", "ref_number": str(n), "doi": doi}))
    refs = {"31": {"ref_text": "Kostanjsek N. Reliability of the WHODAS II."}, "40": {"ref_text": "Üstün TB. Measuring health and disability."},
            "5": {"ref_text": "Zhang NN, Li XF, Deng YQ, et al. A thermostable mRNA vaccine against COVID-19. Cell 2020."},
            "6": {"ref_text": "Zhang N, Li XF, et al A thermostable mRNA vaccine against COVID-19. Cell. 2020;182:1271"}, "7": {}}
    assert verify_citations.shared_doi(tmp_path, refs) == [{"doi": "10.2471/blt.09.067231", "refs": [31, 40]}]   # 5 and 6: one entry printed twice


def test_not_a_sentence():
    from verify_citations import not_a_sentence
    for junk in ["Other 9 (18 %) [8, 29, 39, 40, 47, 52–54, 59]", "Severe[1]: 35.3%", "Stengel [a][,][b][,][n][,][1], P.",
                 "Meekins [1,2], Natasha N.", "elicited antibodies (30).", "(Byrne, 2016; Hu & Bentler, 1999).",
                 "Liu et al[[][32][]] 17 China"]:
        assert not_a_sentence(junk), junk
    for claim in ["Reporting follows COSMIN[27].", "The death rates were 56% (128/230) and 64% (242/376; Jiang et al., 2017).",
                  "Annual rates during that period were 48,600 (95% CI: 42,400–54,700) in 2006 [3]."]:
        assert not not_a_sentence(claim), claim


def test_retracted_references_and_notices_are_named(tmp_path, read_cut):
    read_cut(read_cut=0.0)
    results = [_scored(0, 2.0), _scored(1, -1.0), _scored(2, 0.5)]
    cites = [{"ref_number": r["ref_number"], "claim": r["claim"]} for r in results]
    job = _job(tmp_path, results, input_data={"refs": {}, "citations": cites})
    (job / "refs").mkdir()
    (job / "refs" / "001.json").write_text(json.dumps({"ref_number": 1, "title": "Darwinian selection", "retracted": "europepmc"}))
    (job / "refs" / "002.json").write_text(json.dumps({"ref_number": 2, "title": "Author Correction: X", "notice": "author correction"}))
    (job / "refs" / "003.json").write_text(json.dumps({"ref_number": 3, "title": "Fine paper"}))
    md = report.generate(job)
    section = md.split("## Retracted references and notices (2)")[1].split("---")[0]
    assert "[1] Darwinian selection · retracted, per Europe PMC (PubMed) · citation 1" in section
    assert "[2] Author Correction: X · an author correction notice, not the article" in section and "Fine paper" not in section
    assert "*The reference is retracted, per Europe PMC (PubMed)" in md and "· reference an author correction notice" in md
    assert "Retracted references and notices cited (check why the paper cites them): [1] Darwinian selection" in report.compact(job)


def test_fragment_skip_asks_once_per_claim(monkeypatch, tmp_path):
    import verdict, verify_citations
    calls = []

    def post(url, body):
        calls.append(body)
        assert list(body["questions"]) == ["fragment"]
        return {"fragment": {"noul": 0.9 if "Endocrine" in body["state"] else 0.1}}
    monkeypatch.setattr(verdict, "_post", post)
    monkeypatch.setattr(verdict, "fragment", FRAGMENT)
    monkeypatch.setattr(verdict, "_params", {**verdict.params(), "fragment_min": 0.85})
    found = {"status": "found", "abstract": None, "content_type": "abstract"}
    row = "Endocrine nutritional metabolic diseases 10 (20 %) [4]"
    for ref in (4, 5):   # one sentence, two references: one request
        r = verify_citations.verify_citation(0, {"ref_number": ref, "claim": row}, tmp_path, {}, found)
        assert r["skip_reason"] == "fragment" and r["fragment"] == 0.9
    assert len(calls) == 1
    r = verify_citations.verify_citation(1, {"ref_number": 4, "claim": "Statins lower LDL cholesterol in adults [4]."},
                                         tmp_path, {}, {**found, "status": "not_found"})
    assert r["skip_reason"] == "ref_not_found" and len(calls) == 1   # not found: never asked
    monkeypatch.setattr(verdict, "_params", {k: v for k, v in verdict.params().items() if k != "fragment_min"})
    r = verify_citations.verify_citation(2, {"ref_number": 4, "claim": "Cardiovascular respiratory renal diseases 12 (25 %) [4]"}, tmp_path, {}, found)
    assert r.get("skip_reason") != "fragment" and len(calls) == 1   # a pair without the cut does not ask


def test_standalone_rides_on_the_fragment_request(monkeypatch):
    calls = []
    monkeypatch.setattr(verdict, "_post", lambda url, body: calls.append(body) or {k: {"noul": 0.3} for k in body["questions"]})
    monkeypatch.setattr(verdict, "fragment", FRAGMENT)
    claim = "These changes confer enhanced affinity for ACE2 [7]."
    monkeypatch.setattr(verdict, "_params", {**verdict.params(), "prev_gate": 0.5})
    assert verdict.fragment(claim, 7) == 0.3 and verdict.standalone(claim, 7) == 0.3
    assert len(calls) == 1 and list(calls[0]["questions"]) == ["fragment", "standalone"]
    assert calls[0]["state"] == verdict.STATE_CLAIM_ONLY.format(ref=7, claim=claim)
    monkeypatch.setattr(verdict, "_params", {k: v for k, v in verdict.params().items() if k != "prev_gate"})
    verdict.fragment("Other claim [2].", 2)
    assert list(calls[1]["questions"]) == ["fragment"]   # the default pair's request is unchanged


def test_question_from_pair(monkeypatch):
    assert verdict.question("overstates") == verdict.NOUL["overstates"]
    monkeypatch.setattr(verdict, "_params", {**verdict.params(), "questions": {"overstates": "Other wording?"}})
    assert verdict.question("overstates") == "Other wording?"
    assert verdict.question("methods") == verdict.NOUL["methods"]


def test_reference_not_found_is_scored_on_a_pdf_saved_for_its_printed_entry(monkeypatch, tmp_path):
    import fetch_full_text
    monkeypatch.setattr(fetch_full_text, "LIBRARY", tmp_path)
    monkeypatch.setattr(verify_citations, "library_files", fetch_full_text.library_files)
    monkeypatch.setattr(verify_citations.verdict, "params", lambda: {})
    job = tmp_path / "job"; (job / "fulltext").mkdir(parents=True)
    entry = "Corman VM, Landt O. Detection of 2019 novel coronavirus (2019-nCoV) by real-time RT-PCR. Euro Surveill. 2020."
    refs = {"21": {"doi": None, "ref_text": entry}}
    citation = {"ref_number": 21, "claim": "The genes were amplified by the protocol of Corman and colleagues [21]."}
    assert verify_citations.verify_citation(0, citation, job, refs, {"status": "not_found"})["skip_reason"] == "ref_not_found"
    name = fetch_full_text.library_name(None, entry)
    assert name.startswith("ref-") and name == fetch_full_text.library_name(None, "  " + entry.upper() + " ")   # stable
    (tmp_path / (name + ".txt")).write_text("Detection of 2019 novel coronavirus (2019-nCoV) by real-time RT-PCR\n"
                                            + "The genes were amplified with these primers and probes. " * 60, encoding="utf-8")
    asked = {}
    monkeypatch.setattr(verify_citations.verdict, "ask_model", lambda inp, url, also=(): asked.update(inp) or {"overstates": 0.2})
    monkeypatch.setattr(verify_citations.verdict, "score", lambda answers, how: answers["overstates"])
    r = verify_citations.verify_citation(0, citation, job, refs, {"status": "not_found"})
    assert not r["skipped"] and r["source"] == "full_text" and r["full_text_source"] == "library" and asked["abstract"]
    assert fetch_full_text.library_name(None, None) is None and fetch_full_text.library_files(None, "") == []
