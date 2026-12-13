"""Unit tests for citation_extract.py — no network, no LLM."""
import re
import pytest
import citation_extract
import pdf_extract
from citation_extract import (
    extract_citations,
    _MARKER_RE,
    _expand_marker,
    _split_sentences,
    extract_citations_by_paragraph,
    strip_markdown,
)


# ---------------------------------------------------------------------------
# _MARKER_RE  — bracket and paren citation marker detection
# ---------------------------------------------------------------------------

class TestMarkerRe:
    def _find(self, text):
        return [m.group(1) or m.group(2) for m in _MARKER_RE.finditer(text)]

    def test_bracket_single(self):
        assert self._find("found [3]") == ["3"]

    def test_bracket_range(self):
        assert self._find("evidence [1–4]") == ["1–4"]

    def test_bracket_list(self):
        assert self._find("refs [1,2,3]") == ["1,2,3"]

    def test_bracket_after_period(self):
        # Lancet/Elsevier: marker immediately after sentence-ending period
        assert self._find("condition.[2] New sentence") == ["2"]

    def test_paren_single(self):
        assert self._find("found (3)") == ["3"]

    def test_paren_list(self):
        assert self._find("reported (1, 2, 3)") == ["1, 2, 3"]

    def test_paren_range(self):
        assert self._find("evidence (1-4)") == ["1-4"]

    def test_bracket_space_then_word(self):
        assert self._find("Based on studies.[14,15 ]The total") == ["14,15"]
        assert self._find("[1]Department of Medicine") == []

    def test_bracket_spaces_inside(self):
        assert self._find("obesity).[5 ] Auto and [12–15 ].") == ["5", "12–15"]

    def test_no_match_figure(self):
        # "(Figure 1)" must not be captured
        assert self._find("(Figure 1)") == []

    def test_no_match_word_before_paren(self):
        # "study(3)" — letter immediately before paren
        assert self._find("study(3)") == []

    def test_no_match_word_after_bracket(self):
        # "[3A]" — letter immediately after bracket
        assert self._find("[3A]") == []

    def test_no_match_year_paren(self):
        # 4-digit year in parens must not match
        assert self._find("(2021)") == []

    def test_paren_does_not_match_long_number(self):
        # IQR-style "(1-74)" — 2-digit ok, but "(100-200)" ok too; 4-digit excluded
        assert self._find("(2022)") == []  # year

    def test_iqr_bracket_skipped_at_extraction_level(self):
        # "median 3 [1–7]" — the marker RE still matches here; the skip logic
        # is in extract_citations_by_paragraph, not _MARKER_RE itself.
        assert self._find("median 3 [1–7]") == ["1–7"]


# ---------------------------------------------------------------------------
# _expand_marker  — inner content → list of ref numbers
# ---------------------------------------------------------------------------

class TestExpandMarker:
    def test_single(self):
        assert _expand_marker("3") == [3]

    def test_comma_list(self):
        assert _expand_marker("1,2,3") == [1, 2, 3]

    def test_space_list(self):
        assert _expand_marker("17 18") == [17, 18]

    def test_hyphen_range(self):
        assert _expand_marker("1-4") == [1, 2, 3, 4]

    def test_en_dash_range(self):
        assert _expand_marker("1–4") == [1, 2, 3, 4]

    def test_unicode_replacement_range(self):
        assert _expand_marker("1\ufffd4") == [1, 2, 3, 4]

    def test_mixed(self):
        assert _expand_marker("1,3–5") == [1, 3, 4, 5]


# ---------------------------------------------------------------------------
# _split_sentences  — paragraph → sentence list
# ---------------------------------------------------------------------------

class TestExpandMarkerDashes:
    def test_space_beside_dash(self):
        assert _expand_marker("3– 5") == [3, 4, 5]
        assert _expand_marker("3 –5, 9") == [3, 4, 5, 9]

    def test_space_separated_stay_apart(self):
        assert _expand_marker("17 18") == [17, 18]


class TestSplitSentences:
    def test_basic_split(self):
        text = "First sentence. Second sentence. Third one."
        parts = _split_sentences(text)
        assert len(parts) == 3

    def test_et_al_not_split(self):
        text = "As shown by Smith et al. this effect was significant. Next sentence."
        parts = _split_sentences(text)
        assert len(parts) == 2
        assert "et al." in parts[0]

    def test_fig_not_split(self):
        text = "Results are in Fig. 3. Next sentence."
        parts = _split_sentences(text)
        assert len(parts) == 2

    def test_bracket_after_period_split(self):
        # "condition.[2] New sentence." → two sentences
        text = "The condition improved.[2] New sentence starts here."
        parts = _split_sentences(text)
        assert len(parts) == 2
        assert "[2]" in parts[0]

    def test_paren_after_period_split(self):
        text = "It has caused a global health crisis.(1) The disease caused over 2.1 million deaths.(2,3) Few work."
        assert _split_sentences(text) == ["It has caused a global health crisis.(1)",
                                          "The disease caused over 2.1 million deaths.(2,3)", "Few work."]

    def test_exclamation_split(self):
        text = "Remarkable result! Further analysis confirmed this."
        parts = _split_sentences(text)
        assert len(parts) == 2


# ---------------------------------------------------------------------------
# extract_citations_by_paragraph  — end-to-end extraction logic
# ---------------------------------------------------------------------------

class TestExtractCitationsByParagraph:
    def _extract(self, body):
        return extract_citations_by_paragraph(body)

    def test_bracket_style(self):
        body = "This is supported by evidence [1] and further confirmed [2].\n\nAnother paragraph [3]."
        cits = self._extract(body)
        nums = {c.ref_number for c in cits}
        assert nums == {1, 2, 3}

    def test_paren_style(self):
        body = "Long COVID persists for months (1, 2). Some improve over time (3)."
        cits = self._extract(body)
        nums = {c.ref_number for c in cits}
        assert nums == {1, 2, 3}

    def test_minority_kind_dropped(self):
        # a paper citing in brackets: its "(1)", "(2)" enumerate, they don't cite
        body = ("Shown before [4]. Seen again [5]. Also known [6]. Widely used [7]. "
                "Reported twice [8]. We tested (1) dose and (2) timing.")
        assert [c.ref_number for c in self._extract(body)] == [4, 5, 6, 7, 8]

    def test_minority_kind_kept_at_one_fifth(self):
        body = "Shown before [4]. Seen again [5]. Also known [6]. Widely used [7]. Reported by others (8)."
        assert [c.ref_number for c in self._extract(body)] == [4, 5, 6, 7, 8]

    def test_enumeration_skipped(self):
        body = "Two hypotheses were raised: (1) dose matters and (2) timing matters (7)."
        assert [c.ref_number for c in self._extract(body)] == [7]

    def test_citations_counting_up_kept(self):
        body = "It was described first by Diener (1), Singh and Clark (2) and Sanger (3)."
        assert [c.ref_number for c in self._extract(body)] == [1, 2, 3]

    def test_soft_hyphen_breaks_joined(self):
        # A soft hyphen at a block's end (a column or page break) and inside a block (a line end)
        body = ("Explanations that involve psycho\xad\n\n\n-----\n\nlogical factors raise offence [24]. "
                "The cog\xad\nnitive deficits persist [6]. Post-\xadCOVID-\xad19 care varies [7].")
        claims = [c.claim for c in self._extract(body)]
        assert claims == ["Explanations that involve psychological factors raise offence [24].",
                          "The cognitive deficits persist [6].", "Post-COVID-19 care varies [7]."]

    def test_iqr_bracket_skipped(self):
        # "median 3 [1–7]" — preceding standalone digit → skip
        body = "The median was 3 [1–7] days."
        cits = self._extract(body)
        assert cits == []

    def test_year_before_marker_kept(self):
        assert [c.ref_number for c in self._extract("Levels fell again by June 2020 [66].")] == [66]
        assert [c.ref_number for c in self._extract("Levels fell again by June 2020 (66).")] == [66]

    def test_single_bracket_after_number_kept(self):
        assert [c.ref_number for c in self._extract("From Addgene plasmid 13316 [55].")] == [55]

    def test_table_count_after_number_skipped(self):
        assert self._extract("Underweight or normal 22 (25) 20 (23) cases.") == []

    def test_decimal_bracket_not_skipped(self):
        # "0.5 [1]" — decimal number, not a standalone integer → citation must be kept
        body = "The effect size was 0.5 [1] in the study."
        cits = self._extract(body)
        assert any(c.ref_number == 1 for c in cits)

    def test_superscript_minus_one_skipped(self):
        # "s[−][1]" — pymupdf renders s⁻¹ as s[−][1]; [1] is not a citation
        body = "Normalized to pmol O2·s[−][1] mg[−][1] tissue weight."
        cits = self._extract(body)
        assert cits == []

    def test_superscript_mixed_unit_skipped(self):
        # "ΔA660 µm[−][1] s[−][1]" — same pattern, two superscript exponents
        body = "Values expressed as ΔA660 µm[−][1] s[−][1] of staining time."
        cits = self._extract(body)
        assert cits == []

    def test_exponent_after_short_token_skipped(self):
        body = "Patients with BMI above 30 kg/m[2] and a χ[2] test, width[2] kept, and Ca[2][+] release."
        assert [c.ref_number for c in self._extract(body)] == [2]

    def test_citation_after_et_al_kept(self):
        assert [c.ref_number for c in self._extract("As reported by Smith et al[3] in the trial.")] == [3]

    def test_mangled_minus_and_power_of_ten_skipped(self):
        body = "Patients with a BMI of 30 kg m[�][2] or more had 7.2|10[{][4] copies and 1 ug/10[6] cells."
        assert self._extract(body) == []

    def test_citation_after_name_ending_in_ten_kept(self):
        assert [c.ref_number for c in self._extract("Serum levels of IL-10[43] rose after the dose.")] == [43]

    def test_citation_after_capital_kept(self):
        assert [c.ref_number for c in self._extract("Patients low in vitamin D[23] fared worse.")] == [23]

    def test_non_breaking_hyphen_in_marker(self):
        body = "The common symptoms are fever and cough.[[3‑5]]"
        assert [c.ref_number for c in self._extract(body)] == [3, 4, 5]

    def test_lowercase_hash_line_is_text(self):
        body = "###### high as 70% in the Child-Pugh C category[40]."
        assert [c.ref_number for c in self._extract(body)] == [40]

    def test_knockout_notation_skipped(self):
        assert self._extract("Upregulated in the diaphragm of Cox6a2[2][/][2] mice.") == []

    def test_rsquared_skipped(self):
        # "R[2]" inside R² = 0.03 — lone uppercase variable, not a citation
        body = "No correlation between nucleocapsid protein and deposits (R[2] = 0.03)."
        cits = self._extract(body)
        assert cits == []

    def test_word_ending_uppercase_not_skipped(self):
        # "COVID[2]" — uppercase letter but preceded by another letter (mid-word), must NOT skip
        body = "COVID[2] prevalence was measured."
        cits = self._extract(body)
        assert any(c.ref_number == 2 for c in cits)

    def test_mm_squared_skipped(self):
        # "mm[2]" — millimetre squared unit notation, not a citation
        body = "Capillary density per mm[2] muscle tissue was quantified."
        cits = self._extract(body)
        assert cits == []

    def test_micrometer_squared_skipped(self):
        # "μm[2]" — micrometre squared in a table header, not a citation
        body = "Weighted FCSA (μm[2])"
        cits = self._extract(body)
        assert cits == []

    def test_long_word_before_bracket_not_skipped(self):
        # "protein[2]" — word is >2 chars, must NOT be skipped
        body = "The protein[2] was detected in all samples."
        cits = self._extract(body)
        assert any(c.ref_number == 2 for c in cits)

    def test_covid19_bracket_not_skipped(self):
        # "COVID-19 [5]" — digit is part of a word (COVID-19), should NOT be skipped
        body = "COVID-19 [5] is a respiratory illness."
        cits = self._extract(body)
        assert any(c.ref_number == 5 for c in cits)

    def test_heading_skipped(self):
        body = "# Introduction\n\nThis is text [1].\n\nMore text [2]."
        cits = self._extract(body)
        # Heading paragraph is skipped; citations in text paragraphs are kept
        nums = {c.ref_number for c in cits}
        assert nums == {1, 2}

    def test_heading_line_glued_to_prose(self):
        # pymupdf4llm: heading and the paragraph below in one block (PMC4755399)
        body = "##### Introduction\nThe conjugation of ubiquitin to proteins is an important modification [1]."
        assert {c.ref_number for c in self._extract(body)} == {1}

    def test_prose_marked_as_heading_kept(self):
        # a whole prose paragraph in a larger font comes out as '#####' (PMC9220273)
        body = ("##### respiratory viruses, as well as virus-induced pneumonia and acute lung "
                "injury [174,175]. Because CD8 T cells help in the elimination of viruses, they "
                "may play an essential role in such pathologies [176].")
        assert {c.ref_number for c in self._extract(body)} == {174, 175, 176}

    def test_author_line_with_some_lowercase_skipped(self):
        # "and", "van", "do" in a name list (fpsyt-14-1291670)
        body = ("Ana Lucia Taboada Gjorup [1], Eelco van Duinkerken [2], Aureo do Carmo Filho [1], "
                "Alan Marques Joaquim [1] and Sergio Luis Schmidt [3]\n\nNormal text cites this [4].")
        assert {c.ref_number for c in self._extract(body)} == {4}

    def test_marker_pushed_to_next_page_joined(self):
        # PMC4835834: the marker starts the next block
        body = ("ColXa1 expression is restricted in normal tissues and tumor cell lines\n\n"
                "[7, 8]. After verification of the microarray observations we tested it [9].")
        cits = self._extract(body)
        claim = next(c.claim for c in cits if c.ref_number == 7)
        assert claim.startswith("ColXa1 expression")

    def test_continuation_across_separator_rule_joined(self):
        body = "It has since expanded to provide maternal and child health\n\n-----\n\nservices in many settings [12]."
        assert self._extract(body)[0].claim.startswith("It has since expanded")

    def test_no_join_onto_standalone_heading(self):
        # PMC4259926: "##### Acknowledgments" between the halves of a sentence
        body = ("##### Acknowledgments\n\n\nstudy also included rural MSM nationwide; rural MSM face "
                "unique challenges such as increased stigma [34-39].")
        assert {c.ref_number for c in self._extract(body)} == set(range(34, 40))

    def test_stray_heading_line_inside_sentence(self):
        # PMC3476929: a drop-cap artefact "# M" in the middle of a sentence
        body = ("More than 25 million Americans have diabetes and 300 million worldwide will be diag\n# M\n\n"
                "nosed with diabetes by the year 2025, as reported (1,2). Diabetes is common.")
        claim = next(c.claim for c in self._extract(body) if c.ref_number == 1)
        assert claim.startswith("More than 25 million")

    def test_split_superscript_range_merged(self):
        # PMC8748674 / lammi_lc_GWAS: pymupdf4llm writes superscript 1–4 as [1][–][4]
        body = ("Studies support antibodies as a correlate of protection[1][–][4]. Severity is a "
                "risk factor for long COVID[8][,][37][–][39].")
        assert sorted(c.ref_number for c in self._extract(body)) == [1, 2, 3, 4, 8, 37, 38, 39]

    def test_superscript_exponent_not_merged(self):
        assert strip_markdown("a rate of 3 s[−][1] was used") == "a rate of 3 s[−][1] was used"

    def test_paren_marker_followed_by_word(self):
        # PMC5343013: "(12, 13) and the only…" was rejected by a (?!\s*[A-Za-z]) lookahead
        body = "This has only been shown for liver-resident NK cells (12, 13) and the mouse receptor (14)."
        assert sorted(c.ref_number for c in self._extract(body)) == [12, 13, 14]

    def test_marker_past_reference_list_dropped(self):
        # PMC8642242: residue ranges in parens; PMC3229970: "1517" is 15–17 with the dash lost
        body = ("Recombinant proteins RBD (318–514) and NTD (1–290) were made as described (4). "
                "These pathways converge upon autophagy [12, 1517, 54].")
        nums = sorted(c.ref_number for c in extract_citations_by_paragraph(body, max_ref=60))
        assert nums == [4, 12, 54]

    def test_group_holding_zero_dropped(self):
        # s41586-026-10358-1 "drawn uniformly from [0,1]"; lc_markers "1.0 (0–16) mg/L" became refs 1–16
        body = ("Allele frequency was drawn uniformly from [0,1] as before [7]. "
                "Values were 1.0 (0–16) mg/L against controls (3).")
        assert sorted(c.ref_number for c in self._extract(body)) == [3, 7]

    def test_orcid_paragraph_skipped(self):
        body = "Author A orcid.org/0000 [1].\n\nNormal text [2]."
        cits = self._extract(body)
        nums = {c.ref_number for c in cits}
        assert nums == {2}

    def test_bare_marker_skipped(self):
        # Sentence is only the citation marker — claim text < 10 chars
        body = "[32–34].\n\nReal sentence with content [5]."
        cits = self._extract(body)
        nums = {c.ref_number for c in cits}
        assert nums == {5}

    def test_dedup_per_sentence(self):
        # One Citation per (ref, sentence): each sentence citing ref 1 keeps its own (PMC3566540)
        body = ("A matrix calcium overload was observed in GM1 gangliosidosis [20]. These observations "
                "reveal that the impact could be more complex than initially proposed [20].")
        assert len([c for c in self._extract(body) if c.ref_number == 20]) == 2

    def test_dedup_within_sentence(self):
        body = "Smith [1] showed this and later confirmed it [1]."
        assert len([c for c in self._extract(body) if c.ref_number == 1]) == 1

    def test_claim_contains_sentence(self):
        body = "Fatigue is common in long COVID (4). Other symptoms vary."
        cits = self._extract(body)
        assert cits[0].claim == "Fatigue is common in long COVID (4)."

    def test_prev_sentence_in_paragraph(self):
        body = ("K417N, E484K and N501Y arose in several lineages. These changes confer\nenhanced affinity [1].\n\n"
                "Fatigue is common (2). Muscle pain is also reported [3].")
        prev = {c.ref_number: c.prev_sentence for c in extract_citations_by_paragraph(body)}
        assert prev[1] == "K417N, E484K and N501Y arose in several lineages."
        assert prev[2] is None   # opens its paragraph: the previous paragraph is not taken
        assert prev[3] == "Fatigue is common (2)."

    def test_hyphenated_linebreak_joined(self):
        body = "SARS-Co-\nV-2 infection [1] was studied."
        cits = self._extract(body)
        assert any(c.ref_number == 1 for c in cits)


# ---------------------------------------------------------------------------
# pdf_extract._split_body_refs — finding the reference list
# ---------------------------------------------------------------------------

class TestSplitBodyRefs:
    def _split(self, text):
        from pdf_extract import _split_body_refs
        return _split_body_refs(text)

    @pytest.mark.parametrize("heading", ["## References", " REFERENCES", "**References:**",
                                         "**References and Notes**",
                                         # bioRxiv preprints: emphasis, a section number, a period
                                         "**_References_**", "# 6. References", "**6.** **References**",
                                         "**6. References**", "9 **REFERENCES**", "## VII. References",
                                         "**References.**", "_Works cited_"])
    def test_heading_variants(self, heading):
        body, refs, method = self._split(f"Body text [1].\n\n{heading}\n1. Smith J. A title. 2020.\n")
        assert method == "heading" and body == "Body text [1]." and refs.startswith(heading.strip())

    @pytest.mark.parametrize("heading", ["**Reference**", "Reference List", "### Reference", "**References Cited**"])
    def test_singular_heading_before_an_entry(self, heading):
        # bioRxiv manuscripts: "**Reference**", "Reference List", followed by an author-year entry
        body, refs, method = self._split(f"Body text (Smith, 2020).\n\n{heading}\n\nSmith, J. (2020). A title.\n")
        assert method == "heading" and refs.startswith(heading)

    def test_singular_table_column_is_not_a_heading(self):
        body, refs, method = self._split("Body text [1].\n\n**Reference**\n\n**[12]**\n\nMore body.\n")
        assert method == "none"

    def test_second_heading_keeps_methods_in_body(self):
        # Nature: refs 1–N, Methods, then the Methods' refs under a second heading (PMC8642242)
        text = ("Main text [1].\n\n References\n1. Smith J. A title. 2020.\n\n## Methods\n"
                "Methods text [2].\n\n###### References\n2. Doe J. Another title. 2021.\n")
        body, refs, _ = self._split(text)
        assert "Methods text [2]." in body and refs.startswith("References")

    def test_heading_repeated_on_each_page_of_the_list(self):
        # Baishideng: "REFERENCES" on every page of the list; the list must not become body (PMC8058655)
        text = ("Main text [1].\n\n##### REFERENCES\n\n1   Yin Y. Title one. 2018; 23: 130-137\n\n"
                "##### REFERENCES\n\n4   Zhong NS. Title four. Lancet 2003; 362: [1353-1358]\n")
        body, refs, _ = self._split(text)
        assert body == "Main text [1]." and refs.startswith("##### REFERENCES")

    def test_table_column_header_is_not_the_heading(self):
        # A "References" table column header comes before the real list (PMC8540328)
        text = ("Intro [1].\n\n|Species|Dose|\n\n**References**\n**(Experimental**\n\nMore body [2].\n\n"
                "**References**\n1. Smith J. A title. 2020.\n")
        body, refs, _ = self._split(text)
        assert "More body [2]." in body and refs.startswith("**References**\n1. Smith")

    def test_npg_list_without_heading_or_period(self):
        # Nature Publishing Group: "1 Klein SL, …" after the acknowledgements, no heading (PMC5579504)
        text = ("Body text [1]. " * 40 + "\n\nWe thank the funders.\n\n"
                "1 Klein SL, Flanagan KL. Sex differences in immune responses. Nat Rev\nImmunol 2016; 16: 626.\n"
                "2 Roberts CW, Walker W. Sex-associated hormones. Clin Microbiol Rev 2001; 14: 476.\n")
        body, refs, method = self._split(text)
        assert method == "pnas_numbered_list" and refs.startswith("1 Klein SL") and "Klein" not in body

    def test_bold_numbers_with_bel_and_corporate_author_second(self):
        # PMC8141332: "**1 \x07Anderson RM, …" (a font glyph read as BEL) and entry 2 "World Health Organization."
        text = ("Body text [1]. " * 40 + "\n\nSupplementary Document\n\n"
                "**1 \x07Anderson RM, Heesterbeek H. How will mitigation measures influence**\n\nthe epidemic? Lancet 2020.\n\n"
                "**2 \x07World Health Organization. Considerations in adjusting public health measures.**\n\nAccessed 2020.\n")
        body, refs, method = self._split(text)
        assert method == "pnas_numbered_list" and "Anderson" in refs and "\x07" not in refs and "Anderson" not in body

    def test_bracket_list_without_heading(self):
        # RevTeX: "[1] M. K. Jenkins …" after the acknowledgements, no heading (bioRxiv 377036v1, 189365v1)
        text = ("Body text [1], as [2] and [3] showed.\n" * 40 + "\nAcknowledgements. We thank the funders.\n\n"
                "[1] M. K. Jenkins and J. J. Moon, J. Immunol. 188, 4135\n(2012).\n\n"
                "[2] D. L. Farber, N. A. Yudanin, and N. P. Restifo, Nat. Rev.\nImmunol. 14, 24 (2014).\n\n"
                "[3] N´edelec, F. J., T. Surrey. 1997. Nature 389, 305.\n")
        body, refs, method = self._split(text)
        assert method == "bracket_list" and refs.startswith("[1] M. K. Jenkins") and "Jenkins" not in body
        assert body.endswith("We thank the funders.")

    _AY_NAMES = ["Bezzerides", "Cole", "Haug", "Kitzes", "Lopez", "Smith"]

    def _ay_paper(self, cited):
        body = "".join(f"As shown before ({n} et al., {2010 + i}), and more text follows here. " * 4 + "\n\n"
                       for i, n in enumerate(self._AY_NAMES[:cited])) * 3
        tail = "".join(f"{n} A. B., Jones C. D. ({2010 + i}). A title of the paper.\n\nJ. Biol. {i}, 1-10.\n\n"
                       for i, n in enumerate(self._AY_NAMES))
        return body + "We thank the funders.\n\n-----\n\n" + tail

    def test_author_year_list_without_heading(self):
        # bioRxiv 034462v1, 170571v1: an author-year list after a page break, no heading; the body cites its entries
        body, refs, method = self._split(self._ay_paper(cited=6))
        assert method == "author_year_list" and "Bezzerides A. B." in refs and "Bezzerides A. B." not in body
        assert body.endswith("We thank the funders.")

    def test_author_year_tail_the_body_hardly_cites_is_not_a_list(self):
        # entry-shaped lines (a table of authors, a supplement's list) the body cites 2 of: not taken
        assert self._split(self._ay_paper(cited=2))[2] == "none"

    def test_bracket_markers_starting_lines_are_not_a_list(self):
        # body lines that start with a marker do not run [1], [2], [3]; nor do affiliations in the first tenth
        text = ("[1] Department of Genetics, A University\n[2] Institute B\n[3] Institute C\n\n"
                + "As shown before\n[1] Smith and colleagues found it. " * 40 + "\n[2] Jones found it too.\n")
        assert self._split(text)[2] == "none"

    def test_numbered_section_heading_is_not_a_list(self):
        text = "Intro [1]. " * 40 + "\n1 Introduction\nText.\n2 Methods\nMore text.\n"
        assert self._split(text)[2] == "none"


# ---------------------------------------------------------------------------
# parse_reference_list
# ---------------------------------------------------------------------------

class TestParseReferenceList:
    def test_three_digit_number_without_space(self):
        # Fixed-width label column: "100.Caudy AA" (PMC3984890 stopped at 99 references)
        from citation_extract import parse_reference_list
        raw = ("References\n99. Ong CT, Corces VG. CTCF. Nat Rev Genet 2014;15:234.\n"
               "**100.Caudy AA, Myers M. Fragile X-related pro-**\ntein. Genes Dev. 2002;16:2491.\n"
               "101.Ishizuka A, Siomi MC. A Drosophila fragile X protein. 2002.\n")
        refs = parse_reference_list(raw)
        assert sorted(refs) == [99, 100, 101] and refs[100].ref_text.startswith("Caudy AA")

    def test_doi_link_broken_across_lines(self):
        from citation_extract import parse_reference_list
        refs = parse_reference_list("1. Smith J. A title. Clin Immunol 2008. <https://doi.org/10.1016/\nj.clim.2008.08.012>\n")
        assert refs[1].doi == "10.1016/j.clim.2008.08.012"

    def test_licence_link_is_not_the_reference(self):
        from citation_extract import parse_reference_list
        refs = parse_reference_list("1. Doe J. A report. 2020.\nThis article is licensed under "
                                    "<http://creativecommons.org/licenses/by/4.0/>\n")
        assert refs[1].url is None and refs[1].ref_text.startswith("Doe J. A report.")

    def test_page_break_inside_an_entry_dropped(self):
        # PMC8196270: "Remdesivir for the\n\n-----\n\ntreatment of Covid-19"; a break with the next page's footer after it
        from citation_extract import parse_reference_list
        raw = ("1. Beigel JH, Kalil AC, et al. Remdesivir for the\n\n-----\n\ntreatment of Covid-19. N Engl J Med. 2020.\n"
               "2. Doe J. Another title. Nature 2010. <http://dx.doi.org/10.1038/nature09399>\n\n-----\n\n"
               "_Cancers 2014, 6_ 2382\n3. Roe J. ---. 2016.\n")
        refs = parse_reference_list(raw)
        assert refs[1].ref_text == "Beigel JH, Kalil AC, et al. Remdesivir for the treatment of Covid-19. N Engl J Med. 2020."
        assert refs[2].ref_text == "Doe J. Another title. Nature 2010. _Cancers 2014, 6_ 2382"
        assert refs[2].doi == "10.1038/nature09399" and refs[3].ref_text == "Roe J. ---. 2016."

    def test_percent_encoded_doi(self):
        from citation_extract import parse_reference_list
        refs = parse_reference_list("1. Smith J. A title. 2010. <http://dx.doi.org/10.2147%2FIJN.S596>\n")
        assert refs[1].doi == "10.2147/IJN.S596"

    def test_doi_link_to_a_pubmed_id_is_not_a_doi(self):
        # e072935 (BMJ Open) links a PubMed id as a DOI: the entry is searched on its text instead
        from citation_extract import parse_reference_list
        refs = parse_reference_list("1. Matheson LN. Lifting ability. Phys Ther 2002;82:249-56. <http://dx.doi.org/11869153>\n")
        assert refs[1].doi is None and refs[1].url is None

    def test_wrapped_volume_line_does_not_replace_an_entry(self):
        from citation_extract import parse_reference_list
        # s43856: "13. Dehlia … J. Infect.\n89, 106297 (2024)." made a fake entry 89
        raw = ("13. Dehlia A. ME/CFS after SARS-CoV-2. J. Infect.\n89, 106297 (2024).\n"
               "14. Doe J. Entry 14. Nature 2015.\n15. Roe J. Another. 2016.\n")
        refs = parse_reference_list(raw)
        assert sorted(refs) == [13, 14, 15] and refs[13].ref_text.endswith("89, 106297 (2024).")

    def test_interleaved_columns_kept(self):
        # Two-column list read across: 11, 2, 12, 3 (PMC4926714)
        from citation_extract import parse_reference_list
        raw = ("1. Alpha A. One. 2001.\n11. Kappa K. Eleven. 2011.\n2. Beta B. Two. 2002.\n"
               "12. Lambda L. Twelve. 2012.\n3. Gamma G. Three. 2003.\n")
        assert sorted(parse_reference_list(raw)) == [1, 2, 3, 11, 12]

    def test_doi_hyphen_from_visible_text(self):
        from citation_extract import parse_reference_list
        raw = "1. X. Blood (2011). doi:10.1182/blood-2011-02-334995 <https://doi.org/10.1182/blood-2011-02334995>\n"
        assert parse_reference_list(raw)[1].doi == "10.1182/blood-2011-02-334995"

    def test_entries_marked_as_headings_and_indented(self):
        from citation_extract import parse_reference_list
        raw = "## 1. Viana R. Omicron in southern Africa. 2022.\n 2. Pulliam J. Reinfection. 2021.\n"
        assert sorted(parse_reference_list(raw)) == [1, 2]

    def test_running_header_is_not_an_entry(self):
        from citation_extract import parse_reference_list
        raw = "7. Smith J. Seven. 2010.\n## 8 Journal of Biomedicine and Biotechnology\n8. Doe J. Eight. 2011.\n"
        assert parse_reference_list(raw)[8].ref_text == "Doe J. Eight. 2011."

    def test_second_numbered_list_skipped_until_refs_continue(self):
        # F1000 peer-review comments, or a numbered list in a Nature paper's Methods (lammi_lc_GWAS)
        from citation_extract import parse_reference_list
        refs = "".join(f"{n}. Author{n} A. Title {n}. 2020.\n" for n in range(1, 7))
        raw = refs + "1. Kindly update the numbers.\n2. Use the word hepatitis.\n3. Please mention it.\n7. Author7 A. Seven. 2021.\n"
        out = parse_reference_list(raw)
        assert out[1].ref_text == "Author1 A. Title 1. 2020." and out[7].ref_text == "Author7 A. Seven. 2021."

    def test_other_label_forms(self):
        # ACS "(1)", italic "_[1]_" and "_1._", "[1]Chen" and a superscript "1Cotsapas" with no space (bioRxiv 10k)
        from citation_extract import parse_reference_list
        for one, two in (("(1) ", "(2) "), ("_[1]_ ", "_[2]_ "), ("_1._ ", "_2._ "), ("[1]", "[2]"), ("1", "2")):
            raw = f"References\n{one}Warren, G. L. A title. 2006.\n{two}Smith, J. Another. 2010.\n"
            refs = parse_reference_list(raw)
            assert sorted(refs) == [1, 2] and refs[2].ref_text.startswith("Smith, J."), one

    def test_label_forms_only_when_entry_one_has_them(self):
        # figure legends "(1) Cell detection: …" after a "1 Chi, N. C." list are not entries (bioRxiv 143057v1)
        from citation_extract import parse_reference_list
        raw = ("References\n1 Chi, N. C. One. 2008.\n2 Scherz, P. J. Two. 2007.\n"
               "(1) 4D reconstruction: Reconstruction of calcium.\n(2) Cell detection: The raw signal.\n")
        assert parse_reference_list(raw)[2].ref_text.startswith("Scherz")

    def test_glued_label_only_for_the_next_number(self):
        from citation_extract import parse_reference_list
        raw = "References\n1Lane T. J. One. 2013.\n2Perez F. Two. On\n30S ribosomes. 2007.\n3Pedregosa F. Three. 2011.\n"
        refs = parse_reference_list(raw)
        assert sorted(refs) == [1, 2, 3] and refs[2].ref_text.endswith("30S ribosomes. 2007.")

    def test_entries_run_together_split_at_the_next_number(self):
        # line numbers or one block: "…295-307. 2. Bechara A, …", "…(2013). 227 2 Morris, S. C."
        from citation_extract import parse_reference_list
        refs = parse_reference_list("References\n1. Adams J. One. Brain 2005;12:295-307. 2. Bechara A, Damasio H. "
                                    "Two. 2000. 227 3 Morris, S. C. Three. 2013.\n4. Doe J. Four. 2014.\n")
        assert sorted(refs) == [1, 2, 3, 4] and refs[1].ref_text.endswith("295-307.")
        assert refs[2].ref_text.startswith("Bechara A") and refs[3].ref_text.startswith("Morris, S. C.")


class TestStripLineNumbers:
    def test_line_numbered_manuscript(self):
        from pdf_extract import _strip_line_numbers
        text = "\n".join(f"{n} line of text {n}" for n in range(380, 480)) + "\n480 **References**"
        assert _strip_line_numbers(text).splitlines()[0] == "line of text 380"

    def test_font_variants_and_unnumbered_tables(self):
        # bioRxiv manuscripts: "209\" text", "365* text", "**204** text"; tables and figure text in between are not
        # numbered, so numbered lines can be a minority of all lines
        from pdf_extract import _strip_line_numbers
        table = "\n".join(f"0.{n} 0.{n + 1}" for n in range(10, 60))
        for fmt in ('{}" ', "{}* ", "**{}** "):
            body = "\n".join(fmt.format(n) + f"text of line {n}" for n in range(1, 101))
            out = _strip_line_numbers(body + "\n" + table + "\n" + fmt.format(101) + "References")
            assert out.splitlines()[0] == "text of line 1" and out.endswith("\nReferences")

    def test_numbered_reference_list_untouched(self):
        # "1 Coleman M, …" (Nature) counts up too, but no entry starts mid-sentence
        from pdf_extract import _strip_line_numbers
        text = "Body text.\n## References\n" + "\n".join(f"{n} Author{n} A. Title {n}. 2020." for n in range(1, 151))
        assert _strip_line_numbers(text) == text

    def test_ordinary_text_untouched(self):
        from pdf_extract import _strip_line_numbers
        text = "Intro text.\n12 patients were seen.\nMore text.\nAnd more."
        assert _strip_line_numbers(text) == text


class TestAuthorYear:
    RAW = ("## References\n"
           "Allan, S. E., Crome, S. Q., Crellin, N. K.,\nPasserini, L., Steiner, T. S., Bacchetta,\n"
           "R., et al. (2007). Activation-induced\nFOXP3 in human T effector cells. Int. Immunol.\n19, 345–354.\n"
           "American Psychiatric Association. (2013). Diagnostic and Statistical Manual of\n"
           "Mental Disorders, 5th Edn. Washington, DC: American Psychiatric Association.\n"
           "Bottou L (2007) Large-scale kernel machines. The MIT Press,\nCambridge\n"
           "Caskey, M., and Klein, F. (2015). Title one. Nature 522, 487–491.\n"
           "Caskey, M., Lee, Y., and Park, J. (2017). Title two. Nat. Med. 23, 185–191.\n"
           "Lee, J., and Park, S. (2020a). First of two. Cell 1, 1–2.\n"
           "Lee, J., and Kim, H. (2020b). Second of two. Cell 2, 3–4.\n")

    def _entries(self):
        from citation_extract import _unnumbered_entries
        return _unnumbered_entries(self.RAW)

    def test_entries_split_by_author_start_after_the_year(self):
        es = self._entries()
        assert len(es) == 7
        assert es[0].startswith("Allan") and "Passerini" in es[0]
        assert es[1].startswith("American Psychiatric") and "Washington, DC" in es[1]
        assert es[2].endswith("Cambridge")

    def _found(self, sentence):
        from citation_extract import _author_year_key, _author_year_refs
        return _author_year_refs(sentence, [_author_year_key(e) for e in self._entries()])

    def _cite(self, sentence):
        return [n for n, _ in self._found(sentence)]

    def test_markers(self):
        assert self._found("Shown before (Allan et al., 2007; Bottou, 2007).") == \
            [(1, "Allan et al., 2007"), (3, "Bottou, 2007")]
        assert self._found("As Allan et al. (2007) showed.") == [(1, "Allan et al. (2007)")]
        assert self._found("In trials (Caskey et al., 2015, 2017).") == \
            [(4, "Caskey et al., 2015"), (5, "2017")]

    def test_parenthetical_group(self):
        assert self._cite("Shown before (Allan et al., 2007; Bottou, 2007).") == [1, 3]

    def test_narrative(self):
        assert self._cite("Allan et al. (2007) showed it.") == [1]

    def test_year_inherits_previous_author(self):
        assert self._cite("In trials (Caskey et al., 2015, 2017).") == [4, 5]

    def test_suffixes(self):
        assert self._cite("As reported (Lee and Park, 2020a).") == [6]
        assert self._cite("As reported (Lee et al., 2020a,b).") == [6, 7]

    def test_organisation(self):
        assert self._cite("Criteria (American Psychiatric Association, 2013).") == [2]

    def test_prose_year_is_not_a_citation(self):
        assert self._cite("In 2015, the trial was stopped.") == []

    def test_extract_citations_picks_author_year(self):
        from citation_extract import extract_citations
        body = "Tregs were studied in detail (Allan et al., 2007). Machines learn at scale (Bottou, 2007)."
        cites, refs = extract_citations(body, self.RAW)
        assert len(refs) == 7 and [c.ref_number for c in cites] == [1, 3]

    BODY = "Tregs were studied in detail (Allan et al., 2007). Machines learn at scale (Bottou, 2007)."

    def test_numbered_alphabetical_list_cited_by_author_and_year(self):
        # "1. Barnes D. (2002) …" in the list, "(Barnes 2002)" in the text: read by the entries' numbers
        from citation_extract import extract_citations
        raw = ("## References\n1. Allan, S. E., et al. (2007). Activation-induced FOXP3. Int. Immunol. 19, 345–354.\n"
               "2. Archer, S. N. (2010). A title. Vision 1, 1–2.\n"
               "4. Bottou L (2007) Large-scale kernel machines. The MIT Press, Cambridge\n")
        cites, refs = extract_citations(self.BODY, raw)
        assert sorted(refs) == [1, 2, 4] and [c.ref_number for c in cites] == [1, 4]

    def test_numbered_rows_after_an_unnumbered_list(self):
        # a table after the list: its numbered rows outnumber half the entries, but the body cites by author and year
        from citation_extract import extract_citations
        rows = "".join(f"{n} Sample{n} whole embryo {n + 30} Illumina\n" for n in range(1, 5))
        cites, refs = extract_citations(self.BODY, self.RAW + rows)
        assert refs[1].ref_text.startswith("Allan") and [c.ref_number for c in cites] == [1, 3]

    def test_given_names_first(self):
        # natbib's plainnat: "Michael I Love, Wolfgang Huber, and Simon Anders." with the year at the end
        from citation_extract import extract_citations
        raw = ("References\nMichael I Love, Wolfgang Huber, and Simon Anders. Moderated estimation of fold change.\n"
               "Genome Biology, 15(12):550, 2014.\nAltuna Akalin, Matthias Kormaksson, and Sheng Li. methylKit.\n"
               "Genome Biology, 13(10):R87, 2012.\nE. D. Adrian. The discharge of impulses. 1926.\n")
        body = "Counts were modelled (Love et al., 2014). Methylation was called (Akalin et al., 2012; Adrian, 1926)."
        cites, refs = extract_citations(body, raw)
        assert len(refs) == 3 and sorted(c.ref_number for c in cites) == [1, 2, 3]

    def test_label_with_a_year_goes(self):
        # natbib apalike "[Akerboom et al., 2012] Akerboom, J., …": the label's year is not the entry's
        from citation_extract import _unnumbered_entries
        raw = ("References\n[Akerboom et al., 2012] Akerboom, J., Chen, T.-W., Wardill, T. J.,\n"
               "Marvin, J. S., and Looger, L. L. (2012). Optimization of GCaMP. J. Neurosci.\n"
               "[Barnes et al., 2017] Barnes, S. J., and Keck, T. (2017). Spine scaling. Neuron.\n")
        es = _unnumbered_entries(raw)
        assert len(es) == 2 and es[0].startswith("Akerboom, J.") and "Marvin" in es[0]

    def test_one_word_per_line_list_rejoined(self):
        # bioRxiv 108944v1: the words of each PDF line joined by " \n "; 154732v1 also has its line numbers between
        from pdf_extract import extract_from_markdown
        entry = " \n ".join("Adams, J. K. (1957). A confidence scale. Am. J. Psychol. 70, 432-6.".split())
        raw = extract_from_markdown("Body (Adams, 1957).\n\n## References\n\n" + entry + "\n", 1).references_raw
        assert "Adams, J. K. (1957). A confidence scale." in raw
        words = "1. Buttiaux R, Boudier A. Comportement des bacteries. Annales. 1960;11:43.".split()
        md = "\n".join(f" {654 + i} \n" + "\n".join(f" {w} " for w in words[2 * i:2 * i + 2]) for i in range(5))
        raw = extract_from_markdown("Body [1].\n\n## References\n\n" + md + "\n", 1).references_raw
        assert "Buttiaux R, Boudier A. Comportement des bacteries. Annales. 1960;11:43." in raw

    def test_page_numbers_by_page_breaks_leave_the_list(self):
        # "16\n\n\n-----" at a page's foot is no entry number: an unnumbered list stays one
        from pdf_extract import extract_from_markdown
        md = ("Body (Allan et al., 2007).\n\n" + self.RAW.replace("Bottou L", "16\n\n\n-----\n\n17\n\nBottou L"))
        raw = extract_from_markdown(md, 2).references_raw
        lines = raw.split("\n")
        assert "16" not in lines and "17" not in lines and "-----" in lines and "Bottou L (2007)" in raw

    def test_page_number_between_a_sentences_halves(self):
        # A manuscript's page number at the foot of a page split the sentence: "5 visualization (28) provides ..."
        from pdf_extract import extract_from_markdown
        md = ("Methods\n\nWe built an interactive viewer. The GenomeSpy\n\n5\n\n\n-----\n\nvisualization [2] provides quick"
              " assessment of methylation patterns.\n\n## References\n\n1. A B. One. J. 2020.\n2. C D. Two. J. 2021.\n")
        paper = extract_from_markdown(md, 2)
        claims = {c.claim for c in extract_citations_by_paragraph(paper.body)}
        assert claims == {"The GenomeSpy visualization [2] provides quick assessment of methylation patterns."}


JATS = """<article><front><article-title>Ignored</article-title></front><body><sec><title>Background</title>
<p>Obesity is common <xref ref-type="bibr" rid="r1">1</xref>-<xref ref-type="bibr" rid="r3">3</xref>.<fig id="f"><caption>
<p>Not prose <xref ref-type="bibr" rid="r2">2</xref>.</p></caption></fig> Exercise is thought to help a little
<xref ref-type="bibr" rid="r2 r3">2,3</xref>, as a <xref ref-type="fig" rid="f">figure</xref> shows.</p></sec></body>
<back><ref-list><ref id="r1"><mixed-citation>Smith J. A paper. <pub-id pub-id-type="doi">10.1000/a</pub-id></mixed-citation></ref>
<ref id="r2"><element-citation><name>Lee K</name><article-title>Another</article-title>
<pub-id pub-id-type="pmid">123</pub-id></element-citation></ref>
<ref id="r3"><mixed-citation>Doe J. Text only. J Med. 2020.</mixed-citation></ref></ref-list></back></article>"""


class TestDirectInput:
    def _cites(self, paper):
        citations, refs = extract_citations(paper.body, paper.references_raw)
        return [(c.ref_number, c.claim) for c in citations], refs

    def test_jats_file_numbers_citations_from_its_links(self, tmp_path):
        (tmp_path / "paper.xml").write_text(JATS, encoding="utf-8")
        cites, refs = self._cites(pdf_extract.extract_paper(str(tmp_path / "paper.xml")))
        assert [n for n, _ in cites] == [1, 2, 3, 2, 3]
        assert cites[0][1] == "Obesity is common [1–3]."
        assert "Not prose" not in " ".join(c for _, c in cites)
        assert refs[1].doi == "10.1000/a" and refs[2].url == "https://pubmed.ncbi.nlm.nih.gov/123/"
        assert refs[3].ref_text.startswith("Doe J.")

    @pytest.mark.parametrize("links, want", [
        ('<x r="1"/> <x r="2"/>', "[1, 2]"),                       # BMJ: one link each, a space between
        ('<x r="1"/>, <x r="2"/>,<x r="4"/>', "[1, 2, 4]"),
        ('<x r="1"/>; <x r="2"/>', "[1, 2]"),
        ('<x r="1"/><x r="2"/>', "[1, 2]"),
        ('<x r="2"/>–<x r="4"/>, <x r="5"/>', "[2–4, 5]"),         # a dash between two links is a range
        ('<sup><x r="1"/>-<x r="3"/></sup>', "[1–3]"),
        ('[<x r="3"/>]', "[3]"),                                   # PLOS: the brackets are in the text
        ('[<x r="3"/>],[<x r="4"/>]', "[3, 4]"),                    # BMC: brackets round each link
        ('[<x r="3"/>, <x r="4"/>]', "[3, 4]"),
        ('[<x r="2"/>–<x r="5"/>]', "[2–5]"),
        ('<x r="1"/> and <x r="2"/>', "[1] and [2]"),               # words between: two groups
        ('(Smith et al., <x r="1"/>; Lee, <x r="2"/>)', "(Smith et al., [1]; Lee, [2])"),
    ])
    def test_jats_adjacent_links_are_one_group(self, links, want):
        links = re.sub(r'<x r="(\d)"/>', r'<xref ref-type="bibr" rid="r\1">\1</xref>', links)
        refs = "".join(f'<ref id="r{n}"><mixed-citation>Ref {n}.</mixed-citation></ref>' for n in range(1, 6))
        xml = f"<article><body><p>Exercise helps {links}.</p></body><back><ref-list>{refs}</ref-list></back></article>"
        assert pdf_extract.extract_from_jats(xml).body == f"Exercise helps {want}."

    @pytest.mark.parametrize("entry, doi", [
        ("Smith J. A paper. J Med. 2020. https://doi.org/10.1000/a.b .", "10.1000/a.b"),   # bioRxiv: text only
        ("Smith J. A paper. J Med. 2020. doi:10.1000/c", "10.1000/c"),
        ('Smith J. A paper. <pub-id pub-id-type="pmid">12</pub-id> doi: 10.1000/d', "10.1000/d"),
    ])
    def test_jats_doi_in_entry_text(self, entry, doi):
        xml = (f'<article><body><p>Exercise helps <xref ref-type="bibr" rid="r1">1</xref>.</p></body><back><ref-list>'
               f'<ref id="r1"><mixed-citation>{entry}</mixed-citation></ref></ref-list></back></article>')
        _, refs = self._cites(pdf_extract.extract_from_jats(xml))
        assert refs[1].doi == doi

    def test_jats_year_is_the_earliest_pub_date(self, tmp_path):
        xml = JATS.replace("<front>", "<front><article-meta><pub-date pub-type=\"pmc-release\"><year>2021</year></pub-date>"
                                      "<pub-date pub-type=\"epub\"><year>2020</year></pub-date></article-meta>")
        (tmp_path / "paper.xml").write_text(xml, encoding="utf-8")
        out = citation_extract.extract_to_json(str(tmp_path / "paper.xml"), str(tmp_path / "out.json"))
        assert (out["paper_year"], out["paper_year_from"]) == (2020, "jats")
        assert [c["prev_sentence"] for c in out["citations"]] == [None] * 3 + ["Obesity is common [1–3]."] * 2

    def test_markdown_file(self, tmp_path):
        (tmp_path / "draft.md").write_text(
            "# Draft\n\nObesity is common in adults [1]. Exercise is thought to help a little [2].\n\n## References\n\n"
            "1. Smith J. A paper. J Med. 2020. doi:10.1000/a\n2. Doe J. Another paper. J Med. 2021. doi:10.1000/b\n", encoding="utf-8")
        cites, refs = self._cites(pdf_extract.extract_paper(str(tmp_path / "draft.md")))
        assert [n for n, _ in cites] == [1, 2] and refs[2].doi == "10.1000/b"

    def test_markdown_links_bare_dois_only(self):
        assert pdf_extract._link_dois("Doe J. 2021. doi:10.1000/b.") == "Doe J. 2021. <https://doi.org/10.1000/b>."
        linked = "Doe J. 2021. doi:10.1000/b.<https://doi.org/10.1000/b>"
        assert pdf_extract._link_dois(linked) == linked
        linked = "https://doi.org/10.1000/b.](https://doi.org/10.1000/b)"
        assert pdf_extract._link_dois(linked) == linked

    @pytest.mark.parametrize("printed, doi", [
        ("Nature 1: 2. doi:10.1038/nature08866.", "10.1038/nature08866"),
        ("Nature 1: 2. DOI 10.1038/ng.3458.", "10.1038/ng.3458"),
        ("Nature 1: 2. doi:\n10.1038/nature08866.", "10.1038/nature08866"),         # label at the line's end
        ("Nature 1: 2. doi:\n\n10.1038/nature08866. PMID: 1", "10.1038/nature08866"),
        ("Neuron 9. http://dx.doi.org/10.1016/j.neuron.2012.08.040.", "10.1016/j.neuron.2012.08.040"),
        ("Curr Opin 26:84-91.10.1016/j.sbi.2014.05.005", "10.1016/j.sbi.2014.05.005"),   # bare
        ("_J Cell Biol._ 205:313–324. https://doi.org/10.1083/jcb.201312024._", "10.1083/jcb.201312024"),
        ("Proc **111, 556, doi:10.1073/pnas.1314114111).**", "10.1073/pnas.1314114111"),
        ("Zenodo. Available from: `https://doi.org/10.5281/zenodo.999487.`", "10.5281/zenodo.999487"),
        # a Paperpile link on the line does not stop the printed DOI being read
        ("Singularity. http://dx.doi.org/10.5281/zenodo.60736. <http://paperpile.com/b/CWjLko/axN5>",
         "10.5281/zenodo.60736"),
        ("GigaScience 4. https://doi.org/10.1186/s13742\xad015\xad0061\xadx", "10.1186/s13742-015-0061-x"),
        ("Nat Struct Mol Biol 17, 688. doi: 10.1038/nsmb.\n1831", "10.1038/nsmb.1831"),     # broken at a line end
        ("Nature 494, 238. doi: 10.1038/_\nnature11846", "10.1038/nature11846"),
        ("Cell 172, 1. doi:10.1016/j.\ncell.2018.01.001", "10.1016/j.cell.2018.01.001"),   # Elsevier, after "j."
        ("Lancet 395. [doi: 10.1016/S0140-6736(20)30566-3]](http://www.ncbi.nlm.nih.gov/pubmed/32171076)",
         "10.1016/S0140-6736(20)30566-3"),
    ])
    def test_pdf_reference_list_dois_read(self, printed, doi):
        md = ("Exercise helps a little in most adults [1].\n\n## References\n\n1. Smith J. A paper. " + printed
              + "\n2. Doe J. Another paper. J Med. 2021.\n")
        paper = pdf_extract.extract_from_markdown(md, 3)
        _, refs = self._cites(paper)
        assert refs[1].doi == doi and refs[2].doi is None

    def test_doi_at_an_entry_end_not_joined_to_the_next_entry(self):
        md = ("Exercise helps a little in most adults [1].\n\n## References\n\n1. Smith J. A paper. doi:10.1000/a.\n"
              "2. Doe J. Another paper. J Med. 2021.\n")
        _, refs = self._cites(pdf_extract.extract_from_markdown(md, 3))
        assert refs[1].doi == "10.1000/a" and refs[2].doi is None

    @pytest.mark.parametrize("text", ["doi:10.1000/abc.\nde Vries K (2012)", "doi:10.1000/abc.\nd'Alembert J. (1750)"])
    def test_doi_ending_in_a_dot_not_joined_to_a_word(self, text):
        assert pdf_extract._link_dois(text) == "<https://doi.org/10.1000/abc>." + text[len("doi:10.1000/abc."):]

    def test_doi_cut_before_a_blank_line_not_linked(self):
        text = "Ann Intern Med. https://doi.org/10.7326/0003-4819-146-5-_\n\n200703060-00004"
        assert pdf_extract._link_dois(text) == text

    def test_pdf_body_dois_not_linked(self):
        md = "Data are at doi:10.5281/zenodo.1 [1].\n\n## References\n\n1. Smith J. A paper. doi:10.1000/a\n"
        assert "doi:10.5281/zenodo.1" in pdf_extract.extract_from_markdown(md, 3).body

    def test_dois_in_other_links_left_alone(self):
        for line in ("<http://www.bioone.org/doi/abs/10.1673/031.012.10901>",
                     "<https://academic.oup.com/x?doi=10.1093/nar/gkw1092>"):
            assert pdf_extract._link_dois(line) == line

    def test_form_without_a_stream_is_skipped(self):
        # A form XObject with no stream data (bioRxiv 194175v1): xref_stream is None, which crashed the strip
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Kept text")
        shape = page.new_shape()
        shape.draw_line((10, 200), (300, 200))
        shape.finish()
        shape.commit()
        empty = doc.get_new_xref()
        doc.update_object(empty, "<< /Type /XObject /Subtype /Form /BBox [0 0 0 0] /Resources << >> >>")
        resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
        doc.xref_set_key(resources, "XObject", f"<< /Fm1 {empty} 0 R >>")
        stripped = pdf_extract._open_stripped(stream=doc.tobytes(), filetype="pdf")
        assert "Kept text" in stripped[0].get_text()

    def test_url_goes_the_path_route(self, monkeypatch):
        # a PDF given by URL is read as a local one: extract_from_path on its bytes
        import fitz, io
        doc = fitz.open()
        doc.new_page().insert_text((50, 100), "Kept text")
        data = doc.tobytes()
        seen = []
        real = pdf_extract.extract_from_path
        monkeypatch.setattr(pdf_extract.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(data))
        monkeypatch.setattr(pdf_extract, "extract_from_path", lambda p: seen.append(p) or real(p))
        paper = pdf_extract.extract_from_url("https://example.org/a.pdf")
        assert seen == [data] and "Kept text" in paper.body

    def test_pages_lose_their_drawings_and_keep_their_text(self):
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Kept text")
        shape = page.new_shape()
        for i in range(5):
            shape.draw_line((10, 200 + i), (300, 200 + i))
            shape.finish()
        shape.commit()
        stripped = pdf_extract._open_stripped(stream=doc.tobytes(), filetype="pdf")
        assert len(stripped[0].get_cdrawings()) == 0 and "Kept text" in stripped[0].get_text()

    def test_path_operators_go_and_strings_stay(self):
        stream = b"q 10 20 m 30 40 l S 1 2 3 4 re f BT /F1 9 Tf (the ET s or 40 s) Tj [(a f)-20(b \\) n)] TJ ET Q\n"
        out = pdf_extract._without_paths(stream)
        assert b"(the ET s or 40 s) Tj" in out and b"[(a f)-20(b \\) n)] TJ" in out and b"/F1 9 Tf" in out
        assert b" m" not in out and b" l" not in out and b" re" not in out and b" S" not in out

    def test_identifiers(self):
        assert pdf_extract.is_identifier("PMC1234567") and pdf_extract.is_identifier("10.1016/j.cell.2020.01.001")
        assert not pdf_extract.is_identifier("paper.pdf") and not pdf_extract.is_identifier("https://x.org/a.pdf")


class _Page:
    def __init__(self, text):
        self.text = text

    def get_text(self):
        return self.text


def test_own_doi_is_the_one_on_most_pages():
    doc = [_Page("Bull World Health Organ 2010;88:815 | doi:10.2471/BLT.09.067231. See also 10.1000/other.1"),
           _Page("text doi: 10.2471/BLT.09.067231"), _Page("10.2471/BLT.09.067231 and 10.1016/j.ref.2009.1")]
    assert pdf_extract._own_doi(doc) == "10.2471/blt.09.067231"
    assert pdf_extract._own_doi([_Page("10.3389/fpsyt.2023.1291670DOI x"), _Page("10.1136/​bmjopen-2025-1")]) == "10.3389/fpsyt.2023.1291670"
    assert pdf_extract._own_doi([_Page("no doi here"), _Page("10.1/x.1")]) is None



class TestLayoutJoin:
    """join_layout_breaks on a PDF made here, each line its own Markdown block as in a manuscript draft. Lines are
    word-wrapped to the column, so a line ends where the next word would not have fit."""
    WIDTH, LEFT, PITCH, SIZE = 300, 72, 14, 10
    TEXT = ("Interpretation is complicated by differences in case and control selection, background morbidity, "
            "and healthcare seeking behaviour, so that individuals who develop the condition may already differ "
            "from comparison groups before infection, making causal interpretation challenging for everyone. "
            "Our findings agree with earlier reports of increased utilization in long COVID [2, 9], though "
            "estimates vary with case definitions, coding practices and the comparison group that was used.")

    def _wrap(self, text):
        import fitz
        lines = [""]
        for word in text.split():
            trial = (lines[-1] + " " + word).strip()
            if lines[-1] and fitz.get_text_length(trial, fontsize=self.SIZE) > self.WIDTH:
                lines.append(word)
            else:
                lines[-1] = trial
        return lines

    def _join(self, pages):
        """pages: lists of (line, options) with options indent, size, gap (extra space above). The joined blocks."""
        import fitz
        doc, blocks = fitz.open(), []
        for lines in pages:
            page, y = doc.new_page(), 100
            for line, opt in lines:
                y += opt.get("gap", 0)
                page.insert_text((self.LEFT + opt.get("indent", 0), y), line, fontsize=opt.get("size", self.SIZE))
                blocks.append(line)
                y += self.PITCH
        md = "\n\n".join(blocks)
        return pdf_extract.join_layout_breaks(md, pdf_extract.PageLayout(doc)).split("\n\n")

    def _lines(self, **opt):
        return [(line, opt if i == 0 else {}) for i, line in enumerate(self._wrap(self.TEXT))]

    def test_lines_of_a_paragraph_joined(self):
        assert self._join([self._lines()]) == [" ".join(self._wrap(self.TEXT))]

    def test_new_paragraph_not_joined(self):
        """After a line that ends without a full stop: an indented line, or one below a paragraph gap, starts anew."""
        first = [(line, {}) for line in self._wrap(self.TEXT)[:3]]   # the third line ends mid-sentence
        for opt in ({"indent": 20}, {"gap": 6}):
            out = self._join([first + self._lines(**opt)])
            assert len(out) == 2 and out[1].startswith("Interpretation")

    def test_heading_not_joined(self):
        lines = self._wrap(self.TEXT)
        out = self._join([[(lines[0], {}), ("Methods and materials", {"size": 14})] + [(l, {}) for l in lines[1:]]])
        assert "Methods and materials" in out

    def test_page_break_joined(self):
        lines = [(line, {}) for line in self._wrap(self.TEXT)]
        assert self._join([lines[:3], lines[3:]]) == [" ".join(self._wrap(self.TEXT))]


def test_europepmc_timeout_is_tried_twice_then_said_plainly(monkeypatch):
    import requests
    calls = []

    def slow(*a, **k):
        calls.append(a[0])
        raise requests.exceptions.ReadTimeout("read timed out")
    monkeypatch.setattr(pdf_extract.requests, "get", slow)
    monkeypatch.setattr(pdf_extract, "_openalex_pmcid", lambda doi: None)   # OpenAlex names no PMCID: Europe PMC's search
    monkeypatch.setattr(pdf_extract.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit) as e:
        pdf_extract._identifier_jats("10.1371/journal.pmed.0020124")
    assert len(calls) == 2 and "did not answer" in str(e.value) and "ReadTimeout" in str(e.value)


def test_identifier_goes_by_openalex_and_the_pmc_bucket(monkeypatch):
    import sources
    monkeypatch.setattr(sources, "openalex_work", lambda doi: {"ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/1182327"}})
    asked = []
    monkeypatch.setattr(sources, "pmc_jats", lambda pmcid: asked.append(pmcid) or "<article/>")
    monkeypatch.setattr(pdf_extract, "_europepmc_get", lambda *a, **k: pytest.fail("Europe PMC asked"))
    assert pdf_extract._identifier_jats("10.1371/journal.pmed.0020124") == "<article/>" and asked == ["PMC1182327"]
