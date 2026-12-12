"""docx_extract: small .docx files written here, in the shapes Word and the citation managers save."""
import base64
import json
import zipfile
from xml.sax.saxutils import escape, quoteattr

from citation_extract import extract_citations, parse_reference_list
from pdf_extract import extract_paper

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" ' \
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def r(text, sup=False):
    rpr = '<w:rPr><w:vertAlign w:val="superscript"/></w:rPr>' if sup else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def p(*runs, style=None, num=None):
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + \
        (f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num}"/></w:numPr>' if num else "")
    return f"<w:p>{'<w:pPr>' + ppr + '</w:pPr>' if ppr else ''}{''.join(runs)}</w:p>"


def field(instr, shown, data=None):
    begin = f'<w:fldChar w:fldCharType="begin"><w:fldData>{data}</w:fldData></w:fldChar>' if data else \
        '<w:fldChar w:fldCharType="begin"/>'
    half = len(instr) // 2   # Word splits long instructions over runs
    return (f'<w:r>{begin}</w:r><w:r><w:instrText xml:space="preserve">{escape(instr[:half])}</w:instrText></w:r>'
            f'<w:r><w:instrText xml:space="preserve">{escape(instr[half:])}</w:instrText></w:r>'
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>{r(shown)}<w:r><w:fldChar w:fldCharType="end"/></w:r>')


def docx(path, body, numbering=None, styles=None, endnotes=None, rels=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f"<w:document {W}><w:body>{body}</w:body></w:document>")
        if numbering:
            z.writestr("word/numbering.xml", f"<w:numbering {W}>{numbering}</w:numbering>")
        if styles:
            z.writestr("word/styles.xml", f"<w:styles {W}>{styles}</w:styles>")
        if endnotes:
            z.writestr("word/endnotes.xml", f"<w:endnotes {W}>{endnotes}</w:endnotes>")
        if rels:
            z.writestr("word/_rels/document.xml.rels",
                       '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                       + "".join(f'<Relationship Id="{k}" Target="{v}" TargetMode="External"/>' for k, v in rels.items())
                       + "</Relationships>")
    return str(path)


def cites(paper):
    found, refs = extract_citations(paper.body, paper.references_raw)
    return [(c.ref_number, c.claim) for c in found], refs


DECIMAL = ('<w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
           '<w:lvlText w:val="%1."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>')
HEADING = '<w:style w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>'
SMITH = {"title": "Statins lower LDL cholesterol in older adults", "DOI": "10.1000/smith.2019",
         "author": [{"family": "Smith", "given": "Jane"}], "issued": {"date-parts": [[2019]]}, "container-title": "Heart"}
JONES = {"title": "Exercise and blood pressure: a randomised trial", "DOI": "10.1000/jones.2020",
         "author": [{"family": "Jones", "given": "Ann B"}], "issued": {"date-parts": [[2020]]}, "container-title": "BMJ"}


def zotero(*items):
    return " ADDIN ZOTERO_ITEM CSL_CITATION " + json.dumps({"citationItems": [
        {"id": i, "uris": [f"http://zotero.org/users/1/items/{it['DOI']}"], "itemData": it} for i, it in enumerate(items)]})


class TestWithoutFields:
    def test_numbered_list_references_and_superscript_markers(self, tmp_path):
        body = (p(r("Introduction"), style="Heading1")
                + p(r("Statins lower LDL cholesterol in older adults as shown before."), r("1,2", sup=True),
                    r(" Obesity is measured in kg/m"), r("2", sup=True), r(" in most cohorts of this kind."))
                + p(r("References"), style="Heading1")
                + p(r("Smith J. Statins lower LDL cholesterol in older adults. Heart 2019. doi:10.1000/smith.2019"), num=1)
                + p(r("Jones AB. Exercise and blood pressure: a randomised trial. BMJ 2020."), num=1))
        paper = extract_paper(docx(tmp_path / "a.docx", body, numbering=DECIMAL, styles=HEADING))
        assert "## Introduction" in paper.body
        assert "adults as shown before.[1,2]" in paper.body
        refs = parse_reference_list(paper.references_raw)
        assert sorted(refs) == [1, 2] and refs[1].doi == "10.1000/smith.2019"
        found, _ = cites(paper)
        assert {n for n, _ in found} == {1, 2}                      # the m[2] exponent is not a citation

    def test_tables_after_the_list_left_out(self, tmp_path):
        # Mikko's draft: "Figures and tables" after the references, a table note "[1] Differs ..." replaced entry 1
        body = (p(r("Statins lower LDL cholesterol in older adults as shown before."), r("1,2", sup=True))
                + p(r("References"), style="Heading1")
                + p(r("Smith J. Statins lower LDL cholesterol in older adults. Heart 2019. doi:10.1000/smith.2019"), num=1)
                + p(r("Jones AB. Exercise and blood pressure: a randomised trial. BMJ 2020."), num=1)
                + p(r("Figures and tables"), style="Heading1")
                + p(r("Number of comorbidities, mean (SD) | 1.33 (1.54) | 0.906 (1.12)"), r("1", sup=True))
                + p(r("[1] Differs between clusters by construction.")))
        paper = extract_paper(docx(tmp_path / "a.docx", body, numbering=DECIMAL, styles=HEADING))
        found, refs = cites(paper)
        assert refs[1].doi == "10.1000/smith.2019" and refs[2].ref_text.endswith("BMJ 2020.")
        assert {n for n, _ in found} == {1, 2} and len(found) == 2

    def test_appendix_without_heading_ends_the_list(self, tmp_path):
        # Neither "References" nor "Appendix A" a Word heading (OSF drafts): the appendix ran on into the last entry
        body = (p(r("Exercise lowers blood pressure in adults with hypertension (Jones, 2020)."))
                + p(r("References"))
                + p(r("Jones, A. B. (2020). Exercise and blood pressure: a randomised trial. BMJ, 3, 1-9."))
                + p(r("Smith, J. (2019). Statins lower LDL cholesterol in older adults. Heart, 2, 4-8."))
                + p(r("Appendix A"))
                + p(r("Use this rubric to evaluate any candidate construct across eight criteria."))
                + p(r("Table A1"))
                + p(r("Criterion | Definition | Diagnostic questions |")))
        paper = extract_paper(docx(tmp_path / "a.docx", body))
        assert "Appendix" not in paper.references_raw and "rubric" not in paper.references_raw
        assert paper.references_raw.rstrip().endswith("Heart, 2, 4-8.")

    def test_endnotes_are_the_reference_list(self, tmp_path):
        body = p(r("Exercise lowers blood pressure in adults with hypertension."),
                 '<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:endnoteReference w:id="7"/></w:r>')
        notes = ('<w:endnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:endnote>'
                 '<w:endnote w:id="7">' + p('<w:r><w:endnoteRef/></w:r>',
                                            r(" Jones AB. Exercise and blood pressure: a randomised trial. BMJ 2020.")) +
                 "</w:endnote>")
        paper = extract_paper(docx(tmp_path / "a.docx", body, endnotes=notes))
        found, refs = cites(paper)
        assert found == [(1, "Exercise lowers blood pressure in adults with hypertension.[1]")]
        assert refs[1].ref_text.startswith("Jones AB.")

    def test_tracked_deletion_left_out_insertion_kept(self, tmp_path):
        body = p(r("Statins "), '<w:del><w:r><w:delText>never </w:delText></w:r></w:del>',
                 '<w:ins><w:r><w:t xml:space="preserve">often </w:t></w:r></w:ins>', r("lower LDL [1]."))
        paper = extract_paper(docx(tmp_path / "a.docx", body + p(r("References"), style="Heading1") +
                                   p(r("1. Smith J. Statins. Heart 2019.")), styles=HEADING))
        assert "Statins often lower LDL [1]." in paper.body

    def test_doi_hyperlink_kept_on_the_entry(self, tmp_path):
        body = (p(r("Statins lower LDL cholesterol in older adults [1]."))
                + p(r("References"), style="Heading1")
                + p(r("1. Smith J. Statins lower LDL. Heart 2019. "),
                    f'<w:hyperlink r:id="rId9">{r("Full text")}</w:hyperlink>'))
        paper = extract_paper(docx(tmp_path / "a.docx", body, styles=HEADING,
                                   rels={"rId9": "https://doi.org/10.1000/smith.2019"}))
        assert parse_reference_list(paper.references_raw)[1].doi == "10.1000/smith.2019"


class TestWithFields:
    def test_zotero_author_year_numbered_by_first_citation_entries_from_the_bibliography(self, tmp_path):
        bib = ' ADDIN ZOTERO_BIBL {"uncited":[]} CSL_BIBLIOGRAPHY '
        body = (p(r("Exercise lowers blood pressure in adults "), field(zotero(JONES), "(Jones, 2020)"), r("."))
                + p(r("Statins and exercise both help older adults "), field(zotero(SMITH, JONES), "(Smith, 2019; Jones, 2020)"),
                    r(". Obesity is measured in kg/m"), r("2", sup=True), r(" here."))
                + p(r("References"), style="Heading1")
                + p('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                    f'<w:r><w:instrText xml:space="preserve">{bib}</w:instrText></w:r>'
                    '<w:r><w:fldChar w:fldCharType="separate"/></w:r>',
                    r("Jones, A. B. (2020). Exercise and blood pressure: A randomised trial. BMJ."))
                + p(r("Smith, J. (2019). Statins lower LDL cholesterol in older adults. Heart."),
                    '<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        paper = extract_paper(docx(tmp_path / "a.docx", body, styles=HEADING))
        assert paper.split_method == "docx_fields"
        assert "adults [1]." in paper.body and "older adults [1, 2]." in paper.body
        assert "kg/m2" in paper.body and "References" not in paper.body
        refs = parse_reference_list(paper.references_raw)
        assert refs[1].ref_text.startswith("Jones, A. B. (2020)") and refs[1].doi == "10.1000/jones.2020"
        assert refs[2].ref_text.startswith("Smith, J. (2019)") and refs[2].doi == "10.1000/smith.2019"
        found, _ = cites(paper)
        assert sorted(n for n, _ in found) == [1, 1, 2]

    def test_mendeley_desktop_without_bibliography_writes_entries_from_records(self, tmp_path):
        instr = " ADDIN CSL_CITATION " + json.dumps({"citationItems": [
            {"id": "ITEM-1", "uris": ["http://www.mendeley.com/documents/?uuid=a"], "itemData": SMITH}]})
        paper = extract_paper(docx(tmp_path / "a.docx", p(r("Statins lower LDL in older adults "), field(instr, "[1]"), r("."))))
        refs = parse_reference_list(paper.references_raw)
        assert refs[1].ref_text.startswith("Smith J. Statins lower LDL cholesterol in older adults. Heart. 2019")
        assert refs[1].doi == "10.1000/smith.2019"

    def test_endnote_record_in_base64_field_data(self, tmp_path):
        rec = ("<EndNote><Cite><Author>Smith</Author><Year>2019</Year><RecNum>12</RecNum><record><rec-number>12</rec-number>"
               '<foreign-keys><key app="EN" db-id="x9">12</key></foreign-keys>'
               "<contributors><authors><author>Smith, Jane</author></authors></contributors>"
               '<titles><title><style face="normal">Statins lower LDL cholesterol in older adults</style></title></titles>'
               "<dates><year>2019</year></dates><electronic-resource-num>10.1000/smith.2019</electronic-resource-num>"
               "</record></Cite></EndNote>")
        data = base64.b64encode(rec.encode()).decode()
        inner = (f'<w:r><w:fldChar w:fldCharType="begin"><w:fldData>{data}</w:fldData></w:fldChar></w:r>'
                 '<w:r><w:instrText> ADDIN EN.CITE.DATA </w:instrText></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>')
        cite = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> ADDIN EN.CITE </w:instrText></w:r>' + inner +
                '<w:r><w:fldChar w:fldCharType="separate"/></w:r>' + r("1", sup=True) + '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
        reflist = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> ADDIN EN.REFLIST </w:instrText></w:r>'
                   '<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
        body = (p(r("Statins lower LDL cholesterol in older adults."), cite)
                + p(reflist, r("1.\tSmith J. Statins lower LDL cholesterol in older adults. Heart 2019;3:1-9."),
                    '<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        paper = extract_paper(docx(tmp_path / "a.docx", body))
        found, refs = cites(paper)
        assert found == [(1, "Statins lower LDL cholesterol in older adults.[1]")]
        assert refs[1].ref_text.startswith("Smith J. Statins") and refs[1].doi == "10.1000/smith.2019"

    def test_endnote_record_in_both_instruction_and_data(self, tmp_path):
        # Real EndNote files (OSF drafts, 2026-11-12) carry the XML in the field's text and again in EN.CITE.DATA:
        # read together they were two documents, the parse failed and the citation was dropped
        rec = ("<EndNote><Cite><Author>Smith</Author><Year>2019</Year><RecNum>12</RecNum><record><rec-number>12</rec-number>"
               '<foreign-keys><key app="EN" db-id="x9">12</key></foreign-keys>'
               "<contributors><authors><author>Smith, Jane</author></authors></contributors>"
               "<titles><title>Statins lower LDL cholesterol in older adults</title></titles>"
               "<dates><year>2019</year></dates><electronic-resource-num>10.1000/smith.2019</electronic-resource-num>"
               "</record></Cite></EndNote>")
        data = base64.b64encode(rec.encode()).decode()
        inner = (f'<w:r><w:fldChar w:fldCharType="begin"><w:fldData>{data}</w:fldData></w:fldChar></w:r>'
                 '<w:r><w:instrText> ADDIN EN.CITE.DATA </w:instrText></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>')
        cite = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                f'<w:r><w:instrText xml:space="preserve"> ADDIN EN.CITE {escape(rec)}</w:instrText></w:r>' + inner +
                '<w:r><w:fldChar w:fldCharType="separate"/></w:r>' + r("1", sup=True) + '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
        reflist = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> ADDIN EN.REFLIST </w:instrText></w:r>'
                   '<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
        body = (p(r("Statins lower LDL cholesterol in older adults."), cite)
                + p(reflist, r("1.\tSmith J. Statins lower LDL cholesterol in older adults. Heart 2019;3:1-9."),
                    '<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        found, refs = cites(extract_paper(docx(tmp_path / "a.docx", body)))
        assert found == [(1, "Statins lower LDL cholesterol in older adults.[1]")] and len(refs) == 1
        assert refs[1].doi == "10.1000/smith.2019"

    def test_numbered_list_keeps_its_printed_numbers(self, tmp_path):
        # A draft (alpha upload, 2026-12-11): the Introduction's citations typed as numbers ("(1)"), EndNote fields only
        # from Methods on. Numbered by first field citation, Smith became [1] and the typed "(1)" pointed at him; and an
        # entry wrapped onto a second paragraph ("(Finnish" / "version)") was read as an entry of its own.
        rec = ("<EndNote><Cite><Author>Smith</Author><Year>2019</Year><RecNum>12</RecNum><record><rec-number>12</rec-number>"
               '<foreign-keys><key app="EN" db-id="x9">12</key></foreign-keys>'
               "<contributors><authors><author>Smith, Jane</author></authors></contributors>"
               "<titles><title>Statins lower LDL cholesterol in older adults</title></titles>"
               "<dates><year>2019</year></dates></record></Cite></EndNote>")
        cite = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                f'<w:r><w:instrText xml:space="preserve"> ADDIN EN.CITE {escape(rec)}</w:instrText></w:r>'
                '<w:r><w:fldChar w:fldCharType="separate"/></w:r>' + r("(2)") + '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
        reflist = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> ADDIN EN.REFLIST </w:instrText></w:r>'
                   '<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
        body = (p(r("Exercise lowers blood pressure in adults with hypertension (1)."))
                + p(r("Statins lower LDL cholesterol in older adults "), cite, r("."))
                + p(reflist, r("1.\tJones AB. Exercise and blood pressure: a randomised trial. BMJ 2020."))
                + p(r("2.\tSmith J. Statins lower LDL cholesterol in older adults (Finnish"))
                + p(r("version). Heart 2019;3:1-9."), '<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        found, refs = cites(extract_paper(docx(tmp_path / "a.docx", body)))
        assert sorted(n for n, _ in found) == [1, 2] and len(refs) == 2
        assert dict(found)[1].startswith("Exercise") and dict(found)[2].startswith("Statins")
        assert refs[1].ref_text.startswith("Jones AB.") and refs[2].ref_text.endswith("(Finnish version). Heart 2019;3:1-9.")

    def test_a_few_fields_rest_typed_read_plain(self, tmp_path):
        # One citation inserted with Mendeley, the rest and the list typed: the plain read keeps them all
        instr = " ADDIN CSL_CITATION " + json.dumps({"citationItems": [
            {"id": "ITEM-1", "uris": ["http://www.mendeley.com/documents/?uuid=a"], "itemData": SMITH}]})
        body = (p(r("Statins lower LDL cholesterol in older adults as reported "), field(instr, "[1]"), r("."))
                + p(r("Exercise lowers blood pressure in adults with hypertension [2]."))
                + p(r("References"), style="Heading1")
                + p(r("Smith J. Statins lower LDL cholesterol in older adults. Heart 2019. doi:10.1000/smith.2019"), num=1)
                + p(r("Jones AB. Exercise and blood pressure: a randomised trial. BMJ 2020."), num=1))
        found, refs = cites(extract_paper(docx(tmp_path / "a.docx", body, numbering=DECIMAL, styles=HEADING)))
        assert {n for n, _ in found} == {1, 2} and refs[2].ref_text.startswith("Jones AB.")

    def test_one_work_under_two_managers_is_one_reference(self, tmp_path):
        # OSF draft xa2td: Zotero and EndNote citations, and two Zotero libraries, in one draft; each work printed once
        # in the bibliography. The second record of a work found its entry taken and got one written from the record.
        rec = ("<EndNote><Cite><Author>Smith</Author><Year>2019</Year><RecNum>12</RecNum><record><rec-number>12</rec-number>"
               '<foreign-keys><key app="EN" db-id="x9">12</key></foreign-keys>'
               "<contributors><authors><author>Smith, Jane</author></authors></contributors>"
               "<titles><title>Statins lower LDL cholesterol in older adults</title></titles>"
               "<dates><year>2019</year></dates></record></Cite></EndNote>")
        group = " ADDIN ZOTERO_ITEM CSL_CITATION " + json.dumps({"citationItems": [
            {"id": 1, "uris": ["http://zotero.org/groups/7/items/J"], "itemData": {**JONES, "DOI": "https://doi.org/10.1000/jones.2020"}}]})
        bib = ' ADDIN ZOTERO_BIBL {"uncited":[]} CSL_BIBLIOGRAPHY '
        body = (p(r("Statins lower LDL cholesterol in older adults "), field(zotero(SMITH), "(Smith, 2019)"), r("."))
                + p(r("Exercise lowers blood pressure in adults "), field(zotero(JONES), "(Jones, 2020)"), r("."))
                + p(r("Statins help older adults with diabetes too "), field(" ADDIN EN.CITE " + rec, "(Smith, 2019)"), r("."))
                + p(r("Exercise helps older adults with hypertension too "), field(group, "(Jones, 2020)"), r("."))
                + p('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                    f'<w:r><w:instrText xml:space="preserve">{bib}</w:instrText></w:r>'
                    '<w:r><w:fldChar w:fldCharType="separate"/></w:r>',
                    r("Jones, A. B. (2020). Exercise and blood pressure: A randomised trial. BMJ."))
                + p(r("Smith, J. (2019). Statins lower LDL cholesterol in older adults. Heart."),
                    '<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        found, refs = cites(extract_paper(docx(tmp_path / "a.docx", body)))
        assert len(refs) == 2 and refs[1].ref_text.startswith("Smith, J.") and refs[2].ref_text.startswith("Jones, A. B.")
        assert sorted(n for n, _ in found) == [1, 1, 2, 2] and refs[2].doi == "10.1000/jones.2020"

    def test_typed_citations_beside_the_fields_and_entries_no_field_names(self, tmp_path):
        # OSF drafts xa2td, xjrqu: author-year citations typed beside Zotero's, a bibliography field holding every entry
        bib = ' ADDIN ZOTERO_BIBL {"uncited":[]} CSL_BIBLIOGRAPHY '
        body = (p(r("Exercise lowers blood pressure in adults with hypertension (Jones, 2020)."))
                + p(r("Statins lower LDL cholesterol in older adults "), field(zotero(SMITH), "(Smith, 2019)"), r("."))
                + p(r("Lee (2018) showed the same in a larger cohort of older adults."))
                + p('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                    f'<w:r><w:instrText xml:space="preserve">{bib}</w:instrText></w:r>'
                    '<w:r><w:fldChar w:fldCharType="separate"/></w:r>',
                    r("Brown, C. (2001). A study nothing in the text cites. Lancet."))
                + p(r("Jones, A. B. (2020). Exercise and blood pressure: A randomised trial. BMJ."))
                + p(r("Lee, K. (2018). Statins in a large cohort of older adults. Heart, 4, 1–9. https://doi.org/"))
                + p(r("10.1000/lee.2018"))                    # an entry run over two paragraphs
                + p(r("Smith, J. (2019). Statins lower LDL cholesterol in older adults. Heart."),
                    '<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        paper = extract_paper(docx(tmp_path / "a.docx", body))
        found, refs = cites(paper)
        assert found == [(1, "Exercise lowers blood pressure in adults with hypertension [1]."),
                         (2, "Statins lower LDL cholesterol in older adults [2]."),
                         (3, "Lee [3] showed the same in a larger cohort of older adults.")]
        assert refs[1].ref_text.startswith("Jones") and refs[2].ref_text.startswith("Smith")
        assert refs[3].doi == "10.1000/lee.2018" and refs[4].ref_text.startswith("Brown") and len(refs) == 4

    def test_mendeley_cite_content_control(self, tmp_path):
        data = {"citationItems": [{"id": "uuid-1", "itemData": JONES}]}
        tag = "MENDELEY_CITATION_v3_" + base64.b64encode(json.dumps(data).encode()).decode()
        sdt = f'<w:sdt><w:sdtPr><w:tag w:val={quoteattr(tag)}/></w:sdtPr><w:sdtContent>{r("(Jones, 2020)")}</w:sdtContent></w:sdt>'
        paper = extract_paper(docx(tmp_path / "a.docx", p(r("Exercise lowers blood pressure in adults "), sdt, r("."))))
        found, refs = cites(paper)
        assert found == [(1, "Exercise lowers blood pressure in adults [1].")]
        assert refs[1].doi == "10.1000/jones.2020"


def test_old_formats_are_refused(tmp_path):
    import pytest
    path = tmp_path / "a.doc"
    path.write_bytes(b"x")
    with pytest.raises(SystemExit, match="save the paper as .docx"):
        extract_paper(str(path))
