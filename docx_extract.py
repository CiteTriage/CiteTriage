"""
docx_extract.py — a Word .docx manuscript in the shape pdf_extract gives a PDF.

Authors have their paper as .docx: no line or page breaks to undo, and a citation manager's fields (Zotero, Mendeley,
EndNote) name the reference behind each citation. Read with the standard library: pandoc and mammoth read the fields
but drop the printed bibliography, and the printed entry is what the decision model is shown.

- With citation-manager fields: each citation becomes [n], numbered by first citation (author-year papers come out
  numbered, as from JATS), or by the printed number when the bibliography is numbered (numbers typed beside the fields
  then point at the right entry), and each reference is its printed bibliography entry, or one written from
  the field's record when the bibliography is not there, ending in the record's DOI link.
- Without: Markdown (headings, list numbers, superscript markers as [n], endnotes as the reference list) onto the
  Markdown path, as a PDF's text.

Tracked changes are read as accepted; comments, footnotes, text boxes and drawings are left out.
"""

import base64
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Optional

from citation_extract import (_AUTHOR_START, _ENTRY_YEAR, _author_year_key, _author_year_refs, _norm,
                              _split_sentences, extract_citations)
from pdf_extract import _REF_HEADINGS, ExtractedPaper, _link_dois, extract_from_markdown

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_SKIP = {_W + t for t in ("del", "moveFrom", "pPr", "rPr", "sectPr", "drawing", "pict", "object", "footnoteReference",
                          "commentReference", "delText", "delInstrText")} | \
        {"{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"}
_MARKER_SUP = re.compile(r"[\d,\-–—\s]+")
_DOI = re.compile(r"10\.\d{4,9}/\S+")


def _w(el, name):
    return el.get(_W + name)


class _Styles:
    """Paragraph styles: heading level and list numbering, through basedOn."""

    def __init__(self, root):
        self.by_id = {}
        for s in (root.iter(_W + "style") if root is not None else ()):
            name = s.find(_W + "name")
            based = s.find(_W + "basedOn")
            outline = s.find(f"{_W}pPr/{_W}outlineLvl")
            num = s.find(f"{_W}pPr/{_W}numPr")
            self.by_id[_w(s, "styleId")] = {
                "name": (_w(name, "val") or "").lower() if name is not None else "",
                "based": _w(based, "val") if based is not None else None,
                "outline": int(_w(outline, "val")) if outline is not None else None,
                "num": num}

    def _chain(self, sid):
        seen = set()
        while sid in self.by_id and sid not in seen:
            seen.add(sid)
            yield self.by_id[sid]
            sid = self.by_id[sid]["based"]

    def heading(self, sid) -> Optional[int]:
        for s in self._chain(sid):
            if s["name"] == "title":
                return 1
            m = re.fullmatch(r"heading (\d)", s["name"])
            if m:
                return int(m.group(1))
            if s["outline"] is not None and s["outline"] < 9:
                return s["outline"] + 1
        return None

    def num(self, sid):
        return next((s["num"] for s in self._chain(sid) if s["num"] is not None), None)


def _roman(n: int) -> str:
    out = ""
    for v, s in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
                 (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= v:
            out, n = out + s, n - v
    return out


def _format_number(n: int, fmt: str) -> str:
    if fmt == "lowerLetter":
        return chr(96 + (n - 1) % 26 + 1)
    if fmt == "upperLetter":
        return chr(64 + (n - 1) % 26 + 1)
    if fmt == "lowerRoman":
        return _roman(n)
    if fmt == "upperRoman":
        return _roman(n).upper()
    return str(n)


class _Numbering:
    """List labels ("1.", "[12]") as Word shows them: a counter per list, deeper levels reset by shallower ones."""

    def __init__(self, root):
        self.abstract, self.nums, self.counts = {}, {}, {}
        if root is None:
            return
        for a in root.iter(_W + "abstractNum"):
            levels = {}
            for lvl in a.iter(_W + "lvl"):
                fmt, text, start = (lvl.find(_W + k) for k in ("numFmt", "lvlText", "start"))
                levels[int(_w(lvl, "ilvl"))] = (_w(fmt, "val") if fmt is not None else "decimal",
                                                _w(text, "val") if text is not None else "",
                                                int(_w(start, "val")) if start is not None else 1)
            self.abstract[_w(a, "abstractNumId")] = levels
        for n in root.iter(_W + "num"):
            ref = n.find(_W + "abstractNumId")
            starts = {int(_w(o, "ilvl")): int(_w(o.find(_W + "startOverride"), "val"))
                      for o in n.iter(_W + "lvlOverride") if o.find(_W + "startOverride") is not None}
            self.nums[_w(n, "numId")] = (_w(ref, "val") if ref is not None else None, starts)

    def label(self, num_id: str, ilvl: int) -> str:
        abstract_id, starts = self.nums.get(num_id, (None, {}))
        levels = self.abstract.get(abstract_id, {})
        if ilvl not in levels or levels[ilvl][0] in ("bullet", "none"):
            return ""
        key = num_id if starts else abstract_id   # lists sharing a definition continue its count unless restarted
        counts = self.counts.setdefault(key, {})
        for deeper in [k for k in counts if k > ilvl]:
            del counts[deeper]
        counts[ilvl] = counts[ilvl] + 1 if ilvl in counts else starts.get(ilvl, levels[ilvl][2])
        return re.sub(r"%(\d)", lambda m: _format_number(counts.get(int(m.group(1)) - 1, 1),
                                                         levels.get(int(m.group(1)) - 1, ("decimal",))[0]),
                      levels[ilvl][1])


# --- citation-manager records ---------------------------------------------------------------------------------------

def _csl_items(instr: str) -> list:
    """Zotero ("ADDIN ZOTERO_ITEM CSL_CITATION {...}") and Mendeley Desktop ("ADDIN CSL_CITATION {...}")."""
    data, _ = json.JSONDecoder().raw_decode(instr[instr.index("{"):])
    return _citation_items(data)


def _citation_items(data: dict) -> list:
    items = []
    for c in data.get("citationItems", []):
        item = dict(c.get("itemData") or {})
        uris = c.get("uris") or c.get("uri") or []
        item["_key"] = (uris[0] if uris else None) or (item.get("DOI") or "").lower() or \
            (item.get("title") or "").lower() or str(c.get("id"))
        items.append(item)
    return items


def _endnote_items(text: str) -> list:
    """EndNote ("ADDIN EN.CITE <EndNote><Cite>...<record>"), the XML in the field's text or its base64 data.
    Real files carry it in both (49 OSF drafts, 2026-11-12): each <EndNote> is read on its own, a record once."""
    cites = [c for m in re.finditer(r"<EndNote>.*?</EndNote>", text, re.S) for c in ET.fromstring(m.group(0)).iter("Cite")]
    items, seen = [], set()
    for cite in cites:
        rec = cite.find("record")
        if rec is None:
            continue
        get = lambda path: " ".join("".join(e.itertext()).split()) if (e := rec.find(path)) is not None else ""
        key = rec.find("foreign-keys/key")
        item = {"title": get("titles/title"), "container-title": get("titles/secondary-title") or get("periodical/full-title"),
                "volume": get("volume"), "issue": get("number"), "page": get("pages"),
                "author": [{"family": "".join(a.itertext()).split(",")[0].strip()}
                           for a in rec.iterfind("contributors/authors/author")],
                "issued": {"date-parts": [[get("dates/year")]]}}
        doi = _DOI.search(get("electronic-resource-num"))
        if doi:
            item["DOI"] = doi.group(0)
        item["_key"] = f"en:{key.get('db-id') if key is not None else ''}:{get('rec-number')}"
        if item["_key"] not in seen:
            seen.add(item["_key"])
            items.append(item)
    return items


def _field_data(text: str) -> str:
    """An EN.CITE.DATA field's base64 payload as text."""
    text = "".join(text.split())
    raw = base64.b64decode(text + "=" * (-len(text) % 4))
    for enc in ("utf-8", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return ""


def _field_kind(instr: str) -> str:
    s = instr.strip()
    if "CSL_BIBLIOGRAPHY" in s or "ZOTERO_BIBL" in s or "EN.REFLIST" in s:
        return "bib"
    if "ZOTERO_ITEM" in s or "CSL_CITATION" in s or "EN.CITE" in s:
        return "cite"
    return "other"


def _year(item: dict) -> str:
    issued = item.get("issued") or {}
    return str((issued.get("date-parts") or [[""]])[0][0] or issued.get("raw") or issued.get("literal") or "")[:4]


def _surname(item: dict) -> str:
    """The first author's surname, as citation_extract compares names (" van steensel ")."""
    first = (item.get("author") or [{}])[0]
    return _norm(first.get("family") or first.get("literal") or "")


def _doi(item: dict) -> str:
    """The record's DOI; some records hold it as a link ("https://doi.org/10.1002/wps.20844")."""
    m = _DOI.search(item.get("DOI") or "")
    return m.group(0) if m else ""


def _same_work(item: dict, works: dict) -> Optional[str]:
    """The key of an earlier record (works: key -> record) of the same work: the same DOI, or the same title (4+ words),
    year and first author and no other DOI. One work under two keys: cited with two managers (EndNote and Zotero), or
    from two Zotero libraries (OSF draft xa2td, 2026-11-26)."""
    doi, title, author = _doi(item).lower(), _words(item.get("title") or ""), (_year(item), _surname(item))
    if doi and (same := next((k for k, w in works.items() if _doi(w).lower() == doi), None)):
        return same
    if len(title.split()) < 4 or not author[1].strip():
        return None
    return next((k for k, w in works.items() if _words(w.get("title") or "") == title and (_year(w), _surname(w)) == author
                 and not (doi and _doi(w))), None)


def _composed_entry(item: dict) -> str:
    """A reference entry from a record, for a reference the document's bibliography does not print."""
    names = [" ".join(filter(None, [a.get("family") or a.get("literal"),
                                    "".join(w[0] for w in (a.get("given") or "").replace("-", " ").split())]))
             for a in item.get("author", [])]
    authors = ", ".join(names[:6]) + (", et al" if len(names) > 6 else "")
    year = _year(item)
    where = item.get("container-title") or item.get("publisher") or ""
    tail = year + (f";{item['volume']}" if item.get("volume") else "") + \
        (f"({item['issue']})" if item.get("issue") else "") + (f":{item['page']}" if item.get("page") else "")
    return ". ".join(p.strip(". ") for p in (authors, item.get("title") or "", where, tail) if p and p.strip(". ")) + "."


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# --- the document walk ----------------------------------------------------------------------------------------------

class _Reader:
    def __init__(self, z: zipfile.ZipFile):
        def part(name):
            try:
                return ET.fromstring(z.read(name))
            except KeyError:
                return None
        rels = part("word/_rels/document.xml.rels")
        self.links = {r.get("Id"): r.get("Target") for r in rels.iter(_REL + "Relationship")} if rels is not None else {}
        self.styles = _Styles(part("word/styles.xml"))
        self.numbering = _Numbering(part("word/numbering.xml"))
        self.endnotes = part("word/endnotes.xml")
        # parts: text, a citation field's items (a list), or ("mark", "12") / ("note", "3") for a superscript number or an
        # endnote mark: markers without fields, plain text and nothing beside them
        self.paras = []        # {"parts": [...], "heading": int | None, "bib": bool, "label": str}
        self.cur = None
        self.fields = []       # open complex fields: {"instr", "data", "phase", "kind"}
        self.bib_sdt = 0
        self.in_cell = 0
        self.endnote_order = {}
        self.has_fields = False
        self.document = part("word/document.xml")

    # text out
    def _hidden(self) -> bool:
        return any(f["phase"] == "instr" or (f["kind"] == "cite" and f["phase"] == "result") for f in self.fields)

    def _in_bib(self) -> bool:
        return self.bib_sdt > 0 or any(f["kind"] == "bib" and f["phase"] == "result" for f in self.fields)

    def emit(self, text):
        if self.cur is None:
            return
        if not self._hidden():
            self.cur["parts"].append(text)
        elif not any(f["phase"] == "instr" for f in self.fields):   # a citation's shown text, for the plain read
            f = next(f for f in reversed(self.fields) if f["kind"] == "cite")
            if f.get("part") is not None:
                f["part"].shown.append(text)

    def cite(self, items):
        if self.cur is not None and items:
            self.has_fields = True
            part = _Cite(items)
            self.cur["parts"].append(part)
            return part

    # paragraphs
    def begin_para(self, p):
        if self.in_cell:
            return
        ppr = p.find(_W + "pPr") if p is not None else None
        style = ppr.find(_W + "pStyle") if ppr is not None else None
        sid = _w(style, "val") if style is not None else None
        num = ppr.find(_W + "numPr") if ppr is not None else None
        if num is None:
            num = self.styles.num(sid)
        label = ""
        if num is not None:
            nid, lvl = num.find(_W + "numId"), num.find(_W + "ilvl")
            if nid is not None and _w(nid, "val") != "0":
                label = self.numbering.label(_w(nid, "val"), int(_w(lvl, "val")) if lvl is not None else 0)
        self.cur = {"parts": [], "heading": self.styles.heading(sid), "bib": self._in_bib(), "label": label}

    def end_para(self):
        if self.in_cell:
            self.emit(" ")
            return
        if self.cur is not None:
            self.cur["bib"] = self.cur["bib"] or self._in_bib()
            self.paras.append(self.cur)
        self.cur = None

    # fields
    def field_begin(self, fld_char):
        data = fld_char.find(_W + "fldData")
        self.fields.append({"instr": "", "data": _field_data(data.text or "") if data is not None else "",
                            "phase": "instr", "kind": None})

    def field_separate(self):
        if self.fields and self.fields[-1]["phase"] == "instr":
            f = self.fields[-1]
            f["kind"] = _field_kind(f["instr"])
            f["phase"] = "result"
            if f["kind"] == "cite":
                self._field_cite(f)
            elif f["kind"] == "bib" and self.cur is not None:
                self.cur["bib"] = True

    def field_end(self):
        if not self.fields:
            return
        f = self.fields.pop()
        if f["phase"] == "instr":            # no result part: an inner field (EN.CITE.DATA) or a citation with none shown
            if self.fields and self.fields[-1]["phase"] == "instr":
                self.fields[-1]["instr"] += f["instr"]
                self.fields[-1]["data"] += f["data"]
            elif _field_kind(f["instr"]) == "cite":
                f["kind"] = "cite"
                self._field_cite(f)
        elif f["kind"] == "other" and (doi := re.search(r'HYPERLINK\s+"(https?://(?:dx\.)?doi\.org/10\.[^"]+)"', f["instr"])):
            self.emit(f" <{doi.group(1)}>")

    def _field_cite(self, f):
        try:
            items = _endnote_items(f["instr"] + f["data"]) if "EN.CITE" in f["instr"] else _csl_items(f["instr"])
        except (ValueError, ET.ParseError):
            items = []
        self.fields.remove(f)                # the token goes where the citation's text was
        f["part"] = self.cite(items)
        self.fields.append(f)

    # the walk
    def walk(self, el):
        for child in el:
            tag = child.tag
            if tag in _SKIP:
                continue
            if tag == _W + "p":
                self.begin_para(child)
                self.walk(child)
                self.end_para()
            elif tag == _W + "tbl":
                for row in child.iter(_W + "tr"):
                    self.begin_para(None)
                    self.in_cell += 1
                    for cell in row.iterfind(_W + "tc"):
                        self.walk(cell)
                        self.emit("| ")
                    self.in_cell -= 1
                    self.end_para()
            elif tag == _W + "r":
                self.run(child)
            elif tag == _W + "fldSimple":
                self.fields.append({"instr": _w(child, "instr") or "", "data": "", "phase": "instr", "kind": None})
                self.field_separate()
                self.walk(child)
                self.field_end()
            elif tag == _W + "hyperlink":
                start = len(self.cur["parts"]) if self.cur else 0
                self.walk(child)
                url = self.links.get(child.get(_R_ID), "")
                if self.cur and re.search(r"doi\.org/10\.", url):
                    shown = "".join(p if isinstance(p, str) else p[1] for p in self.cur["parts"][start:] if not isinstance(p, list))
                    if url.split("doi.org/")[1].lower() not in shown.lower():
                        self.emit(f" <{url}>")
            elif tag == _W + "sdt":
                tag_el = child.find(f"{_W}sdtPr/{_W}tag")
                val = _w(tag_el, "val") or "" if tag_el is not None else ""
                content = child.find(_W + "sdtContent")
                if val.startswith("MENDELEY_CITATION_v3_"):
                    try:
                        self.cite(_citation_items(json.loads(_field_data(val[len("MENDELEY_CITATION_v3_"):]))))
                    except ValueError:
                        pass
                elif content is not None:
                    bib = val.startswith("MENDELEY_BIBLIOGRAPHY")
                    self.bib_sdt += bib
                    self.walk(content)
                    self.bib_sdt -= bib
            else:                            # ins, moveTo, smartTag, customXml, sdtContent, ...
                self.walk(child)

    def run(self, r):
        rpr = r.find(_W + "rPr")
        va = rpr.find(_W + "vertAlign") if rpr is not None else None
        sup = va is not None and _w(va, "val") == "superscript"
        for c in r:
            tag = c.tag
            if tag == _W + "t":
                text = c.text or ""
                self.emit(("mark", text) if sup and _MARKER_SUP.fullmatch(text) and text.strip() else text)
            elif tag == _W + "instrText":
                if self.fields and self.fields[-1]["phase"] == "instr":
                    self.fields[-1]["instr"] += c.text or ""
            elif tag == _W + "fldChar":
                kind = _w(c, "fldCharType")
                if kind == "begin":
                    self.field_begin(c)
                elif kind == "separate":
                    self.field_separate()
                elif kind == "end":
                    self.field_end()
            elif tag in (_W + "tab", _W + "br", _W + "cr", _W + "ptab"):
                self.emit(" ")
            elif tag == _W + "noBreakHyphen":
                self.emit("-")
            elif tag == _W + "endnoteReference":
                n = self.endnote_order.setdefault(_w(c, "id"), len(self.endnote_order) + 1)
                self.emit(("note", str(n)))

    def endnote_texts(self) -> dict:
        """Endnote id -> its text, as a reference entry."""
        out = {}
        if self.endnotes is None:
            return out
        for note in self.endnotes.iter(_W + "endnote"):
            if note.get(_W + "type") in ("separator", "continuationSeparator", "continuationNotice"):
                continue
            saved = (self.paras, self.cur)
            self.paras, self.cur = [], None
            self.walk(note)
            out[_w(note, "id")] = " ".join(_text(p) for p in self.paras)
            self.paras, self.cur = saved
        return out


class _Cite(list):
    """A citation field's items; shown: what Word displayed for it, read as typed text on the plain path."""
    def __init__(self, items):
        super().__init__(items)
        self.shown = []


def _text(para: dict, numbers: Optional[dict] = None) -> str:
    """numbers: the fields' items' numbers (with fields), None without."""
    parts = []
    for p in para["parts"]:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, tuple):
            parts.append(f"[{p[1].strip()}]" if numbers is None else p[1] if p[0] == "mark" else "")
        elif numbers is None:
            parts.append(_text({"parts": p.shown}))
        else:
            ns = sorted({numbers[i["_key"]] for i in p if i["_key"] in numbers})
            parts.append(f"[{', '.join(map(str, ns))}]" if ns else "")
    return " ".join("".join(parts).split())


def _block(para: dict, numbers: Optional[dict] = None, text: Optional[str] = None) -> str:
    """A paragraph as a Markdown block: its heading mark and list label, then its text (_text, unless given)."""
    return (("#" * min(para["heading"] + 1, 6) + " ") if para["heading"] else "") + \
        (para["label"] + " " if para["label"] else "") + (_text(para, numbers) if text is None else text)


_BIB_HEADING = re.compile(r"(?i)(references?|bibliography|literature cited|works cited)\W*")
# A reference while the text is put together: one private-use character each, neither letter nor digit to the
# author-year reading; numbered by first citation at the end
_TOKEN = 0xE000
_TOKENS = r"[\ue000-\uf8ff]"
_GROUP = re.compile(rf"\[({_TOKENS}(?:, {_TOKENS})*)\]")
_TYPED_GROUP = re.compile(rf"\(\s*(\[[\ue000-\uf8ff, ]+\](?:\s*[;,]\s*\[[\ue000-\uf8ff, ]+\])*)\s*\)")


def _typed_citations(text: str, index: list, tokens: list) -> str:
    """Author-year citations typed beside the fields ("(Smith et al., 2019; Lee, 2020)", "Smith (2019) showed"): each
    becomes its reference's token in brackets ("Smith [n] showed"), found sentence by sentence as citation_extract finds
    them in a paper with an author-year list (_author_year_refs); a parenthesis holding only citations becomes one group,
    as a field's is."""
    out, at = [], 0
    for sentence in _split_sentences(text):
        start = text.find(sentence, at)
        if start < 0:
            continue
        marks = []                                  # (marker, positions): "Smith, 2015a, b" is one marker for two
        for n, marker in _author_year_refs(sentence, index):
            if marks and marks[-1][0] == marker:
                marks[-1][1].append(n)
            else:
                marks.append((marker, [n]))
        new, cur = sentence, 0
        for marker, ns in marks:
            i, cut = new.find(marker, cur), marker.find("(")
            if i >= 0:
                if cut > 0:                         # "Lee (2018) showed": the names stay, as the sentence's subject
                    i, marker = i + cut, marker[cut:]
                group = "[" + ", ".join(tokens[n - 1] for n in ns) + "]"
                new, cur = new[:i] + group + new[i + len(marker):], i + len(group)
        out.append(text[at:start] + new)
        at = start + len(sentence)
    text = "".join(out) + text[at:]
    return _TYPED_GROUP.sub(lambda m: "[" + ", ".join(re.findall(_TOKENS, m.group(1))) + "]", text)


def _with_fields(reader: _Reader) -> ExtractedPaper:
    """Body with [n] from the fields, numbered by first citation; references from the printed bibliography."""
    records = {}
    for para in reader.paras:
        for p in para["parts"]:
            if isinstance(p, list):
                for item in p:
                    records.setdefault(item["_key"], item)
    printed = [(m[1], m[2]) if (m := re.match(r"\s*\[?(\d{1,4})[\].)]?\s+(.*)", t)) else (None, t) for t in
               (_text(p, {}) for p in reader.paras if p["bib"]) if t and not _BIB_HEADING.fullmatch(t)]
    if any(n for n, _ in printed):   # numbered: a paragraph without a number continues the entry before ("(Finnish" / "version)")
        joined = []
        for n, e in printed:
            if n is None and joined:
                joined[-1] = (joined[-1][0], joined[-1][1] + " " + e)
            else:
                joined.append((n, e))
        printed = joined
    entries = [e for _, e in printed]
    numbered = {int(n): i for i, (n, _) in enumerate(printed) if n}   # a numbered style prints in first-citation order
    if not numbered:   # a paragraph with neither an author nor a year goes on the entry before ("Equation Modeling, 4(3)")
        joined = []
        for e in entries:
            if joined and not _AUTHOR_START.match(e) and not _ENTRY_YEAR.search(e):
                joined[-1] += ("" if joined[-1].endswith("/") else " ") + e
            else:
                joined.append(e)
        entries = joined
    keys = [_author_year_key(e) for e in entries]
    unused = list(range(len(entries)))
    works, alias, text_of = {}, {}, {}            # work key -> record, record key -> work key, work -> (entry, DOI)
    entry_of = {}                                 # work key -> index of its printed entry
    for key, item in records.items():             # first-citation order
        doi = _doi(item)
        title = _words(item.get("title") or "").split()
        title = " ".join(title[:10]) if len(title) >= 4 else ""   # a short title ("Nature", "Sepsis") fits many entries
        surname = _surname(item)
        hit = next((i for i in unused if doi and doi.lower() in entries[i].lower()), None)
        if hit is None:   # the title can stand inside another entry's ("... Alternative to <title> Relapse"): its author first
            fits = [i for i in unused if title and title in _words(entries[i])]
            hit = next((i for i in fits if keys[i] and keys[i].surname == surname), fits[0] if fits else None)
        if hit is None and (same := _same_work(item, works)):   # its entry went to the work's other record
            alias[key] = same
            continue
        works[key], alias[key] = item, key
        n = len(works)
        if hit is None and surname.strip():   # the one entry left with the first author's surname and the year
            fits = [i for i in unused if keys[i] and keys[i].surname == surname and keys[i].year == _year(item)]
            hit = fits[0] if len(fits) == 1 else None
        if hit is None and numbered.get(n) in unused:   # by position last: a draft's list need not be in field order
            hit = numbered[n]
        if hit is not None:
            unused.remove(hit)
            entry_of[key] = hit
        text_of[key] = (entries[hit] if hit is not None else _composed_entry(item), doi)
    # Entries no field names stay in the list: cited by typed text (below) or by nothing
    units = list(works) + [f"printed:{i}" for i in unused]
    text_of.update({f"printed:{i}": (entries[i], "") for i in unused})
    tokens = [chr(_TOKEN + j) for j in range(len(units))]
    unit_token = dict(zip(units, tokens))
    token_of = {key: unit_token[work] for key, work in alias.items()}
    index = [_author_year_key(text_of[u][0]) for u in units] if entries and not numbered else None
    texts = [_typed_citations(_text(p, token_of), index, tokens) if index and not p["bib"] else _text(p, token_of)
             for p in reader.paras]
    numbers = {}                                  # token -> number, by first citation; entries nothing cites last
    if numbered:   # a numbered list keeps its printed numbers: citations typed as numbers beside the fields ("(9, 10)")
        printed_n = {i: int(n) for i, (n, _) in enumerate(printed) if n}   # name them; first citation is not that order
        for u, t in zip(units, tokens):                                      # when the typed ones come first (a draft)
            i = int(u.split(":")[1]) if u.startswith("printed:") else entry_of.get(u)
            if i in printed_n:
                numbers[t] = printed_n[i]
    for t in re.findall(_TOKENS, "".join(texts)) + tokens:   # records with no printed entry: after the list
        if t not in numbers:
            numbers[t] = max(numbers.values(), default=0) + 1
    refs = []
    for t, n in sorted(numbers.items(), key=lambda x: x[1]):
        entry, doi = text_of[units[ord(t) - _TOKEN]]
        line = _link_dois(f"{n}. {entry}")
        if doi and "doi.org/" not in line:
            line += f" <https://doi.org/{doi}>"
        refs.append(line)
    number = lambda m: "[" + ", ".join(map(str, sorted({numbers[t] for t in m.group(1).split(", ")}))) + "]"
    paras = reader.paras
    blocks = [_block(p, text=_GROUP.sub(number, texts[i])) for i, p in enumerate(paras)
              if not p["bib"] and not (       # nor the bibliography's heading
                  i + 1 < len(paras) and paras[i + 1]["bib"] and _BIB_HEADING.fullmatch(_text(p, {})))]
    return ExtractedPaper(body="\n\n".join(b for b in blocks if b.strip()), references_raw="\n".join(refs),
                          page_count=0, split_method="docx_fields")


# A section after the reference list: no entry starts this way (an entry starts with its authors).
_AFTER_REFS = re.compile(r"(?:appendix|appendices|supplementa(?:ry|l) (?:materials?|information|tables?|figures?))\b"
                         r"|(?:table|figure|fig\.)\s*[A-Z]?\d+(?:\s*$|\s*[.:|])", re.I)


def _without_fields(reader: _Reader) -> ExtractedPaper:
    """Markdown, read as a PDF's text is; endnotes (when the citations are Word's own endnotes) as the references."""
    paras = reader.paras
    # A draft's tables and figure legends often follow the reference list under their own heading ("Figures and
    # tables"). Read as part of the list, table notes "[1] Differs between clusters by construction." replaced entries
    # 1 and 2 and Table 1 ran on as the last entry (Mikko's draft, 2026-11-12). The list ends at the next heading of its
    # level; what follows is left out, as it was before (moved into the body, the table notes' markers became citations).
    # Often neither the list's heading nor the next section's is a Word heading (49 OSF drafts, 2026-11-12: "Appendices",
    # "Appendix A", "Table A1" as plain paragraphs ran on into the last entry in 5): such a start ends it too.
    refs = next((i for i, p in enumerate(paras) if _REF_HEADINGS.match(_text(p))), None)   # a supplement may have its own
    if refs is not None:
        level = paras[refs]["heading"]
        end = next((i for i in range(refs + 1, len(paras))
                    if level and paras[i]["heading"] and paras[i]["heading"] <= level
                    or _AFTER_REFS.match(_text(paras[i]))), None)
        paras = paras[:end]
    blocks = [_block(p) for p in paras]
    if reader.endnote_order:
        notes = reader.endnote_texts()
        blocks.append("## References")
        blocks += [f"{n}. {notes.get(i, '')}" for i, n in sorted(reader.endnote_order.items(), key=lambda kv: kv[1])]
    return extract_from_markdown(_link_dois("\n\n".join(b for b in blocks if b.strip())), 0)


def extract_from_docx(path) -> ExtractedPaper:
    with zipfile.ZipFile(path) as z:
        reader = _Reader(z)
        body = reader.document.find(_W + "body")
        reader.walk(body)
    if not reader.has_fields:
        return _without_fields(reader)
    fields = _with_fields(reader)
    if any(p["bib"] for p in reader.paras):
        return fields
    # Fields but no bibliography field: a few citations inserted with a manager, the rest and the list typed (49 OSF
    # drafts, 2026-11-12: 2 of 34 Mendeley Desktop fields, 16 of 113 Mendeley Cite citations). The plain read sees the
    # typed ones and the fields' shown text; it finds no list when there is none (Mendeley Cite prints none).
    plain = _without_fields(reader)
    def count(paper):   # citations to an entry in the list: a heading with no list under it counts none
        cites, refs = extract_citations(paper.body, paper.references_raw)
        return sum(c.ref_number in refs for c in cites)
    return plain if count(plain) > count(fields) else fields
