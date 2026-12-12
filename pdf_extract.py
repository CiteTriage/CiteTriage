"""
pdf_extract.py — Phase 1's input: a paper (PDF path or URL, .docx, Markdown, JATS XML, PMCID or DOI) as its body text
and its reference list as printed (ExtractedPaper), for citation_extract.

PDFs go through pymupdf4llm's Markdown (page headers and footers cut by margin, superscripts as [n]), with the vector
drawings removed first and the blocks a column or page break cut mid-sentence joined from the layout.
"""

import bisect
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import pymupdf4llm
import requests

from citation_extract import (_AUTHOR_START, _ENTRY_YEAR, _ORG_START, _author_year_key, _author_year_refs,
                              _unnumbered_entries)

# Matches a single markdown link: [display text](url)
# Allows one level of balanced parentheses inside the URL so DOIs like
# 10.1016/S2213-2600(23)00370-3 are not truncated at the inner ")".
_MD_LINK = re.compile(r"\[([^\]]*)\]\(([^()]*(?:\([^()]*\)[^()]*)*)\)")


@dataclass
class ExtractedPaper:
    body: str            # Paper text up to the references section
    references_raw: str  # Raw text of the references/bibliography section
    page_count: int
    split_method: str    # "heading" | "bracket_list" | "pnas_numbered_list" | "numbered_list_early" | "author_year_list"
    #                      | "none" (Markdown path); "jats"; "docx_fields" (docx_extract)
    doi: Optional[str] = None   # the paper's own DOI, when the input shows it (a reference matched to it is not one)
    year: Optional[int] = None  # the paper's year, when the input shows it (JATS pub-date)


_DOI_IN_TEXT = re.compile(r'10\.\d{4,9}/[^\s"<>\]]+')


def _clean_doi(doi: str) -> str:
    doi = doi.replace("​", "").rstrip(".,;:)")
    return re.sub(r"(?i)(?<=\d)doi$", "", doi).lower()   # "10.3389/fpsyt.2023.1291670DOI": a label run into it


def _own_doi(doc) -> Optional[str]:
    """The paper's DOI from its PDF: of the DOIs on the first page, the one on most pages (journals print it in every
    page's header or footer, which the Markdown drops); a tie goes to the first. None if the first page shows none."""
    pages = [[_clean_doi(d) for d in _DOI_IN_TEXT.findall(page.get_text().replace("​", ""))] for page in doc]
    if not pages or not pages[0]:
        return None
    return max(dict.fromkeys(pages[0]), key=lambda d: sum(d in p for p in pages))


# Match references heading in various markdown forms:
#   ## References
#   **REFERENCES**
#   REFERENCES  (plain)
#    REFERENCES, **References:**, References and Notes (Science); with emphasis or a section number around it
#    ("**_References_**", "# 6. References", "**6.** **References**", "**References.**": 25 of 114 bioRxiv 10k test
#    papers with no list found). "Reference", "Reference List" (group "one": an eLife paper, 10 bioRxiv manuscripts)
#    count only where an entry follows: as bold text "**Reference**" is also a table column.
_REF_HEADINGS = re.compile(
    r"^[ \t]*(?:#{1,6}\s*)?(?:[*_]{0,3}(?:\d{1,2}|[IVX]{1,4})\.?[*_]{0,3}[ \t]+)?[*_]{0,3}"
    r"(?:references(?: and notes| cited)?|(?P<one>reference(?: list)?)|bibliography|works cited|literature cited)"
    r"[.:]?[:*_]{0,4}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
# Entry 1 right after a heading: "1. Gottlieb", "[1] Smith", "**1.** Doe", "1   Yin Y", "1) Kivimäki M"
# (with ")" a name must follow: a table's "References" column holds "1) RT-PCR (i)")
_FIRST_ENTRY = re.compile(r"\s*[*\[]*1(?:[*\].]*\s|\)\s+[A-Z][a-z])")
# "## Methods", "**Methods**", or merged with the first subheading: "###### Methods Contributing studies"
_METHODS_HEADING = re.compile(r"^(?:[#* \t]*(?:online )?(?:materials? and )?methods[*:\s]*$"
                              r"|#{1,6}[ \t]*(?:online )?(?:materials? and )?methods\b)",
                              re.IGNORECASE | re.MULTILINE)


def _clean_markdown_links(text: str) -> str:
    """
    Collapse fragmented markdown links that share the same URL.

    PDFs often split long URLs across lines, producing multiple
    [fragment](same_url) entries. Merge them into: combined_text <url>
    Single-occurrence links become: display_text <url>
    """
    # Find all links and group their spans by URL
    url_spans = defaultdict(list)  # url -> list of (start, end, display)
    for m in _MD_LINK.finditer(text):
        url_spans[m.group(2)].append((m.start(), m.end(), m.group(1)))

    # Build replacement map: replace ALL spans for a URL with a single clean string
    # placed at the position of the first occurrence; blank out subsequent ones
    replacements = {}  # start -> (end, replacement_text)
    for url, spans in url_spans.items():
        spans.sort()  # sort by position
        combined_display = "".join(s[2] for s in spans)
        clean = f"{combined_display} <{url}>"
        replacements[spans[0][0]] = (spans[0][1], clean)
        for start, end, _ in spans[1:]:
            replacements[start] = (end, "")  # blank out duplicates

    # Reconstruct text with replacements applied
    result = []
    pos = 0
    for start in sorted(replacements):
        if start < pos:
            continue  # already consumed
        result.append(text[pos:start])
        end, replacement = replacements[start]
        result.append(replacement)
        pos = end
    result.append(text[pos:])
    text = "".join(result)

    # Second pass: remove any leftover [display](url) where <url> already appears
    # (handles display text with nested brackets that the first regex missed)
    already_emitted = set(re.findall(r"<(https?://[^>]+)>", text))
    def _strip_known_link(m):
        return m.group(1) if m.group(2) in already_emitted else m.group(0)

    # Looser pattern: [anything up to last ] before (url)](url). The runs exclude "[" too: with
    # "[^\]]*" an unclosed "[" scanned to the next "]" from every "[" (290 s on a 1.1 MB paper).
    text = re.sub(
        r"\[([^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*)\]\((https?://[^)]+)\)",
        _strip_known_link,
        text,
    )
    return text


# A line number: "397 ", "## 602 ", and as some fonts print them "209\" ", "365* ", "288% ", "**204** ".
_LINE_NUMBER = re.compile(r"^[ \t]*(#{1,6} )?(?:\*\*(\d{1,4})\*\*|(\d{1,4})[*\"%]?) (?=(\S))", re.MULTILINE)


def _strip_line_numbers(text: str) -> str:
    """Drop the line numbers of a line-numbered manuscript ("397 1. Bao L, …", "655 casein in…",
    " 603 Allen, J.D.", "## 602 References", "817* References"): when the numbers at line starts mostly count up, over
    at least 80 lines, and at least 20 of the lines they number start mid-sentence (lowercase). Not a share of all lines:
    tables, figure text and code are unnumbered lines (24 bioRxiv manuscripts lost their reference list to the old 40%
    rule). The lowercase starts tell line numbers from a numbered list ("1 Coleman M", table rows "1 stream 1.0")."""
    ms = list(_LINE_NUMBER.finditer(text))
    nums = [int(m.group(2) or m.group(3)) for m in ms]
    steps = [k for k in range(1, len(nums)) if nums[k] > nums[k - 1]]
    if (len(steps) < 0.8 * len(nums) or sum(min(nums[k] - nums[k - 1], 10) for k in steps) < 80
            or sum(ms[k].group(4).islower() for k in steps) < 20):
        return text
    # an empty line's number alone ("652" between "Reference List" and the first entry) goes too
    return re.sub(r"^[ \t]*(?:\*\*\d{1,4}\*\*|\d{1,4}[*\"%]?)[ \t]*$", "", _LINE_NUMBER.sub(r"\1", text), flags=re.MULTILINE)


def _split_body_refs(text: str) -> tuple:
    """Split full markdown text into (body, references_raw, split_method)."""
    text = _strip_line_numbers(_clean_markdown_links(text))
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)   # a glyph the PDF font maps to BEL sat after each entry number
    # "References" can also be a table column header: take the first heading that entry 1 or an author-year entry
    # follows ("Abe, T., …"; a table's column holds "Tsai et al., 1991"). The first, not a numbered one before an
    # author-year one: a supplement's "[1]"-numbered list after the main author-year list is not the list.
    entry_after = lambda h: _FIRST_ENTRY.match(text, h.end()) or \
        _AUTHOR_START.match(re.sub(r"^[\s#*_]+", "", text[h.end():h.end() + 300]))
    headings = [h for h in _REF_HEADINGS.finditer(text) if not h.group("one") or entry_after(h)]
    if headings:
        first = next((h for h in headings if entry_after(h)), headings[0])
        start = first.start()
        # Nature: refs 1–N, Methods, then a second "References" for the Methods' refs. Keep the
        # Methods in the body, as for numbered_list_early. (A heading repeated on each page of
        # the list has no Methods between.)
        later = [h for h in headings if h.start() > start]
        nature = later and _METHODS_HEADING.search(text, start, later[0].start())
        body = text if nature else text[:start]
        return body.strip(), text[start:].strip(), "heading"

    # LaTeX/RevTeX lists "[1] M. K. Jenkins…" under a heading the text lost or garbled ("R´ef´erences"), or none:
    # [1], [2], [3] each starting a line, a capital after. Body markers "[1]" do not run 1, 2, 3 at line starts. The
    # first such run after the first tenth (affiliations "[1] Department of…"); a supplement's own list after it is
    # left to parse_reference_list, which skips a second list starting at 1.
    run = re.compile(r"\n\**\[1\] [A-Z].{0,600}?\n\**\[2\] [A-Z].{0,600}?\n\**\[3\] [A-Z]", re.S)
    m = run.search(text, len(text) // 10)
    if m:
        return text[:m.start()].strip(), text[m.start():].strip(), "bracket_list"

    # Fallback: papers list refs as "1. Author..." with no "References" heading.
    # Try the last 40% first (avoids false positives from numbered lists in body),
    # then widen to last 70% for papers like Nature where refs appear earlier
    # (body + refs 1-N + methods + refs N+1-end, refs starting at ~33–37% of doc).
    # Entries are "1. Author…", or "1 Coleman M, …" (Nature Publishing Group: no period, so the
    # surname + initials shape is required).
    # Entry 1 must be that strict shape; entry 2 only needs a capital word (it may be a corporate author:
    # "2 World Health Organization."). Bold numbers ("**1 Anderson RM") are allowed.
    entry = r'\n\**{}(?:\. [^\d\n]| [A-Z][^\s,]+ [A-Z]{{1,3}}\b)'
    entry2 = r'\n\**2(?:\. [^\d\n]| [A-Z])'
    for cutoff_frac in (0.6, 0.3):
        cutoff = int(len(text) * cutoff_frac)
        for m1 in re.finditer(entry.format(1), text[cutoff:]):
            abs_pos = cutoff + m1.start()
            if not re.search(entry2, text[abs_pos: abs_pos + 600]):
                continue
            if cutoff_frac == 0.6:
                # Refs at end — body is everything before them.
                return text[:abs_pos].strip(), text[abs_pos:].strip(), "pnas_numbered_list"
            else:
                # Refs in middle of doc (Nature-style: body → refs → methods → refs → ext data).
                # Use full text as body so methods/ext-data citations are captured;
                # references_raw still starts at ref 1 so parse_reference_list finds all entries.
                return text.strip(), text[abs_pos:].strip(), "numbered_list_early"

    start = _author_year_list(text)
    if start is not None:
        return text[:start].strip(), text[start:].strip(), "author_year_list"
    return text.strip(), "", "none"


# An entry-shaped line at least this far into the text starts a candidate author-year list; the text before it must
# cite at least AY_LIST_MIN of the candidate's entries, and at least half of them.
AY_LIST_FROM = 0.3
AY_LIST_MIN = 5
_LINE_START = re.compile(r"^[ \t#*_]*", re.MULTILINE)


def _author_year_list(text: str) -> Optional[int]:
    """Where an author-year reference list with no heading the text kept starts (after a page break, the
    acknowledgements or the figure legends: bioRxiv 034462v1, 170571v1), or None. A candidate is a line shaped like an
    entry ("Bacher JM, Bull JJ, …", "Haug, K. et al., 2013.": an author or an organisation, a year within 300
    characters), 30% of the text or more in. Its tail is read by _unnumbered_entries and the text before it by
    _author_year_refs: it is taken when that text cites AY_LIST_MIN of the tail's entries and half of them. Body text
    and figure legends are not cited by the paper: on bioRxiv 10k test the bodies of 785 papers with a list read cite at
    most 3 of any tail of theirs, the 27 lists with no heading 7 to 303. The most entries cited wins.

    Not every line is tried (a list's entries are all candidates): only those with no line starting with an author
    ("Smith, J.", "Smith JA,") in the 400 characters before; then from the best one on, the lines after it while as
    many are cited, the later on a tie (a body line "Zeng et al., 2014). However, …" before the list cites as many,
    and may be the one tried). The list starts at the line before the candidate (a lost heading, a page break), which
    _unnumbered_entries skips as the heading."""
    cands, author_at = [], -10 ** 9   # (line start, tried); where the last line starting with an author starts
    for m in _LINE_START.finditer(text, int(len(text) * AY_LIST_FROM)):
        p = m.end()
        line = text[p:p + 300].split("\n", 1)[0]
        author = _AUTHOR_START.match(line)
        if (author or _ORG_START.match(line)) and _ENTRY_YEAR.search(text, p, p + 300):
            cands.append((m.start(), p - author_at > 400))
            author_at = p if author else author_at

    def cited(c):
        entries = _unnumbered_entries("\n" + text[c:])
        n = len({n for n, _ in _author_year_refs(re.sub(r"\s+", " ", text[:c]), [_author_year_key(e) for e in entries])})
        return n if n >= AY_LIST_MIN and n >= 0.5 * len(entries) else 0

    best, k = max(((cited(c), k) for k, (c, tried) in enumerate(cands) if tried), default=(0, 0))
    if not best:
        return None
    while k + 1 < len(cands) and cited(cands[k + 1][0]) >= best:
        k += 1
    return text[:cands[k][0]].rstrip().rfind("\n") + 1


# Vector drawings are what makes pymupdf4llm slow (time per paper correlates 0.81-0.86 with them), and they hold nothing we
# need, so they are removed before to_markdown. graphics_limit would drop the whole page, text included.
_NUM = rb"[-+]?[\d.]+\s+"
# First alternative: a string, kept as it is. Without it a lone letter in the text ("30 s") reads as a path operator.
_PATH_OP = re.compile(rb"(\((?:[^()\\]++|\\.|\((?:[^()\\]++|\\.)*+\))*+\)|<[0-9A-Fa-f\s]*>)"
                      rb"|(?<![^\s\]\)>])(?:(?:" + _NUM + rb"){6}c|(?:" + _NUM + rb"){4}(?:v|y|re)|(?:" + _NUM + rb"){2}[ml]"
                      rb"|h|n|W\*?|f\*?|F|[SsBb]\*?|/\S+\s+sh)(?=\s)", re.S)


def _without_paths(stream: bytes) -> bytes:
    """A content stream without its path operators. Its strings are left as they are, so no text is lost."""
    return _PATH_OP.sub(lambda m: m.group(1) or b" ", stream)


def _open_stripped(*args, **kwargs):
    """fitz.open, with the vector drawings removed from every page, in its form objects too."""
    import fitz
    doc = fitz.open(*args, **kwargs)
    done = set()
    for page in doc:
        if page.get_cdrawings():
            for xref in list(page.get_contents()) + [form[0] for form in page.get_xobjects()]:
                if xref not in done:
                    stream = doc.xref_stream(xref)   # None for an object without one (bioRxiv 194175v1, 210815v1)
                    if stream is not None:
                        doc.update_stream(xref, _without_paths(stream))
                    done.add(xref)
    return doc


# A column or page break, or a manuscript's one block per line, ends a Markdown block mid-sentence. Whether the next block
# goes on is read from the page, not the text: the two PDF lines are body text (the body's size, not bold), the first
# runs to its column's right edge (the next word would not have fit), the second is not indented, and the second is the
# line below the first at the body's line pitch, or the first line of a column or page after the last one of the
# previous column.
_MARGIN = 50  # to_markdown's margins: page headers and footers are not text here either
_KEY = 20     # alphanumeric characters matched between a Markdown block's end or start and a PDF line's
_MAX_PAIRS = 100   # candidate line pairs for one block break; more means the key is ambiguous (repeated figure labels)


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


@dataclass
class _Line:
    page: int
    x0: float
    x1: float
    top: float
    base: float   # baseline of the line's main span (superscripts move the bbox, not this)
    size: float
    bold: bool
    text: str


class PageLayout:
    """A PDF's text lines with their positions and fonts (built once per document; join_layout_breaks reads it)."""

    def __init__(self, doc):
        import fitz
        self.lines = []
        for pno, page in enumerate(doc):
            height = page.rect.height
            for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans or line["dir"] != (1.0, 0.0):
                        continue
                    main = max(spans, key=lambda s: len(s["text"]))
                    x0, y0, x1, y1 = line["bbox"]
                    if y0 < _MARGIN or y1 > height - _MARGIN or not re.search(r"[^\d\s]", "".join(s["text"] for s in spans)):
                        continue   # page furniture, line numbers
                    self.lines.append(_Line(pno, x0, x1, y0, main["origin"][1], round(main["size"], 1),
                                            bool(main["flags"] & 16) or "bold" in main["font"].lower(),
                                            "".join(s["text"] for s in line["spans"]).strip()))
        sizes = Counter()
        for l in self.lines:
            sizes[l.size, l.bold] += len(l.text)
        (self.size, self.bold), _ = sizes.most_common(1)[0] if sizes else ((0, False), 0)
        self.body = [l for l in self.lines if self._is_body(l)]
        self.by_page = {}
        for l in self.body:
            self.by_page.setdefault(l.page, []).append(l)
        # each page's body lines top to bottom (stable: equal baselines keep page order), so _below walks down from l
        # instead of testing every line of the page; a page of thousands of lines made that quadratic (minutes per PDF)
        self.by_base = {p: sorted(ls, key=lambda o: o.base) for p, ls in self.by_page.items()}
        pitches = Counter()
        for l in self.body:
            below = self._below(l)
            if below:
                pitches[round(below.base - l.base)] += 1
        self.pitch = pitches.most_common(1)[0][0] if pitches else 0
        # the normalised text of every line, run together, to find a block's last and next block's first line
        self.stream, ends, starts = "", [], []
        for l in self.lines:
            starts.append(len(self.stream))
            self.stream += _norm(l.text)
            ends.append(len(self.stream))
        self.tails, self.heads = {}, {}
        for i, (s, e) in enumerate(zip(starts, ends)):
            if e > s:
                self.tails.setdefault(self.stream[max(0, e - _KEY):e], []).append(self.lines[i])
                self.heads.setdefault(self.stream[s:s + _KEY], []).append(self.lines[i])

    def _is_body(self, l):
        return abs(l.size - self.size) <= 0.5 and l.bold == self.bold

    def _column(self, l):
        """The body lines on l's page in its column: overlapping it horizontally by half the narrower width."""
        return [o for o in self.by_page.get(l.page, []) if self._overlaps(o, l)]

    def _overlaps(self, o, l):
        return min(o.x1, l.x1) - max(o.x0, l.x0) > 0.5 * min(o.x1 - o.x0, l.x1 - l.x0)

    def _below(self, l):
        """The nearest body line under l in its column (the lowest baseline more than 1 pt below l's), or None."""
        page = self.by_base.get(l.page, [])
        for o in page[bisect.bisect_right(page, l.base + 1, key=lambda o: o.base):]:
            if self._overlaps(o, l):
                return o
        return None

    def _edges(self, l):
        col = [o for o in self.by_page[l.page] if abs(o.x0 - l.x0) <= 2.5 * self.size]
        rights = sorted(o.x1 for o in col)
        return min(o.x0 for o in col), rights[int(0.9 * (len(rights) - 1))]

    def _find(self, table, key):
        if len(key) >= _KEY:
            return table.get(key, [])
        if len(key) < 6:
            return []   # a stray letter or number ("f" between two pages) would match too many lines
        match = str.endswith if table is self.tails else str.startswith
        return [l for k, lines in table.items() if match(k, key) for l in lines]

    def continues(self, prev: str, nxt: str) -> bool:
        """Whether Markdown block nxt goes on with prev's sentence, by the layout of their PDF lines."""
        a_key = _norm(re.sub(r"\]\([^)]*\)|<https?://[^>]*>", "", prev))[-_KEY:]
        b_key = _norm(re.sub(r"\]\([^)]*\)|<https?://[^>]*>", "", nxt))[:_KEY]
        word = (nxt.split() or [""])[0]
        tails, heads = self._find(self.tails, a_key), self._find(self.heads, b_key)
        if len(tails) * len(heads) > _MAX_PAIRS:
            return False   # a key repeated across a figure's labels does not say which line the block is (075291v1: minutes)
        for a in tails:
            for b in heads:
                if self._pair(a, b, word):
                    return True
        return False

    def _pair(self, a, b, word):
        if not (self._is_body(a) and self._is_body(b)):
            return False
        left, right = self._edges(a)
        char = (a.x1 - a.x0) / max(len(a.text), 1)
        if a.x1 - a.x0 < 0.6 * (right - left) or right - a.x1 > char * (len(re.sub(r"[_*]", "", word)) + 1):
            return False   # room left on the line: the text ended there
        b_left, _ = self._edges(b)
        if b.x0 - b_left > 0.5 * self.size:
            return False   # indented: a new paragraph
        if b is self._below(a):
            return b.base - a.base <= 1.15 * self.pitch
        last = self._below(a) is None
        first = not any(o.base < b.base - 1 for o in self._column(b))
        return last and first and (b.page == a.page + 1 or (b.page == a.page and b.x0 > a.x0 + 0.3 * (right - left)))


def join_layout_breaks(md: str, layout: PageLayout) -> str:
    """md with the blocks a column or page break (or a manuscript's line per block) cut mid-sentence joined again. A heading
    mark on the second block goes: pymupdf4llm marks body text at a page top as one ("#### ACE2 receptor (Wang et al.").
    The layout says it is body text."""
    parts = re.split(r"(\n\s*\n(?:-{3,}[ \t]*\n\s*\n)?)", md)
    out = [parts[0]]
    for sep, block in zip(parts[1::2], parts[2::2]):
        prev = out[-1]
        if block.strip() and prev.strip() and not re.search(r"[.!?][\"')\]’”]*\s*$", prev) and layout.continues(prev, block):
            out[-1] = prev.rstrip() + " " + re.sub(r"^\s*#+\s+", "", block)
        else:
            out.append(sep + block)
    return "".join(out)


def pdf_to_markdown(path) -> tuple:
    """Return (markdown, page_count) for a local PDF, or a PDF's bytes — the slow step of extract_from_path. Breaks are
    not joined yet (join_layout_breaks), so cached Markdown stays valid when the join changes."""
    doc = _open_stripped(stream=path, filetype="pdf") if isinstance(path, bytes) else _open_stripped(str(path))
    page_count = len(doc)

    # Header/footer margins (50 pt), none on a ValueError. No hang timeout: pymupdf is not thread-safe, and a
    # to_markdown failing in a thread broke the fallback call in the main thread too.
    # No table search: it looks for ruled lines, which _open_stripped has removed (0 tables on 2,158 pages of the test
    # PDFs and 120 citing papers, 2026-11-10), and it was half of extraction's time.
    import fitz
    from pymupdf4llm.helpers import pymupdf_rag
    find_tables = fitz.Page.find_tables
    fitz.Page.find_tables = lambda self, *args, **kwargs: []
    column_boxes = pymupdf_rag.column_boxes
    pymupdf_rag.column_boxes = _column_boxes_capped(column_boxes)
    get_image_info = fitz.Page.get_image_info
    fitz.Page.get_image_info = _image_info_capped(get_image_info)
    try:
        md = pymupdf4llm.to_markdown(doc, show_progress=False, margins=(0, 50, 0, 50))
    except ValueError:
        md = pymupdf4llm.to_markdown(doc, show_progress=False)
    finally:
        fitz.Page.find_tables = find_tables
        pymupdf_rag.column_boxes = column_boxes
        fitz.Page.get_image_info = get_image_info
    return md, page_count


# A page with more text blocks than this is read as one column: pymupdf4llm's column search grows much faster than
# the block count, and 30 of the 31 bioRxiv 10k PDFs that took over 600 s to convert (test and validation splits) have
# a page of 699 to 101,590 blocks, figures stored as text (138222v1: 3,066 on page 28, 38 minutes). Most text pages,
# reference lists included, stay under about 200, but a body page set one line per block can pass 300 (PMC5138445:
# 373 to 593, 323 s); 9 of 300 bioRxiv PDFs that convert in time have a page over 300, and their citations are
# unchanged; on the 5 labelled citing papers over the cap 4 citations read differently (2026-12-01).
COLUMN_BOXES_MAX_BLOCKS = 300


def _column_boxes_capped(column_boxes):
    def capped(page, *, footer_margin=50, header_margin=50, textpage=None, **kwargs):
        blocks = [b for b in (textpage or page.get_textpage()).extractBLOCKS() if b[6] == 0]
        if len(blocks) > COLUMN_BOXES_MAX_BLOCKS:
            r = page.rect
            # one column (a two-column split at the middle was tried: it cut full-width captions, 6 citations changed
            # on the affected labelled papers against 4)
            return [type(r)(r.x0, r.y0 + header_margin, r.x1, r.y1 - footer_margin)]
        return column_boxes(page, footer_margin=footer_margin, header_margin=header_margin, textpage=textpage, **kwargs)
    return capped


# A page with more images than this is read as if it had none: pymupdf4llm drops images inside larger ones by comparing
# every pair, and a figure tiled into images (PMC9228463: 135,864 on page 4; bioRxiv 132894v1: 14,360) never finishes.
# The image list only keeps text inside images out of the columns; such a page's figure text is read with the rest.
IMAGE_INFO_MAX = 1000


def _image_info_capped(get_image_info):
    def capped(self, *args, **kwargs):
        info = get_image_info(self, *args, **kwargs)
        return [] if len(info) > IMAGE_INFO_MAX else info
    return capped


_PAGE_NUMBER_RE = re.compile(r"\n[ \t]*\d{1,4}[ \t]*\n(?=\s*-----\n)|(?<=\n-----\n)(\s*)\d{1,4}[ \t]*(?=\n)")
_BODY_PAGE_NUMBER_RE = re.compile(r"((?:[^\W\d_]|[,;])[ \t]*\n)\s*\d{1,4}[ \t]*\n(?=\s*-----\n)"
                                  r"|((?:[^\W\d_]|[,;])\s*\n-----\n)\s*\d{1,4}[ \t]*(?=\n)")


def extract_from_markdown(md: str, page_count: int, layout: Optional[PageLayout] = None) -> ExtractedPaper:
    """layout: the PDF's (PageLayout), to join the body's blocks a break cut mid-sentence. Only the body: in a reference
    list with hanging indents every entry's first line looks like a continuation."""
    body, references_raw, split_method = _split_body_refs(md)
    # Some PDFs come out one word per line, the words of a PDF line joined by " \n " ("Adams, \n J. \n K. \n (1957).",
    # bioRxiv 108944v1): rejoined, else no line starts an entry. A manuscript's line numbers, each a line of its own
    # there (" 654 \n  1. Buttiaux \n R,"), are not words: they go first (else "654 1. Buttiaux" starts the entry).
    lines = [line for line in references_raw.split("\n") if line.strip() and not line.strip().isdigit()]
    if sum(len(line.split()) == 1 for line in lines) > 0.5 * len(lines):
        references_raw = re.sub(r"[ \t]\n[ \t]+(?=\S)", " ", _without_line_number_lines(references_raw))
    # A page number alone on its line beside a page break ("16\n\n\n-----"): in an unnumbered list the page numbers
    # read as entry numbers, each "entry" a page (the paper is then not seen as author-year: 8 bioRxiv 10k manuscripts).
    # In the body it stands between a sentence's halves, which then were two paragraphs, the second one starting
    # "5 visualization (28) provides ..." (manuscripts with page numbers: 3 papers in the jobs to 2026-11-26). There it
    # goes only after a block that ends mid-sentence: after one ending otherwise (a first page's affiliations and e-mail
    # footer) the next page's text would join that block.
    references_raw = _PAGE_NUMBER_RE.sub(r"\1", references_raw)
    body = _BODY_PAGE_NUMBER_RE.sub(lambda m: m.group(1) or m.group(2), body)
    references_raw = _link_dois(references_raw)   # DOIs printed as text: most PDFs have no link annotations
    if layout:
        body = join_layout_breaks(body, layout)
    return ExtractedPaper(body=body, references_raw=references_raw, page_count=page_count, split_method=split_method)


def _without_line_number_lines(text: str) -> str:
    """text without the lines holding only a line number: lone numbers in runs of 5 or more counting up by one
    (a year alone on its line, in a list read one word per line, is not in such a run)."""
    lone = list(re.finditer(r"(?m)^[ \t]*(\d{1,5})[ \t]*\n", text))
    drop, run = set(), []
    for m in lone + [None]:
        if m and run and int(m.group(1)) == int(run[-1].group(1)) + 1:
            run.append(m)
            continue
        if len(run) >= 5:
            drop.update(r.start() for r in run)
        run = [m] if m else []
    return re.sub(r"(?m)^[ \t]*\d{1,5}[ \t]*\n", lambda m: "" if m.start() in drop else m.group(0), text)


def extract_from_path(path) -> ExtractedPaper:
    """Parse a PDF from a local file path, or a PDF's bytes."""
    import fitz
    md, pages = pdf_to_markdown(path)
    with (fitz.open(stream=path, filetype="pdf") if isinstance(path, bytes) else fitz.open(str(path))) as doc:
        paper = extract_from_markdown(md, pages, PageLayout(doc))
        paper.doi = _own_doi(doc)
    return paper


_JATS_NOT_PROSE = {"fig", "table-wrap", "supplementary-material", "fn", "fn-group", "ack", "ref-list"}


def _jats_text(el, numbers: dict) -> str:
    """An element's text, each cited reference number between \\x01 and \\x02 (_jats_markers makes the groups)."""
    parts = [el.text or ""]
    for child in el:
        if child.tag == "xref" and child.get("ref-type") == "bibr":
            parts += [f"\x01{numbers[rid]}\x02" for rid in child.get("rid", "").split() if rid in numbers]
        elif child.tag not in _JATS_NOT_PROSE:
            parts.append(_jats_text(child, numbers))
        parts.append(child.tail or "")
    return "".join(parts)


_XREF_RUN = r"\x01\d+\x02(?:[\s,;–—‐-]*\x01\d+\x02)*"
_XREF_BRACKETS_RE = re.compile(rf"\[\s*({_XREF_RUN})\s*\]")
_XREF_RUN_RE = re.compile(_XREF_RUN)


def _jats_markers(text: str) -> str:
    """Citation links next to each other, with nothing, spaces, commas, semicolons or a dash between, as one group:
    "[18, 19]", "[2–6]" (a dash is a range). Brackets printed around links (PLOS "[8]", BMC "[2],[3]") are dropped
    first, so they join the group too."""
    def group(m):
        nums = [int(n) for n in re.findall(r"\x01(\d+)\x02", m.group(0))]
        seps = re.findall(r"\x02([^\x01]*)\x01", m.group(0))
        out, ranged = str(nums[0]), False
        for sep, a, b in zip(seps, nums, nums[1:]):
            ranged = bool(re.search("[–—‐-]", sep)) and a < b and not ranged
            out += ("–" if ranged else ", ") + str(b)
        return f"[{out}]"
    return _XREF_RUN_RE.sub(group, _XREF_BRACKETS_RE.sub(r"\1", text))


def _jats_blocks(el, numbers: dict) -> list:
    """The headings and paragraphs under el, in order."""
    blocks = []
    for child in el:
        if child.tag == "title":
            blocks.append("## " + _jats_markers(" ".join(_jats_text(child, numbers).split())))
        elif child.tag == "p":
            blocks.append(_jats_markers(" ".join(_jats_text(child, numbers).split())))
        elif child.tag not in _JATS_NOT_PROSE:
            blocks += _jats_blocks(child, numbers)
    return blocks


def _jats_ref(ref) -> str:
    """A <ref> as one reference line's text, ending in its DOI or PubMed link when it has one. A DOI printed in the
    entry's text without a pub-id ("doi:10...", "https://doi.org/10..."; 3,739 of bioRxiv 10k's test refs have a DOI
    only there: the DOIs read went from 16,893 to 20,215) is linked as in Markdown input."""
    citation = next((c for c in ref if c.tag in ("mixed-citation", "element-citation", "citation")), ref)
    ids = {p.get("pub-id-type"): (p.text or "").strip() for p in citation.iter("pub-id")}
    text = " ".join(" ".join(citation.itertext()).split())
    if ids.get("doi"):
        return f"{text} <https://doi.org/{ids['doi']}>"
    if (linked := _link_dois(text)) != text:
        return linked
    return f"{text} <https://pubmed.ncbi.nlm.nih.gov/{ids['pmid']}/>" if ids.get("pmid") else text


def extract_from_jats(xml: str) -> ExtractedPaper:
    """A paper's JATS XML (PMC, Europe PMC, many publishers) in the shape PDF text takes. The citation links give the
    reference numbers, so author-year papers come out numbered too."""
    root = ET.fromstring(xml)
    refs = list(root.iter("ref"))
    numbers = {r.get("id"): n for n, r in enumerate(refs, 1)}
    body = root.find(".//body")
    text = "\n\n".join(_jats_blocks(body, numbers)) if body is not None else ""
    references = "\n".join(f"{n}. {_jats_ref(r)}" for n, r in enumerate(refs, 1))
    own = root.find(".//article-meta/article-id[@pub-id-type='doi']")
    return ExtractedPaper(body=text, references_raw=references, page_count=0, split_method="jats",
                          doi=_clean_doi(own.text.strip()) if own is not None and own.text else None, year=jats_year(root))


def jats_year(root) -> Optional[int]:
    """A JATS paper's year: the earliest of its pub-dates (epub, ppub, collection; PMC's later release date too)."""
    years = [int(y.text) for y in root.findall(".//article-meta/pub-date/year") if (y.text or "").strip().isdigit()]
    return min(years, default=None)


def is_identifier(target: str) -> bool:
    return bool(re.fullmatch(r"PMC\d+|10\.\d+/\S+", target, re.I))


def _europepmc_get(url: str, target: str, **kwargs) -> requests.Response:
    """A Europe PMC request for the paper given by identifier, tried twice (its search now and then answers slowly
    for a minute), else exit saying so."""
    for attempt in (1, 2):
        try:
            return requests.get(url, timeout=30, **kwargs)
        except requests.RequestException as e:
            if attempt == 2:
                sys.exit(f"Europe PMC did not answer for {target} ({type(e).__name__}). Try again in a minute, "
                         "or give the paper as a PDF.")
            time.sleep(2)


def _openalex_pmcid(doi: str) -> Optional[str]:
    """The PMCID OpenAlex's record of a DOI names (a lookup by DOI costs nothing), None if none or no answer."""
    import sources
    try:
        work = sources.openalex_work(doi)
    except Exception:
        return None
    pmc = ((work or {}).get("ids") or {}).get("pmcid") or ""
    digits = re.search(r"(\d+)/?$", pmc)
    return f"PMC{digits[1]}" if digits else None


def _identifier_jats(target: str) -> str:
    """The JATS XML of a PMCID or DOI: the PMCID from OpenAlex, the XML from PMC's open-data bucket. Europe PMC
    (its DOI search, its fullTextXML) only when those miss: its search took 20-25 s at times on 2026-12-12 and failed
    two of three fresh-clone runs."""
    import sources
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    pmcid = target.upper() if target.lower().startswith("pmc") else _openalex_pmcid(target)
    if not pmcid:
        found = _europepmc_get(f"{base}/search", target, params={"query": f'DOI:"{target}"', "format": "json",
                                                                  "resultType": "lite", "pageSize": 1}).json()
        pmcid = next((r.get("pmcid") for r in found.get("resultList", {}).get("result", [])), None)
    if not pmcid:
        sys.exit(f"No PubMed Central copy of {target} was found. Give the paper as a PDF instead.")
    xml = sources.pmc_jats(pmcid)
    if xml:
        return xml
    resp = _europepmc_get(f"{base}/{pmcid}/fullTextXML", target)
    if resp.status_code != 200:
        sys.exit(f"No open-access full text of {target} ({pmcid}) was found. Give the paper as a PDF instead.")
    return resp.text


def _link_dois(md: str) -> str:
    """DOIs printed as text ("doi:10...", "DOI 10...", "https://doi.org/10...", a bare "10.1038/...") in the link form
    PDF text gives them, the one citation_extract._ref_entry reads. A "doi:" at a line's end goes with the DOI on the
    next line, and so does a DOI broken after a ".", "/" or hyphen ("doi: 10.1038/nsmb.\\n1831", two-column Frontiers
    lists; after a "." only when the next line's first word holds a digit or a ".", so "abc.\\nde Vries" stays apart)
    unless the next line starts an entry ("13. Ziviani"); a DOI ending in "-", "/" or "." (cut by a break the join does
    not span: "10.7326/0003-4819-146-5-_\\n\\n200703060-00004") is left unlinked; punctuation and Markdown emphasis after a DOI are not part
    of it ("doi:10.1000/b).**"); a line that already holds a DOI link is left as it is (a PDF's link annotation
    beside its printed DOI)."""
    md = re.sub(r'(?i)\bdoi:?\s*\n\s*(?=10\.\d)', 'doi:', md)
    md = re.sub(r'(\b10\.\d{4,9}/(?:[^\s<>\]]*(?:(\.)|[/‐-]))?)[_*]*\n[_*]*(?=[a-z0-9])(?!\d{1,4}[.)\]]?\s+[A-Z\[])'
                r'(?(2)(?=\S*[\d.]))', r'\1', md)
    return "\n".join(line if re.search(r'(?:<|\]\()https?://(?:dx\.)?doi\.org/', line) else
                     re.sub(r'(?<![\w/=])(?:doi:?\s*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s<>\]]+?)'
                            r'(?=[.,;)]*[_*`]*(?:[\s\]]|$))',
                            lambda m: m[0] if m[1][-1] in "-‐/." else f"<https://doi.org/{m[1]}>", line, flags=re.I)
                     for line in md.split("\n"))


def extract_paper(target: str) -> ExtractedPaper:
    """A paper from a PDF path or URL, a PMCID, a DOI, or a Word .docx, Markdown or JATS XML file."""
    if is_identifier(target):
        paper = extract_from_jats(_identifier_jats(target))
        paper.doi = paper.doi or (_clean_doi(target) if target.startswith("10.") else None)
        return paper
    if target.startswith("http"):
        return extract_from_url(target)
    suffix = Path(target).suffix.lower()
    if suffix in (".md", ".markdown", ".txt"):
        return extract_from_markdown(_link_dois(Path(target).read_text(encoding="utf-8")), 0)
    if suffix in (".xml", ".nxml"):
        return extract_from_jats(Path(target).read_text(encoding="utf-8"))
    if suffix == ".docx":
        from docx_extract import extract_from_docx
        return extract_from_docx(target)
    if suffix in (".doc", ".odt", ".rtf"):
        sys.exit(f"{suffix} is not read: save the paper as .docx (Word: File > Save As) or PDF.")
    return extract_from_path(target)


def extract_from_url(url: str, timeout: int = 30) -> ExtractedPaper:
    """Download a PDF from a URL and extract its text as extract_from_path does."""
    req = urllib.request.Request(url, headers={"User-Agent": "semanticcite/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return extract_from_path(resp.read())
