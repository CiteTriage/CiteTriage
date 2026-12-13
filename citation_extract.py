"""
citation_extract.py — Phase 1: references and in-text citations from a paper's body and reference list
(pdf_extract.ExtractedPaper), pure regex.

  parse_reference_list() / _unnumbered_entries() → extract_citations_by_paragraph() → extract_to_json()

extract_citations_by_paragraph() splits the body into paragraphs (for filtering), then into sentences, and emits one
Citation per (ref_number, sentence).
"""

import io
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional
from urllib.parse import unquote

if isinstance(sys.stdout, io.TextIOWrapper) and sys.stdout.encoding.lower().replace('-', '_') != 'utf_8':
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Shared data types
# ---------------------------------------------------------------------------

@dataclass
class RefEntry:
    doi: Optional[str] = None
    url: Optional[str] = None
    ref_text: Optional[str] = None  # the entry as printed, links removed; beside a DOI or URL too


@dataclass
class Citation:
    ref_number: int
    claim: str  # the sentence holding the citation marker
    marker: Optional[str] = None  # author-year citations: their text in the claim, "Smith et al., 2019"
    prev_sentence: Optional[str] = None  # the sentence before the claim in its paragraph; None when the claim opens it


# ---------------------------------------------------------------------------
# Reference list parser
# ---------------------------------------------------------------------------

def parse_reference_list(references_raw: str) -> Dict[int, RefEntry]:
    """
    Parse the references section into a dict keyed by reference number.
    Each entry carries its DOI, else a URL, and the entry text (ref_text).

    Numbering formats:
      - "1 Author..."    (plain number + space)
      - "[1] Author..."  (bracketed number, common in Elsevier journals)
      - "[[1] Author...](url)"  (full entry as markdown link, also Elsevier)
    """
    # Split on newline + ref number + space + CAPITAL LETTER (author name).
    # Leading/trailing formatting chars ([, ], *, ., )) handle the three formats:
    #   "1 Author"      plain number (bmjopen)
    #   "[1] Author"    bracketed (Elsevier)
    #   "**1.** Author" bold-with-period (PLOS)
    # The capital-letter anchor prevents false splits on journal volume/page
    # numbers that start a line (e.g. "165 (2023)" won't match because "(" is not [A-Z]).
    # "100.Caudy AA": in a fixed-width label column a 3-digit number leaves no space.
    # "##### 1. World Health…": entries marked as headings by pymupdf4llm (with the period: a
    # running header "## 8 Journal of …" is not an entry); " 2. Pulliam": indented.
    references_raw = _bracket_labels(references_raw)
    entries = re.split(r'\n[ \t]*(?=(?:#{1,6} (?=\d{1,3}\. ))?[*\[]*\d{1,3}(?:[*\].),]*\s+(?!\(\d{4}\))(?!https?://)|\.[A-Z]))',
                       references_raw)

    # Strip leading/trailing formatting to extract the ref number and body.
    # Handles: "1 text", "[1] text", "[[1] text", "**1.** text"
    cands = []
    for entry in entries:
        entry = entry.strip()
        if entry:
            m = re.match(r'^(?:#{1,6} (?=\d{1,3}\. ))?[*\[]*(\d+)(?:[*\].),]*\s+|\.(?=[A-Z]))(.+)', entry, re.DOTALL)
            cands.append((int(m.group(1)), m.group(2).strip(), entry) if m else (None, None, entry))
    nums = [c[0] for c in cands]

    # (number, body) per entry. A line that starts with a number, doesn't continue the
    # numbering and isn't followed by a capital is part of the entry before it: a wrapped
    # "36, 1440–1452 (2015)." used to replace the real entry 36. (Two-column lists interleave
    # "11. SEMDSA…", "2. Statistics…": out of order, but entries.) It does start an entry if the
    # next two continue from it (the numbering resumes after a skipped or unparsed entry), or
    # near the end of the list, where fewer than two follow, if those continue from it.
    numbered, skipping = [], False
    for i, (num, body, entry) in enumerate(cands):
        follows = [n for n in nums[i + 1:] if n is not None][:2]
        top = max((n for n, _ in numbered), default=0)
        if skipping:
            if num is None or not (0 < num - top <= 5 and re.match(r'[A-Z\[]', body)):
                continue
            skipping = False
        elif (num == 1 and len(numbered) >= 5 and any(n == 1 for n, _ in numbered)
                and follows == [2, 3] and re.match(r'[A-Z]', body)):
            # A second list starting at 1 is skipped until the references continue: F1000's
            # peer-review reports after them, a numbered list in a Nature paper's Methods
            # between refs 1–56 and 57–. (A two-column list read as 19–25, 1–18, 26… has
            # no entry 1 yet.)
            skipping = True
            continue
        step = num - numbered[-1][0] if num is not None and numbered else None
        if num is not None and (not numbered or 0 < step <= 5 or follows == [num + 1, num + 2]
                                or re.match(r'[A-Z\[]', body)
                                or len(follows) < 2 and 0 < step <= 20
                                and follows == [num + 1, num + 2][:len(follows)]):
            numbered.append((num, body))
        elif numbered:
            numbered[-1] = (numbered[-1][0], numbered[-1][1] + "\n" + entry)

    return {ref_num: _ref_entry(body) for ref_num, body in _split_run_together(numbered)}


# Entry labels parse_reference_list's split does not read, rewritten as "[n]": ACS's "(1) Warren, G. L.;", italic
# "_[1]_ _J. Shen" and "_1._ T. S. Gardner", "[1]Chen Z," with no space after it, and a superscript label run into
# the entry, "1Cotsapas C," "2F. P´erez" (bioRxiv 008896v1, 020651v1, 156182v1). The last only for the next number
# in the list, 1 to 5 on: a wrapped line can start "3T3 cells".
_LABEL_FORMS = [(re.compile(rf'(?m)^([ \t]*){form}'), space) for form, space in (
    (r'\((\d{1,3})\)(?=[ \t]+[A-Z_])', ''), (r'_\[(\d{1,3})\]_(?=[ \t]+[A-Z_])', ''),
    (r'_(\d{1,3})\._(?=[ \t]+[A-Z_])', ''), (r'\[(\d{1,3})\](?=[A-Z])', ' '), (r'(\d{1,3})(?=[A-Z])', ' '))]


def _bracket_labels(references_raw: str) -> str:
    """The list with its labels as "[n]", when entry 1's label is one of _LABEL_FORMS; only that form: figure legends
    "(1) Cell detection: …" after a "1 Chi, N. C." list are not entries (bioRxiv 143057v1)."""
    first = re.search(r'(?m)^[ \t]*[*_\[(]*1(?!\d)', references_raw)
    for k, (form, space) in enumerate(_LABEL_FORMS if first else []):
        m = form.match(references_raw, first.start())
        if m and m.group(2) == '1':
            last = [0]

            def label(m):
                n = int(m.group(2))
                if k == len(_LABEL_FORMS) - 1 and not 0 < n - last[0] <= 5:
                    return m.group(0)
                last[0] = n
                return f"{m.group(1)}[{n}]{space}"
            return form.sub(label, references_raw)
    return references_raw


def _split_run_together(numbered: list) -> list:
    """Entries run together on one line, a manuscript's line numbers between them or a list read as one block:
    "…295-307. 2. Bechara A, …", "…(2007). 658 2. Sil, A. & …", "…(2013). 227 2 Morris, S. C." An entry holding the next
    number, when the list lacks it, after a ".", ")", ">" or a digit and before a capital (an author, with no "."
    after the number), is split there, and the new entry is read the same way."""
    have = {n for n, _ in numbered}
    out = []
    for num, body in numbered:
        while num + 1 not in have:
            m = next((m for m in re.finditer(rf'(?<=[.)>\d])\s+{num + 1}(\.?)\s+(?=[A-Z])', body)
                      if m.group(1) or _AUTHOR_START.match(body, m.end())), None)
            if not m:
                break
            out.append((num, body[:m.start()]))
            num, body = num + 1, body[m.end():]
            have.add(num)
        out.append((num, body))
    return out


def drop_page_breaks(text: str) -> str:
    """pymupdf4llm's page or column break ("-----", a line of its own) inside an entry that runs over it, out of the
    entry's text: "Remdesivir for the ----- treatment of Covid-19" (155 entries in 67 of 146 papers, B10). The running
    footer printed after the break, when there is one ("----- _Cancers 2017, 9, 72_ 10 of 14"), stays."""
    return re.sub(r' ?(?<!\S)-{3,}(?!\S) ?', ' ', text).strip()


def _ref_entry(body: str) -> RefEntry:
    """One reference's text → RefEntry with its DOI, else a URL, else the cleaned text."""
    # TeX line-break residue in some PDFs' link targets: "10.1176/appi.ajp.157.{\penalty -\@M }6.924"
    body = re.sub(r'\{\\penalty\s*-?\\@M\s*\}', '', body)
    # A link broken across lines: "<https://doi.org/10.1016/\nj.clim.2008.08.012>"
    body = re.sub(r'<https?://[^>]+>', lambda u: re.sub(r'\s+', '', u.group(0)), body)

    doi = None
    # Only a DOI: some PDFs link a PubMed id as one, "http://dx.doi.org/11869153" (BMJ Open, e072935)
    doi_m = re.search(r'<https?://(?:dx\.)?doi\.org/(10\.[^>\s]+)>', body)
    if doi_m:
        # Percent-encoded in some links: "10.2147%2FIJN.S596"
        # A soft hyphen or U+2010 for the hyphen in some PDFs' text: "10.1186/s13742\xad015\xad0061\xadx"
        doi = unquote(doi_m.group(1)).rstrip(".").replace("\xad", "-").replace("‐", "-")
        # Some PDFs' link targets lose the hyphen at a line break the visible text keeps:
        # "doi:10.1182/blood-2011-02-334995" <https://doi.org/10.1182/blood-2011-02334995>
        shown = re.search(r'\bdoi:\s*(10\.\d{4,9}/[^\s<>]+)', body, re.IGNORECASE)
        if shown and shown.group(1).rstrip(".").replace("-", "") == doi.replace("-", ""):
            doi = shown.group(1).rstrip(".")

    url = None
    if not doi:
        # Not the reference: Elsevier's reference hub, the licence of the article (its text runs into the last
        # entry), and a doi.org link to something that is not a DOI (the entry is then searched on its text)
        url = next((u.rstrip(".") for u in re.findall(r'<(https?://[^>]+)>', body)
                    if not re.search(r'refhub\.elsevier\.com|creativecommons\.org|doi\.org/(?!10\.)', u)), None)

    # Kept beside a DOI or URL too: the fetch checks a DOI's record against the printed title (papers print wrong
    # DOIs: 3 of 209 on 20 test papers) and matches URL refs on their text
    ref_text = re.sub(r'\s*<https?://[^>]+>', '', body)
    ref_text = re.sub(r'\xad', '', ref_text)
    ref_text = drop_page_breaks(re.sub(r'\s+', ' ', ref_text).strip())
    # Strip trailing separator lines (e.g. " -----" from PDF horizontal rules)
    ref_text = re.sub(r'\s*[-–—]{3,}\s*$', '', ref_text).strip() or None

    return RefEntry(doi=doi, url=url, ref_text=ref_text)


# ---------------------------------------------------------------------------
# Author-year reference lists and markers
# ---------------------------------------------------------------------------

_YEAR = r'(?:1[89]|20)\d\d'
# A letter of a name: \ufffd stands in for an accented letter some PDFs fail to decode ("Ahls\ufffdn").
_L = r"[^\W\d_]|\ufffd|[´˝`¨ˇ˜¸˚˘˙]"
# Spacing accents: pymupdf renders "López", "Mišić" as "Lo´pez", "Mišic´" in some PDFs
_SPACING_ACCENTS = re.compile(r"[´˝`¨ˇ˜¸˚˘˙]")
# The first author as a line starts: particles, then a capitalised surname of one or two words
# (hyphens and apostrophes inside), then initials: "Ahlsén, G.", "Belda-Ferre P,", "Abe T,",
# "Bottou L (2007)", "van Steensel, B.", "Van den Abbeele, P.", "De Mei C,", "Go¨ dderz D," (a
# spacing accent with a stray space). After the comma the initials must not be followed by ":",
# so a wrapped "Washington, DC: American…" is not an author.
_PARTICLES = r"(?i:van|von|de|der|den|del|della|di|da|dos|du|le|la|te|ten|ter)"
_AUTHOR_START = re.compile(
    rf"(?:{_PARTICLES}\s+)*"
    rf"[A-Z\ufffd](?:{_L}|['’\-]|[´˝`¨ˇ˜¸˚˘˙] )*(?:\s[A-Z\ufffd](?:{_L}|['’\-])+)?"
    rf"(?:,\s+[A-Z](?:\.|[A-Z]{{0,2}}(?=[,.;\s]))|\s+[A-Z]{{1,3}}(?=,|\.|\s+\(|\s*$))")
# An organisation as author, the year early on the line: "American Psychiatric Association.
# (2013).", "World Health Organization (2010)". No digits before the year (a journal line
# "Alzheimers Dement. 14, 367–429. doi: 10.1016/j.jalz.2018…" is not one).
_ORG_START = re.compile(rf"[A-Z][^\d\n]{{0,100}}?[(\s]({_YEAR})[a-z]?[).,]")
_ENTRY_YEAR = re.compile(rf"(?<![\d/.])({_YEAR})([a-z]?)(?!\d)")
# Full given names, read only by the second reading of a list (_unnumbered_entries' full_names). Given names first
# (natbib's plainnat and abbrvnat): "Michael I Love, Wolfgang Huber, and Simon Anders.", "E. D. Adrian.", "GK Aguirre,
# MG Mattar"; the first author's surname is the word before the ",", " and" or ".". Surname first with the given name in
# full (Chicago): "Ajina, Sara, Franco Pestilli", "Button, Julie E., and Rachel J. Dutton.", "Amarasekare, Priyanga (2003)",
# "Bershtein, Shimon et al. (2006)".
_GIVEN = rf"(?:[A-Z](?:{_L})*[a-z](?:{_L})*(?:-[A-Z](?:{_L})+)?|[A-Z]\.(?:\s?-?[A-Z]\.)*|[A-Z]{{1,3}})"
_GIVEN_FIRST = re.compile(rf"(?:{_GIVEN}\s+){{1,3}}(?P<surname>(?:{_PARTICLES}\s+)*[A-Z\ufffd](?:{_L}|['’\-])*[a-z]"
                          rf"(?:{_L}|['’\-])*)(?=,\s+(?:[A-Z]|et al)|\s+and\s|\.\s|\.$)")
_SURNAME_GIVEN = re.compile(rf"(?:{_PARTICLES}\s+)*[A-Z\ufffd](?:{_L}|['’\-])+(?:\s[A-Z](?:{_L}|['’\-])+)?,\s+"
                            rf"[A-Z](?:{_L})*[a-z](?:{_L})*(?:\s+[A-Z]\.)*(?=,|\s+and\s|\s+et\s+al|\s+\(|\.\s)")


# natbib's apalike-style label before an entry, "[Akerboom et al., 2012] Akerboom, J., Chen, T.-W.,": its year is not
# the entry's (which comes after the authors), so it goes (bioRxiv 085555v1, 259077v1, 312926v1)
_YEAR_LABEL = re.compile(rf"^\[[A-Z][^\]\n]{{0,80}}?(?<![\d/.]){_YEAR}[a-z]?\]\s*(?=[A-Z])")


def _unnumbered_entries(references_raw: str, full_names: bool = False) -> List[str]:
    """Split an unnumbered (author-year) reference list into entries. Each entry is a hanging
    indent in the PDF, lost in the markdown, so a wrapped line and a new entry look alike. A line
    starts an entry if it begins with an author ("Surname, I." / "Surname IJ,") or an organisation
    with the year, and the entry so far already holds its year: a wrapped author list
    ("Passerini, L., Steiner, T. S.,") comes before the year. A label "[Smith et al., 2012]" goes (_YEAR_LABEL).

    full_names: also an author with the given name in full, first ("Michael I Love, Wolfgang", not a taxon's "Alaria
    Schrank, 1788") or after the surname ("Ajina, Sara,", after a line ending as an entry does); lines with no letter
    or digit are left out (Paperpile's zero-width spaces and "__" between entries). A second reading, kept when it
    finds more citations (extract_citations): a wrapped title line "Nature Genetics, Volume" looks like an author."""
    lines = [l.strip() for l in references_raw.split('\n')]
    entries: List[str] = []
    for line in lines[1:]:  # the heading
        line = re.sub(r'^[#*_]+\s*|[*_]+$', '', line.replace('\u200b', '') if full_names else line).strip()
        line = _YEAR_LABEL.sub('', line)
        if not line or re.fullmatch(r'[-_]{3,}', line) or full_names and not re.search(r'[^\W_]', line):
            continue
        cur = entries[-1] if entries else ''
        if not entries or (_ENTRY_YEAR.search(cur)
                           and (_AUTHOR_START.match(line)
                                or full_names and _GIVEN_FIRST.match(line)
                                or (_ORG_START.match(line) or full_names and _SURNAME_GIVEN.match(line))
                                and re.search(r'[.\d)>]$', cur))):
            entries.append(line)
        else:
            entries[-1] = cur + '\n' + line
    return entries


def _norm(text: str) -> str:
    """Lowercase letters only, accents dropped, for comparing names. Spacing accents and the
    replacement character go too: "Ho¨per" in the list and "Ho\ufffdper" in the text are both "hoper"."""
    text = unicodedata.normalize('NFKD', _SPACING_ACCENTS.sub('', text).replace('\ufffd', '').replace('\u0131', 'i'))
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' ' + ' '.join(re.findall(r'[^\W\d_]+', text.lower())) + ' '


@dataclass
class _AuthorYear:
    surname: str   # normalised, " van steensel "
    authors: str   # normalised text before the year: every author's name
    year: str      # "2010"
    suffix: str    # "a" in 2010a, else ""
    n_authors: int  # surnames before the year, 0 if none counted (all capitals)


def _author_year_key(entry: str, full_names: bool = False) -> Optional[_AuthorYear]:
    m = _ENTRY_YEAR.search(entry)
    if not m:
        return None
    head = entry[:m.start()]
    s = _AUTHOR_START.match(entry)
    given = full_names and not s and _GIVEN_FIRST.match(entry)
    if s:
        surname = re.split(r',|\s+[A-Z]{1,3}(?=,|\.|\s+\(|\s*$)', s.group(0))[0]
    elif given:
        surname = given.group('surname')
    else:
        # an organisation: its name up to the year
        surname = re.split(r'[.,(]', head)[0]
    # One capitalised word with a lowercase letter per author: "Akalal, D. B., D. Yu, and
    # R. L. Davis" → 3; initials don't count
    n_authors = len(re.findall(r"[A-Z][\w'’\-]*[a-z]", head))
    return _AuthorYear(_norm(surname), _norm(head), m.group(1), m.group(2), n_authors)


def _name_in(surname: str, nwin: str) -> bool:
    """Is the normalised surname in the normalised window? A spacing accent can leave a space in
    one of them and not the other ("Ho¨ per" in the list, "Ho¨per" in the text), so the surname's
    words joined also match one word, or two adjacent ones joined."""
    if surname in nwin:
        return True
    joined, words = surname.replace(' ', ''), nwin.split()
    return any(joined in (a, a + b) for a, b in zip(words, words[1:] + ['']))


# A year in running text, with suffixes: "2010", "2010a", "2015a,b", "2015a, b"
_TEXT_YEAR = re.compile(rf"(?<![\d/.\-])({_YEAR})((?:[a-z](?![a-z]))(?:\s*,\s*[a-z](?![a-z\d]))*)?(?![\d])")
# Back to the previous year at most this far for the author names
_AUTHOR_WINDOW = 100


def _author_year_refs(sentence: str, index: List[Optional[_AuthorYear]]) -> List[int]:
    """Reference numbers (1-based positions in the list) of the author-year citations in a
    sentence. Each year in the text is matched to the entries of that year whose first author's
    surname stands in the text just before it, back to the previous year: "(Smith et al., 2019;
    Lee and Park, 2020a)", "Smith et al. (2019) showed", "Smith et al. 2019". The names are read
    after the last ";" or "(" when there are any, and the first author is the earliest of them
    ("de Reus and van den Heuvel 2013"). A year with no name before it ("Caskey et al., 2015,
    2017") takes the previous year's names. Ties are broken by an initial ("Chen L. et al."),
    the other names ("Lee and Park") and the author count ("et al." is three or more).

    Returns (reference number, marker) pairs; the marker is the citation's text from the first
    author to the year, "Smith et al., 2019" or "Smith et al. (2019)", and only the year for a bare
    year ("2017")."""
    refs: List[tuple] = []
    prev_end, prev_names = 0, ''
    for m in _TEXT_YEAR.finditer(sentence):
        ws = max(prev_end, m.start() - _AUTHOR_WINDOW)
        window = sentence[ws:m.start()]
        cut = max(window.rfind(';'), window.rfind('('))
        names, names_at = window[cut + 1:], ws + cut + 1
        if not re.search(rf'(?:{_L}){{2}}', names):
            names, names_at = (window, ws) if re.search(rf'(?:{_L}){{2}}', window) else (prev_names, None)
        # a name hyphenated at a line break: "Rubi- now et al."
        nnames = _norm(re.sub(r'(?<=[a-z])- (?=[a-z])', '', names))
        expected = 3 if 'et al' in names else 2 if re.search(r'\band\b|&', names) else 1
        suffixes = re.findall(r'[a-z]', m.group(2) or '') or ['']
        found = []
        for suffix in suffixes:
            cands = [(i, k) for i, k in enumerate(index, 1)
                     if k and k.year == m.group(1) and (k.suffix == suffix or not suffix)]
            named = [(i, k) for i, k in cands if _name_in(k.surname, nnames)]
            if len(named) > 1:
                def fit(ik):
                    k = ik[1]
                    first = -nnames.find(k.surname) if k.surname in nnames else -len(nnames)
                    others = sum(f' {w} ' in k.authors for w in nnames.split()
                                 if len(w) > 2 and w not in ('and', 'et', 'al') and f' {w} ' not in k.surname)
                    # "Chen L. et al., 2017" among several Chen 2017: the initial after the surname
                    initial = sum(k.authors.startswith(f'{k.surname}{w} ') for w in nnames.split() if len(w) == 1)
                    count = bool(k.n_authors) and min(k.n_authors, 3) == expected
                    return first, 2 * initial + others + count
                best = max(map(fit, named))
                named = [ik for ik in named if fit(ik) == best][:1]
            found += named
        if found:
            refs += [(i, _marker(sentence, names, names_at, k.surname, m))
                     for i, k in found if i not in {r for r, _ in refs}]
        prev_end, prev_names = m.end(), names
    return refs


def _marker(sentence: str, names: str, names_at: Optional[int], surname: str, year: re.Match) -> str:
    """The citation's text in the sentence: from the first author's surname in `names` (which
    starts at names_at) to the end of the year, with the ")" of "Smith et al. (2019)"."""
    end = year.end()
    if names_at is None:  # a bare year after another citation
        return sentence[year.start():end]
    # the first word from which the names begin with the surname, else the first letter
    off = next((w.start() for w in re.finditer(r'\S+', names) if _norm(names[w.start():]).startswith(surname)),
               None)
    if off is None:
        off = re.search(rf'(?:{_L})', names).start()
    text = sentence[names_at + off:end]
    if text.count('(') > text.count(')') and sentence[end:end + 1] == ')':
        text += ')'
    return text.strip()


# ---------------------------------------------------------------------------
# Markdown stripper
# ---------------------------------------------------------------------------

def strip_markdown(text: str) -> str:
    """Remove markdown formatting from body text, preserving [N] citation markers."""
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*{1,3}([^*\n]+)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,2}([^_\n]+)_{1,2}', r'\1', text)
    text = re.sub(r'^[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Non-breaking and Unicode hyphens, in "[[3‑5]]" as in "COVID‑19".
    text = text.replace('\u2011', '-').replace('\u2010', '-')
    # pymupdf4llm renders a superscript "11–14" as [11][–][14] and "1,37–39" as
    # [1][,][37][–][39]: merge back into one marker. Needs a number on both sides, so
    # exponents like s[−][1] are left alone.
    text = re.sub(r'(?<=\d)\]\[([–\-−,])\]\[(?=\d)', lambda m: '–' if m.group(1) in '–-−' else ',', text)
    return text.strip()


# ---------------------------------------------------------------------------
# Paragraph and sentence extractor
# ---------------------------------------------------------------------------

# Matches [1], [1,2], [1 2], [1-4], [1–4], [1, 2, 3], [17 18], [40–42], [1,3-5], [3 ]
# Space-separated refs (e.g. [17 18]) are common in pymupdf4llm output.
# The negative lookahead (?![A-Za-z]) excludes affiliation superscripts like
# [1]Department or [2]Institute where the bracket is glued directly to a word.
# \ufffd covers the en-dash decoded as a Unicode replacement char in some PDFs.
# The alternation also covers (N) and (N, M) parenthesis style (common in Nature/Springer).
# The (?<![A-Za-z(]) lookbehind on the paren variant excludes "(Figure 1)" false positives.
# A paren marker may be followed by a word ("NK cells (12, 13) and the only…"); number ranges
# in parens that are not citations ("RBD (318–514)") are dropped by _expand_marker's max_ref.
# A bracket-encoded superscript sign; \ufffd and { are minus signs some PDFs mangle, / is in
# knockouts ("Cox6a2[2][/][2]").
_SIGN = r'\[[-−–+/{\ufffd]\]'
_SIGN_BEFORE_RE = re.compile(_SIGN + '$')
_SIGN_AFTER_RE = re.compile(_SIGN)
# A one- or two-letter token ending the text before a marker: a unit or symbol with an exponent.
_EXPONENT_BASE_RE = re.compile(r'(?<![^\W\d_])[^\W\d_]{1,2}$')

_MARKER_RE = re.compile(
    r'\[\s*(\d+(?:[\s,–\-\ufffd]+\d+)*)(?:\s+\]|\](?![A-Za-z]))'
    r'|(?<![A-Za-z(])\((\d{1,3}(?:\s*[,;–\-]\s*\d{1,3})*)\)'
    # PNAS-style superscripts rendered with mandatory spaces inside parens: ( 3, 24, 28 )
    # The leading/trailing space reliably distinguishes these from prose parens like (101).
    r'|(?<![A-Za-z])\(\s+(\d{1,3}(?:[\s,;–\-]+\d{1,3})*)\s+\)'
)


# Markers of a kind (bracket / paren) cited in under this share of a paper's citing sentences
# are not citations.
MINORITY_SHARE = 0.2

# A '#' line with at most this many words (marker included) is a heading, longer is prose.
_HEADING_MAX_WORDS = 12

_ABBREV_RE = re.compile(
    r'\b(et al|Fig|Figs|No|Vol|pp|cf|vs|i\.e|e\.g|Dr|Prof|approx|Eq|Eqs|Sec|Tab|Ref|ref)\.'
)


def _split_sentences(text: str) -> List[str]:
    """Split a paragraph into individual sentences.

    Masks common abbreviation periods (et al., Fig., i.e., etc.) before
    splitting so they don't trigger false sentence boundaries.

    Also handles the ".[N]" citation format used by some journals (e.g. Lancet)
    where markers appear after the sentence-ending period:
      "condition.[2] New sentence." → two sentences, and "crisis.(1) The disease" likewise
    """
    masked = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + '\x00', text)
    # Mark .[citation] sentence boundaries with a split token so the main
    # split pattern can handle them.  Must run before the main split.
    masked = re.sub(
        r'(?<=[.!?])(\s*(?:\[[\d,\s–\-]+\]|\([\d,\s–\-]+\))+)\s+(?=[A-Z])',
        lambda m: m.group(1) + '\x01',
        masked,
    )
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])|\x01', masked)
    return [p.replace('\x00', '.').strip() for p in parts if p.strip()]


def _expand_marker(inner: str, max_ref: Optional[int] = None) -> List[int]:
    """Expand '1,2,3', '1 2', '1-4', '1–4', '17 18' into a list of ints.

    max_ref: the highest number in the reference list. A part pointing past it is not a
    citation and is dropped: a range "(318–514)" whole, a number "1517" (15–17 with the dash
    lost) alone, keeping the rest of "[12, 1517, 54]".

    Also handles \ufffd (Unicode replacement char) as a range separator — some
    PDFs encode the en-dash as an undecodable byte that pymupdf emits as \ufffd.
    """
    refs = []
    # A space beside a range's dash: "3– 5".
    inner = re.sub(r'\s*([–\-\ufffd])\s*', r'\1', inner)
    for part in re.split(r'[\s,]+', inner.strip()):
        part = part.strip()
        if not part:
            continue
        range_m = re.match(r'(\d+)\s*[–\-\ufffd]\s*(\d+)$', part)
        if range_m:
            part_refs = list(range(int(range_m.group(1)), int(range_m.group(2)) + 1))
        elif part.isdigit():
            part_refs = [int(part)]
        else:
            continue
        if not (max_ref and part_refs and part_refs[-1] > max_ref):
            refs.extend(part_refs)
    return refs


def _enumeration(sentence: str) -> set:
    """Start offsets of the "(1) dose and (2) timing" run of a sentence: two or more single numbers
    counting up from 1, each after a space and before a word. Citations glue to a word or
    punctuation ("Diener (1), Singh (2)", "crisis.(1) The")."""
    starts = []
    for m in _MARKER_RE.finditer(sentence):
        if (m.group(2) == str(len(starts) + 1) and not sentence[max(m.start() - 1, 0):m.start()].strip()
                and re.match(r'\s+[^\W\d_]', sentence[m.end():])):
            starts.append(m.start())
    return set(starts) if len(starts) >= 2 else set()


def _false_marker(sentence: str, m: re.Match) -> Optional[str]:
    """Name of the rule that rejects a _MARKER_RE match in `sentence` as a citation, or None."""
    pre = sentence[:m.start()].rstrip()
    inner = m.group(1) or m.group(2) or m.group(3)
    # Brackets preceded by a standalone number are IQR/CI notation ("median 3 [1–7]").
    # Digits that are part of a word/abbreviation like "COVID-19" or "SARS-CoV-2" are fine —
    # check what precedes the digit sequence.
    # 10[6] glued to its base, as in "1 µg/10[6] cells": a power of ten.
    if m.group(1) and pre == sentence[:m.start()] and re.search(r'(?<![\w.-])10$', pre):
        return "power_of_ten"
    if pre and pre[-1].isdigit():
        j = len(pre) - 1
        while j > 0 and pre[j - 1].isdigit():
            j -= 1
        # A year or a single [N] after the number is a citation: "in June 2020 [66]", "#13316[55]".
        year = re.fullmatch(r'(?:1[89]|20)\d\d', pre[j:])
        if not (j > 0 and (pre[j - 1].isalpha() or pre[j - 1] in '-/_·.')) and not (
                year or (m.group(1) and m.group(1).isdigit())):
            return "number_before"
    if m.start() in _enumeration(sentence):
        return "enumeration"
    # Paren-style markers followed by ", <digit>" are scale labels like
    # "severity intensity (1–10), 6.00".
    if m.group(1) is None and re.match(r',\s*\d', sentence[m.end():]):
        return "scale_label"
    # [N] next to a bracket-encoded superscript sign: s[−][1] = s⁻¹, Ca[2][+] = Ca²⁺.
    if _SIGN_BEFORE_RE.search(pre) or _SIGN_AFTER_RE.match(sentence[m.end():]):
        return "superscript_sign"
    # [N] with N≤3 preceded by a lone uppercase letter: R[2] = R², Z[2]; "vitamin D[23]" cites.
    # Only fires when the char before the letter is non-alpha (not mid-word).
    if (inner.isdigit() and int(inner) <= 3
            and pre and pre[-1].isupper() and (len(pre) < 2 or not pre[-2].isalpha())):
        return "capital_letter"
    # [N] with N≤3 glued to a short lowercase-ending token: kg/m[2], mm[2], χ[2], r[2], Ca[2].
    # A citation sits after a word or "et al[3]".
    if (m.group(1) and inner.isdigit() and int(inner) <= 3 and pre == sentence[:m.start()]
            and _EXPONENT_BASE_RE.search(pre) and pre[-1].islower() and not pre.endswith('al')):
        return "unit_exponent"
    return None


def _page_line_key(block: str) -> Optional[str]:
    """A short one-line block with its digits removed, so page headers on different pages match."""
    if '\n' in block or len(block) >= 100:
        return None
    return re.sub(r'[\d\s]+', ' ', block).strip() or None


def _paragraphs(body: str) -> List[str]:
    """Split the body into paragraphs, re-joining the ones a page or column break cut mid-sentence."""
    # Hyphenated line breaks: "SARS-Co-\nV-2" → "SARS-CoV-2".
    body = re.sub(r'(\w)-\n(\w)', r'\1-\2', body)
    # Separator rules ("-----") that pymupdf4llm emits at page and column breaks.
    body = re.sub(r'^[ \t]*[-_]{3,}[ \t]*$', '', body, flags=re.MULTILINE)
    # A soft hyphen where a word was broken at a line end, a column or a page ("psycho\xad\n\nlogical factors"): the
    # word joined. At a block's end the sentence's second half was a paragraph of its own (a claim opening "logical
    # factors"); inside one the claim showed "psycho logical" (5 and 25 papers in the jobs to 2026-11-26). Across blocks
    # only onto a lowercase word: a running header there ("Endoplasmic Reticulum Stress ... 359") is not the word's end.
    body = re.sub(r'(?<=[^\W\d_]|-)\xad(?:[ \t]*\n?[ \t]*(?=[^\W_])|\s*(?=[a-z0-9]))', '', body)
    blocks = [p.strip() for p in re.split(r'\n[ \t]*\n', body) if p.strip()]
    # Running headers / footers ("2 Journal of Nutrition and Metabolism", "… Metabolism 5"):
    # short one-line blocks that recur, page numbers aside, 3+ times. They sit between the halves
    # of a sentence broken by the page.
    recurring = Counter(_page_line_key(b) for b in blocks)
    paragraphs: List[str] = []
    for p in blocks:
        if _page_line_key(p) and recurring[_page_line_key(p)] >= 3:
            continue
        prev = paragraphs[-1] if paragraphs else ''
        # never onto a heading that stands alone ("##### Acknowledgments"); a stray '#' line
        # ending a longer block ("will be diag\n# M") is an artefact and gets dropped later
        heading = prev.startswith('#') and '\n' not in prev
        if prev and not heading and (
                # A paragraph never starts with a citation marker: one that does was pushed over
                # a break ("…tumor cell lines\n\n[7, 8]. After…").
                re.match(r'\[\d', p)
                # A lowercase continuation (markdown emphasis aside) after a block without final
                # punctuation ("…tolerance and post\n\nexertional malaise…").
                or (re.search(r'[A-Za-z0-9,;\])]$', prev) and re.match(r'[_*]*[a-z]', p))
                # A bracket marker split by the break ("…have emerged [26–\n\n32].").
                or re.search(r'\[[\d,\s–\-]*$', prev)
                # An author-year group split by the break ("(Braden et al., 1995;\n\nYokota et
                # al., 2003)"): a paragraph doesn't end inside parentheses.
                or (re.search(r'[A-Za-z0-9,;]$', prev) and prev.count('(') > prev.count(')'))):
            paragraphs[-1] = prev + ' ' + p
        else:
            paragraphs.append(p)
    return paragraphs


def _drop_heading_lines(raw_para: str) -> str:
    """pymupdf4llm marks headings with '#', but also prose set in a larger or bold font
    (whole paragraphs, page-top fragments) and glues headings to the paragraph below.
    Drop the short '#' lines (titles, section headings); keep long ones as text, and ones
    in lowercase ending a sentence, the second half of one broken by a page ("###### high as
    70% [40]."; "#### eQTL analysis" is a heading)."""
    return '\n'.join(line for line in raw_para.split('\n')
                     if not (line.startswith('#') and len(line.split()) <= _HEADING_MAX_WORDS
                             and not re.match(r'#+\s+[a-z].*[.!?]\W*$', line)))


def _author_block(raw_para: str) -> bool:
    """Author/affiliation paragraphs, whose superscripts are affiliations, not citations.
    PLOS: orcid.org links or ☯ equal-contribution marker. Nature: ✉ (U+2709) marks the
    corresponding author. Others: ≥3 bracket markers in a proper-noun list, where lowercase words
    are only the odd "and", "van", "de" (< 20% of words); prose citing 3 refs is mostly lowercase."""
    if 'orcid.org' in raw_para or '☯' in raw_para or '✉' in raw_para:
        return True
    bracket_markers = re.findall(r'\[\d+(?:[,\s–\-�]+\d+)*\]', raw_para)
    lowercase_words = re.findall(r'\b[a-z]{2,}\b', raw_para)
    return len(bracket_markers) >= 3 and len(lowercase_words) < 0.2 * len(raw_para.split())


def extract_citations_by_paragraph(body: str, max_ref: Optional[int] = None,
                                   author_year: Optional[List[Optional[_AuthorYear]]] = None) -> List[Citation]:
    """
    Splits the raw body into paragraphs (_paragraphs re-joins the ones broken by a page) BEFORE
    stripping markdown, so heading lines and author blocks can be dropped — they carry
    affiliation markers, not citations. Each kept paragraph is then markdown-stripped and split
    into sentences; the sentence containing the marker is the Citation.claim.

    max_ref: the highest number in the reference list; a marker pointing past it is not a
    citation ("RBD (318–514)", "serine[473]" in a paper with 60 references).

    author_year: the author-year keys of an unnumbered reference list, in list order; the
    sentence's citations are then found by _author_year_refs instead of numbered markers.

    One Citation per (ref_number, sentence): a sentence citing a reference twice gives one,
    every sentence citing it gives its own.
    """
    raw_paragraphs = _paragraphs(body)

    citations = []
    kinds: List[str] = []  # numbered citations: the marker kind of each, 'bracket' or 'paren'
    sentences_of: Counter = Counter()  # sentences citing with each kind
    for raw_para in raw_paragraphs:
        raw_para = _drop_heading_lines(raw_para)
        if not raw_para.strip():
            continue
        # Skip bold ALL-CAPS section headers (e.g. **INTRODUCTION**, **METHODS**)
        # that some PDF extractors emit without a leading # marker.
        if re.match(r'^\*{1,3}[A-Z][A-Z\s\-/]{2,}\*{1,3}$', raw_para.split('\n')[0]):
            raw_para = re.sub(r'^\*{1,3}[A-Z][A-Z\s\-/]{2,}\*{1,3}\n', '', raw_para)
            if not raw_para.strip():
                continue
        if _author_block(raw_para):
            continue

        para = strip_markdown(raw_para)
        if not para:
            continue

        before = None   # the paragraph's previous sentence, whether it cites or not
        for sentence in _split_sentences(para):
            # Normalize soft line breaks from PDF layout to spaces.
            sentence = re.sub(r'[ \t]*\n[ \t]*', ' ', sentence)
            prev, before = before, sentence

            # Strip citation markers to assess the claim text quality.
            claim_text = _MARKER_RE.sub('', sentence).strip()
            claim_text = claim_text.strip('.,;:()')
            # Skip sentences that are just bare citation markers with no claim text.
            # e.g. "[32–34]." or "[1, 2]." with nothing else.
            if len(claim_text) < 10:
                continue
            # Skip sentences with no real words — pure numeric/statistical table rows.
            # e.g. "69.0 (3-188)[120] 65.5 (17-165)[121]" after marker removal has
            # no 2+ consecutive alpha chars. Any real prose sentence has at least one word.
            if not re.search(r'[a-zA-Z]{2,}', claim_text):
                continue
            if author_year is not None:
                citations += [Citation(ref_number=n, claim=sentence, marker=marker, prev_sentence=prev)
                              for n, marker in _author_year_refs(sentence, author_year)]
                continue
            seen: set = set()
            for m in _MARKER_RE.finditer(sentence):
                if _false_marker(sentence, m):
                    continue
                kind = 'bracket' if m.group(1) else 'paren'
                nums = _expand_marker(m.group(1) or m.group(2) or m.group(3), max_ref)
                if any(n < 1 for n in nums):
                    continue  # ref numbers start at 1: an interval or range, "[0,1]", "(0–16)"
                for ref_num in nums:
                    if ref_num not in seen:
                        seen.add(ref_num)
                        citations.append(Citation(ref_number=ref_num, claim=sentence, prev_sentence=prev))
                        kinds.append(kind)
            sentences_of.update(set(kinds[len(kinds) - len(seen):]))

    # A paper cites in one style: in one citing "[12]", a "(1)" is an enumeration, equation or
    # sample number; in one citing "(12)", a "[2]" is an exponent ("m[2]", "χ[2]").
    # Counted in sentences, so a table row of "(1086) (92) (13)" counts once.
    minority = {k for k in sentences_of if sentences_of[k] < MINORITY_SHARE * sum(sentences_of.values())}
    return [c for c, k in zip(citations, kinds) if k not in minority] if kinds else citations


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def extract_citations(body: str, references_raw: str) -> tuple:
    """(citations, refs) of a paper: numbered or author-year, whichever reading finds the citations."""
    refs = parse_reference_list(references_raw)
    # The list read by position, a second time with full names when they split it otherwise (_unnumbered_entries):
    # the reading that finds more author-year citations is kept, the first on a tie.
    lists = [_unnumbered_entries(references_raw)]
    full = _unnumbered_entries(references_raw, full_names=True)
    if full != lists[0]:
        lists.append(full)
    entry_readings = []
    for k, entries in enumerate(lists):
        keys = [_author_year_key(e, full_names=k == 1) for e in entries]
        entry_readings.append((extract_citations_by_paragraph(body, author_year=keys),
                               {i: _ref_entry(e) for i, e in enumerate(entries, 1)}))   # by position in the list
    by_entries, entry_refs = max(entry_readings, key=lambda r: len(r[0]))
    if len(entry_refs) > 2 * len(refs):
        # An unnumbered list: author-year citations, numbered by position in the list. A body that
        # cites the alphabetical list by number instead finds few author-year citations (number
        # ranges like "severe (3–8), moderate (9–12)" alone can outnumber real author-year ones).
        numbered = extract_citations_by_paragraph(body, max_ref=len(entry_refs))
        return (numbered if len(by_entries) < 0.2 * len(numbered) else by_entries), entry_refs
    citations = extract_citations_by_paragraph(body, max_ref=max(refs, default=None))
    # The other way round: a body that cites by author and year finds few numbered citations. Its list is numbered and
    # alphabetical ("1. Barnes D. (2002) …"), or unnumbered with numbers that are not entry numbers after it: figure
    # axes and table rows read as entries ("1 Antin Whole embryo 35"). Read by the numbered entries or by position,
    # whichever finds more (bioRxiv 10k: 24 manuscripts read as numbered, most of their citations lost).
    readings = []
    if refs:
        index = [_author_year_key(refs[n].ref_text or "") if n in refs else None for n in range(1, max(refs) + 1)]
        readings.append((extract_citations_by_paragraph(body, author_year=index), refs))
    if entry_refs:
        readings.append((by_entries, entry_refs))
    author_year = max(readings, key=lambda r: len(r[0]), default=([], refs))
    return author_year if len(citations) < 0.2 * len(author_year[0]) else (citations, refs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def extract_to_json(target: str, out_path: str = "out_citations.json") -> dict:
    """Phase 1: citations and references of the paper at target (see pdf_extract.extract_paper), written to out_path."""
    from pdf_extract import extract_paper
    import time
    t_total = time.time()

    print(f"Extracting text from: {target}")
    t0 = time.time()
    paper = extract_paper(target)
    print(f"  paper→text:  {time.time()-t0:.1f}s")   # for a PMCID, DOI or URL, the download too
    print((f"Pages: {paper.page_count} | " if paper.page_count else "") + f"Body: {len(paper.body)} chars | "
          f"References found: {bool(paper.references_raw)}")

    t0 = time.time()
    citations, refs = extract_citations(paper.body, paper.references_raw)
    # the references as read, numbered or author-year
    print(f"  refs and citations: {time.time()-t0:.1f}s  ({len(refs)} refs | "
          f"DOI: {sum(1 for r in refs.values() if r.doi)} | "
          f"URL: {sum(1 for r in refs.values() if r.url and not r.doi)} | "
          f"text: {sum(1 for r in refs.values() if r.ref_text)})")

    print(f"\nExtracted {len(citations)} citation instances  (total: {time.time()-t_total:.1f}s)\n")
    for c in citations[:5]:
        r = refs.get(c.ref_number)
        loc = f"doi:{r.doi}" if r and r.doi else ("url" if r and r.url else "text-search")
        print(f"  [{c.ref_number}] ({loc}) {c.claim[:120]}")
    if len(citations) > 5:
        print(f"  ... and {len(citations) - 5} more")

    printed = {(r.doi or "").lower() for r in refs.values()}
    out = {
        "source_pdf": str(target),
        # the paper's own DOI, never one its reference list prints: a reference matched to it is a wrong match
        "paper_doi": paper.doi if paper.doi and paper.doi not in printed else None,
        "refs": {
            str(num): {
                "doi": r.doi,
                "url": r.url,
                "ref_text": r.ref_text,
            }
            for num, r in sorted(refs.items())
        },
        "citations": [
            {"ref_number": c.ref_number, "claim": c.claim, **({"marker": c.marker} if c.marker else {}),
             "prev_sentence": c.prev_sentence}   # context for a claim that points back to it (verdict.standalone)
            for c in citations
        ],
        # the citing paper's year, when the input shows it (JATS pub-date); else Phase 2 asks Crossref or takes today's
        "paper_year": paper.year,
        "paper_year_from": "jats" if paper.year else None,
        "body": paper.body,  # the paper's text as extracted: an agent reads around a claim extraction cut or joined
        # the reference list as printed: refs keep only the DOI when there is one, so without this an agent cannot
        # tell a paper's wrong reference from a wrong fetch (pilot 2026-11-02: 2 of 3 papers)
        "references_raw": paper.references_raw,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nFull output written to {out_path}")
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 1: citations and references of a paper -> out_citations.json")
    parser.add_argument("paper", help="PDF path or URL, .docx, .md, JATS .xml, PMCID or DOI")
    extract_to_json(parser.parse_args().paper)
