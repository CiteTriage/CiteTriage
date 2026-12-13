"""
report.py — Generate a human-readable Markdown report from a verify job.

Usage:
    python report.py jobs/job_xxx           # writes jobs/job_xxx/report.md
    python report.py jobs/job_xxx --stdout  # print to stdout instead
    python report.py jobs/job_xxx --compact [--from N]  # short summary for an agent: counts, 10 CHECK citations from the Nth, one line each
    python report.py jobs/job_xxx --citation 12  # one citation in full: the abstract, every passage the model saw,
                                                 # the other references the same sentence cites
    python report.py jobs/job_xxx --lines [--ref N]  # one line per scored citation, all tiers
    python report.py jobs/job_xxx --fetch-trace [--ref N]  # where the fetch time went (waits, hosts, local work)
    python report.py jobs/job_xxx --agent-report "<verdict>" [--k 8]  # agent_report.md from agent_verdicts.jsonl
"""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from fetch_full_text import library_name


# verify_citations.py (verdict.py) gives every checked citation verdict SCORED plus a flag score. The report ranks
# them: at or above read_cut CHECK, below it NO_PROBLEM (abstract-only citations against read_cut_abstract when the job
# has one); the cuts are in the job's config.json, copied from the pair when it ran. Everything without a score is
# NOT_CHECKED, so an unscored citation can never pass. Without read_cut nothing passes and all are ranked under CHECK.
# first_cut in old jobs (the CHECK FIRST tier, dropped 2026-11-07) is ignored.
FIGURE_NOTE_MAX = 0.3
OUTCOME_ORDER = ["CHECK", "NOT_CHECKED", "NO_PROBLEM"]
OUTCOME_LABEL = {"CHECK": "CHECK", "NOT_CHECKED": "NOT CHECKED", "NO_PROBLEM": "NO PROBLEM FOUND"}
NOT_CHECKED_REASON = {"ref_not_found": "reference not found", "no_abstract": "no abstract",
                      "webpage_ref": "web page only", "methods_citation": "methods citation",
                      "not_a_sentence": "not a sentence (a table cell, fragment or author line)",
                      "fragment": "not a sentence by the model's reading (a table row, list item, author line or sentence half)",
                      "error": "error", "not_run": "not run in this job"}
PDF_HELPS = ("no_abstract", "ref_not_found")  # not checked, but a PDF saved in library/ lets them be scored
COMPACT_MAX = 10  # CHECK lines per page of the compact output, whole claim and passage, about 1.2k tokens
OPEN_LIST_MAX = 12  # references with links at the end of the compact output
NO_LIST = "No reference list was found in the paper text."  # the compact output and report.md say it the same way
CHECKED_ON = {"abstract": "checked on abstract only", "webpage": "checked on a web page",
              "full_text": "checked on the full text, no abstract"}

# The older pairs' answers (Kev-4B, d3-nano) shown with a citation to read, as "label P(yes)".
ANSWERS_SHOWN = [("states", "text states it"), ("overstates", "claim stronger than text"),
             ("same_topic", "same subject")]

# The SemanticCite checker's verdicts, in job dirs from before 2026-10-29: these keep their own layout.
VERDICT_ORDER = ["UNSUPPORTED", "PARTIALLY_SUPPORTED", "UNCERTAIN", "SUPPORTED", "skipped"]

VERDICT_LABEL = {
    "SUPPORTED":           "SUPPORTED",
    "PARTIALLY_SUPPORTED": "PARTIALLY SUPPORTED",
    "UNSUPPORTED":         "UNSUPPORTED",
    "UNCERTAIN":           "UNCERTAIN",
    "skipped":             "SKIPPED",
}

PARTIAL_TYPE_LABEL = {
    "extrapolation": "EXTRAPOLATION",
    "reframing":     "reframing",
}


def _wrap(text: str, width: int = 120) -> str:
    """Hard-wrap long text at word boundaries."""
    if len(text) <= width:
        return text
    lines, line = [], []
    for word in text.split():
        if sum(len(w) + 1 for w in line) + len(word) > width:
            lines.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append(" ".join(line))
    return "\n".join(lines)


def _figure_missing(r: dict) -> bool:
    """A number in the claim is not in the text read, so a citation a reader opens says so. It does not change the tier: as a
    gate it did no better than a stricter cut (ROADMAP "Improvement loop, session 2"). Not for claims read as methods or table
    rows ("Python 3.0", "Clustering 16 (31 %)"), which were two thirds of these on real papers."""
    answers = r.get("kev") or {}
    return bool(r.get("missing_numbers")) and answers.get("methods_claimonly", 0) < FIGURE_NOTE_MAX and answers.get("category_claimonly", 0) < FIGURE_NOTE_MAX


def _cited_with(r: dict) -> str:
    n = r["cited_with"]
    return f"Cited together with {n} other reference{'s' if n > 1 else ''}"


def _abstract_only(r: dict) -> bool:
    return r.get("source") == "abstract"


@lru_cache(maxsize=None)
def _pair(name: str) -> dict:
    path = Path(__file__).parent / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _calibration(config: dict):
    """The job's calibration: copied into its config.json when it ran, else (a job from before) the pair file's that the
    config names; None for pairs without one and for the readout scorer."""
    if "calibration" in config:
        p = config
    elif config.get("scorer", "stock") == "stock" and config.get("params"):
        p = _pair(config["params"])
    else:
        return None
    return p if p.get("calibration") and p.get("calibration_abstract") else None


def chance(r: dict, config: dict):
    """What a reader is shown for a scored citation: the chance it is inaccurate. The raw score (the model's P(yes))
    through the job's calibration, a logistic fit of the human labels on logit(score), fitted apart for the citations
    read on the abstract only (the abstract-only list) and the rest. None without a calibration: the raw score is shown.
    Tiers stay on the raw score and its cuts; the fit is monotone, so the order within one kind of read is the same."""
    cal, s = _calibration(config), r.get("flag_score")
    if cal is None or s is None:
        return None
    a, b = cal["calibration_abstract" if _abstract_only(r) else "calibration"]
    s = min(max(s, 1e-6), 1 - 1e-6)
    return 1 / (1 + math.exp(-(a + b * math.log(s / (1 - s)))))


def _value(r: dict) -> float:
    """What lists sort by: the shown chance, else the raw score."""
    return r["_chance"] if r.get("_chance") is not None else r["flag_score"]


def _outcome(r: dict, read_cut, read_cut_abstract=None) -> str:
    """Where one result goes, by the rule of _outcomes."""
    if r.get("flag_score") is None or r.get("skipped"):
        return "NOT_CHECKED"
    bottom = float("-inf") if read_cut is None else read_cut
    bottom_abstract = bottom if read_cut_abstract is None else read_cut_abstract
    return "NO_PROBLEM" if r["flag_score"] < (bottom_abstract if _abstract_only(r) else bottom) else "CHECK"


def _reason(r: dict) -> str:
    """Why a citation was not checked, in plain words."""
    reason = r.get("skip_reason") or "not scored"
    return NOT_CHECKED_REASON.get(reason.split(":")[0], reason)


def _before_after(r: dict, config: dict) -> tuple:
    """For a citation checked again with a library/ PDF: (before, after) as outcome, score or reason, and what was read."""
    def side(x):
        k = _outcome(x, config.get("read_cut"), config.get("read_cut_abstract"))
        if k == "NOT_CHECKED":
            return k, _reason(x), ""
        return k, _score_of(x), CHECKED_ON.get(x.get("source"), "checked on the full text")
    return side(r["before_library"]), side(r)


def _before_text(r: dict, config: dict, label: dict) -> str:
    """'was 0.62, CHECK, checked on abstract only' for a citation checked again with its PDF."""
    (k, value, on), _ = _before_after(r, config)
    return f"was {value}, {label[k]}" + (f", {on}" if on else "")


def _rechecked(results: list) -> list:
    """Citations checked again because their reference's PDF was saved in library/, by reference, in citation order."""
    return sorted((r for r in results if r.get("before_library")), key=lambda r: (r["ref_number"], r["citation_index"]))


def _outcomes(results: list, read_cut, read_cut_abstract=None) -> dict:
    """Group citations by outcome. Only a score below the cut passes: read_cut, or for an abstract-only citation
    (source "abstract") read_cut_abstract when the job has one. CHECK holds the full-text citations first, then the
    abstract-only ones (their scores run higher), highest score first in each; NO_PROBLEM highest score first (the
    shown chance, when the job has a calibration: the list mixes both kinds of read)."""
    scored, not_checked = [], []
    for r in results:
        (scored if r.get("flag_score") is not None and not r.get("skipped") else not_checked).append(r)
    scored.sort(key=lambda r: -_value(r))
    passes = lambda r: _outcome(r, read_cut, read_cut_abstract) == "NO_PROBLEM"
    return {"CHECK": sorted((r for r in scored if not passes(r)), key=_abstract_only),   # stable sort
            "NO_PROBLEM": [r for r in scored if passes(r)], "NOT_CHECKED": not_checked}


def _labels(read_cut) -> dict:
    return OUTCOME_LABEL if read_cut is not None else {**OUTCOME_LABEL, "CHECK": "RANKED, CUTOFF NOT SET"}


def _score_note(config: dict) -> str:
    """What a score means: with a calibration, the labelled set's share of inaccurate citations its chances hold for;
    else the pair's bands on the labelled set; empty for jobs from before the bands."""
    cal = _calibration(config)
    if cal:
        return ("Each score is the estimated probability that the citation is inaccurate, calibrated on the "
                "human-labelled citations of the Citation-Integrity dataset.")
    bands = config.get("score_bands")
    if not bands:
        return ""
    rates = " · ".join(f"{lo:g}–{hi:g} {100 * bad:.0f}%" for lo, hi, _, bad in bands if bad is not None)
    return (f"Share bad by score on the labelled set ({100 * config.get('score_bands_bad', 0):.0f}% bad): {rates}; "
            "lower on real papers, which have fewer bad citations.")


def _score(s: float) -> str:
    """A probability as it is, a log-odds (older pairs) with its sign."""
    return f"{s:.2f}" if 0 <= s <= 1 else f"{s:+.2f}"


def _score_of(r: dict) -> str:
    """A scored citation's score as shown: the chance it is inaccurate as a whole percent, else the raw score."""
    return f"{100 * r['_chance']:.0f}%" if r.get("_chance") is not None else _score(r["flag_score"])


def _timing_lines(timing: dict) -> list:
    if not timing:
        return []
    wall = timing.get("total_wall_s", 0)
    return [f"Wall time: {wall/60:.1f} min  |  "
            f"GPU idle: {max(0, timing.get('gpu_idle_est_s', 0)):.0f}s  |  "
            f"avg {timing.get('avg_per_citation_s', 0):.1f}s/citation", ""]


def _read_entry(r: dict, rank: int = None) -> list:
    """A citation to read, in full: claim, answers, notes, closest passages."""
    source = r.get("source", "")
    head = f"#{rank}  ·  " if rank else ""
    lines = [f"#### {head}Citation {r['citation_index'] + 1}"
             f"  score {_score_of(r)}  [{source}]", "", f"> {r.get('claim', '')}", ""]
    answers = r["kev"]
    shown = [f"{label} {answers[q]:.2f}" for q, label in ANSWERS_SHOWN if q in answers]   # the readout scorer has no such answers
    if shown and not (len(shown) == 1 and answers.get("overstates") == r["flag_score"]):   # the one-question score is its answer
        lines.append("Answers: " + " · ".join(shown) + "  ")
    if source == "abstract":
        lines.append(f"*Note: {CHECKED_ON[source]} (full text: {r.get('full_text_status')}).*  ")
    elif source in CHECKED_ON:
        lines.append(f"*Note: {CHECKED_ON[source]}.*  ")
    if r.get("_before"):
        lines.append(f"*Checked again with the PDF saved in library/ ({r['_before']}).*  ")
    if r.get("_flagged"):
        lines.append(f"*The reference is {r['_flagged']} (see Retracted references and notices).*  ")
    if _figure_missing(r):
        lines.append(f"*Not in the text checked: {', '.join(r['missing_numbers'])}.*  ")
    if r.get("cited_with"):
        lines.append(f"*{_cited_with(r)}: it may be unclear which of them supports which part of the claim.*  ")
    if answers.get("methods_claimonly", 0) >= 0.5:
        lines.append("*May be a methods citation (source of a dataset, method or tool).*  ")
    if answers.get("wrong_doc", 0) >= 0.5:  # only in older jobs
        lines.append("*The fetched text may be the wrong document or a page header.*  ")
    if r.get("evidence"):
        lines += ["", "Closest passages in the web page:" if source == "webpage" else "Closest passages in the full text:"]
        lines += [f"- {_wrap(s)}" for s in r["evidence"]]
    return lines + [""]


def _pass_entry(r: dict, rank: int) -> str:
    checked_on = CHECKED_ON.get(r.get("source"))
    note = ((f" · {checked_on}" if checked_on else "")
            + (f" · checked again with its PDF ({r['_before']})" if r.get("_before") else "")
            + (f" · reference {r['_flagged']}" if r.get("_flagged") else ""))
    return f"- #{rank} · Citation {r['citation_index'] + 1} · Ref [{r['ref_number']}] · score {_score_of(r)}{note} · {r.get('claim', '')}"


def _rechecked_entry(r: dict, config: dict, label: dict) -> str:
    (k0, v0, on0), (k1, v1, on1) = _before_after(r, config)
    side = lambda k, v, on: f"{v} {label[k]}" + (f" ({on})" if on else "")
    return f"- Citation {r['citation_index'] + 1} · {side(k0, v0, on0)} → {side(k1, v1, on1)} · {' '.join(r.get('claim', '').split())}"


def _not_checked_entry(r: dict) -> str:
    return f"- Citation {r['citation_index'] + 1} · Ref [{r['ref_number']}] · {_reason(r)} · {r.get('claim', '')}"


def _entry_name(e: dict) -> str:
    return f"doi:{e['doi']}" if e.get("doi") else e.get("url") or e.get("ref_text") or "(empty entry)"


def _uncited_refs(input_data: dict) -> list:
    """Reference entries no extracted citation points to, as "[n] entry" (entries hold a DOI, URL or text)."""
    cited = {c["ref_number"] for c in input_data.get("citations", [])}
    entries = sorted((int(n), e) for n, e in input_data.get("refs", {}).items() if int(n) not in cited)
    return [f"- [{n}] " + _entry_name(e) for n, e in entries]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fetched(job_dir: Path, ref_number: int) -> dict:
    """The fetched abstract record of a reference, {} if there is none."""
    return _json(job_dir / "refs" / f"{ref_number:03d}.json")


def _fulltext(job_dir: Path, ref_number: int) -> dict:
    """The full-text record of a reference, {} if there is none."""
    return _json(job_dir / "fulltext" / f"{ref_number:03d}.json")


def _entry(input_data: dict, ref_number: int) -> dict:
    """The reference's entry as the paper's list gave it."""
    return input_data.get("refs", {}).get(str(ref_number), {})


def _ref_doi(job_dir: Path, input_data: dict, ref_number: int):
    """The fetched record's DOI, else the entry's."""
    return _fetched(job_dir, ref_number).get("doi") or _entry(input_data, ref_number).get("doi")


def _ref_name(job_dir: Path, input_data: dict, ref_number: int) -> str:
    """The fetched title if there is one, else what the paper's reference list gave."""
    return (_fetched(job_dir, ref_number).get("title") or _entry_name(_entry(input_data, ref_number)))[:150]


RETRACTED_BY = {"europepmc": "Europe PMC (PubMed)", "pubmed": "PubMed", "openalex": "OpenAlex"}


def flagged_refs(job_dir: Path, input_data: dict) -> list:
    """Cited references that are retracted, or that are a correction or retraction notice rather than an article, as
    (ref number, name, what), in reference order."""
    cited = {c["ref_number"] for c in input_data.get("citations", [])}
    out = []
    for p in sorted((job_dir / "refs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        n = int(r.get("ref_number") or p.stem)
        if n not in cited:
            continue
        if r.get("retracted"):
            out.append((n, _ref_name(job_dir, input_data, n), f"retracted, per {RETRACTED_BY.get(r['retracted'], r['retracted'])}"))
        elif r.get("notice"):
            a = "an" if r["notice"][0] in "aeiou" else "a"
            out.append((n, _ref_name(job_dir, input_data, n), f"{a} {r['notice']} notice, not the article"))
    return out


def _flagged_lines(job_dir: Path, input_data: dict, results: list) -> list:
    refs = flagged_refs(job_dir, input_data)
    if not refs:
        return []
    by_ref = {}
    for r in results:
        by_ref.setdefault(r["ref_number"], []).append(str(r["citation_index"] + 1))
    lines = [f"## Retracted references and notices ({len(refs)})", "",
             "The paper cites these references, which are marked retracted, or which are a correction or retraction "
             "notice rather than the article (the paper may have meant the article). Citing a retracted paper is not "
             "always an error (the retraction may be the point, or come after the citing paper), but each is worth a "
             "look. Their citations are scored as usual below.", ""]
    lines += [f"- [{n}] {name} · {what} · citation{'s' if len(by_ref.get(n, [])) != 1 else ''} "
              f"{', '.join(by_ref.get(n, []))}" for n, name, what in refs]
    return lines + ["", "---", ""]


def _pmc_page(url: str) -> str:
    """One URL for a PMC article, which Unpaywall and OpenAlex give in several forms."""
    m = re.search(r"/articles/(?:PMC)?(\d+)", url) if "ncbi.nlm.nih.gov" in url else None
    return f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{m.group(1)}/" if m else url


def _reading_links(job_dir: Path, input_data: dict, ref_number: int) -> list:
    """Where a reader can get the full text of a reference the checker could not read, as (label, url): free copies
    first (PMC; Unpaywall's, including publisher pages the checker does not request), then the DOI, a link the paper
    prints, and with neither a Google Scholar search on the title."""
    ft = _fulltext(job_dir, ref_number)
    entry = _entry(input_data, ref_number)
    fetched = _fetched(job_dir, ref_number)
    doi = fetched.get("doi") or entry.get("doi")
    doi_url = f"https://doi.org/{doi}" if doi else None
    free = list(dict.fromkeys(_pmc_page(u) for u in ([ft["pmc_url"]] if ft.get("pmc_url") else []) + ft.get("links", [])))
    links = [("free copy", u) for u in free if u.lower() != (doi_url or "").lower()]
    if doi:   # Unpaywall lists the DOI link itself when the publisher's page is free to read
        links.append(("DOI, free to read" if len(links) < len(free) else "DOI", doi_url))
    if entry.get("url") and entry["url"] not in free:
        links.append(("link in the paper", entry["url"]))
    title = fetched.get("title") or entry.get("ref_text")
    if not links and title:
        links.append(("search", "https://scholar.google.com/scholar?q=" + quote(title[:200])))
    return links


def _library_hint(job_dir: Path, input_data: dict, ref_number: int) -> str:
    """Where to save a copy the reader got by hand, for the next run to find: library/<name>.pdf (library_name: the DOI,
    else a hash of the printed entry)."""
    name = library_name(_ref_doi(job_dir, input_data, ref_number), _entry(input_data, ref_number).get("ref_text"))
    rejected = library_rejected(job_dir, ref_number)
    if rejected:
        return (f"the file saved as library/{rejected['file']} is not this paper (neither its DOI nor its title on the "
                f"first pages), so it was not read: replace it")
    return f"a copy you get: save as library/{name}.pdf" if name else ""


def library_rejected(job_dir: Path, ref_number: int):
    """The library/ file the full-text step looked at and found not to be the reference: {file, size}, or None."""
    return _fulltext(job_dir, ref_number).get("library_rejected")


def _links(links: list, hint: str) -> str:
    return " · ".join([f"{label}: {url}" for label, url in links] + ([hint] if hint else []))


def _links_line(links: list, hint: str = "") -> str:
    return "*Full text not read; open it: " + _links(links, hint) + "*  "


def _group(citations: list, key) -> list:
    """Citations grouped by key, in the order of each group's first citation in `citations`."""
    groups = {}
    for r in citations:
        groups.setdefault(key(r), []).append(r)
    return list(groups.values())


def _by_sentence(citations: list) -> list:
    """Citations grouped by the sentence they sit in, one group per sentence (a sentence citing ten references is read
    once, not ten times)."""
    return _group(citations, lambda r: " ".join(r.get("claim", "").split()))


def _check_sentences(check: list) -> list:
    """CHECK by sentence, highest score first; a sentence goes with its highest-scored citation: full text first, then
    abstract only, as in _outcomes."""
    return sorted(_by_sentence(sorted(check, key=lambda r: -_value(r))), key=lambda s: _abstract_only(s[0]))


def _by_reference(citations: list) -> list:
    """Citations grouped by reference: references by their highest score, given highest score first."""
    return _group(citations, lambda r: r["ref_number"])


ABSTRACT_ONLY_NOTE = ("The full text of these references could not be read, and an abstract rarely holds a claim's detail, "
                      "so they score higher than the full-text ones: check them after those.")


def _read_section(title: str, citations: list, rank: dict, job_dir: Path, input_data: dict) -> list:
    """The full-text citations first, then the abstract-only ones under their own heading."""
    groups = _by_reference(citations)
    lines = [f"## {title} ({len(citations)})", "",
             f"{len(citations)} citation{'s' if len(citations) != 1 else ''} of {len(groups)} "
             f"reference{'s' if len(groups) != 1 else ''}, highest score first.", ""]
    parts = [("", citations)]
    if any(map(_abstract_only, citations)) and not all(map(_abstract_only, citations)):
        parts = [(f"Checked on the full text ({sum(not _abstract_only(r) for r in citations)})", [r for r in citations if not _abstract_only(r)]),
                 (f"Checked on the abstract only ({sum(map(_abstract_only, citations))})", [r for r in citations if _abstract_only(r)])]
    for heading, part in parts:
        if heading:
            lines += [f"**{heading}**" + (f" — {ABSTRACT_ONLY_NOTE}" if "abstract" in heading else ""), ""]
        for group in _by_reference(part):
            count = f"  ·  {len(group)} citations" if len(group) > 1 else ""
            lines += [f"### Ref [{group[0]['ref_number']}]  ·  {_ref_name(job_dir, input_data, group[0]['ref_number'])}{count}", ""]
            n = group[0]["ref_number"]
            links = _reading_links(job_dir, input_data, n) if any(map(_abstract_only, group)) else []
            lines += [_links_line(links, _library_hint(job_dir, input_data, n)), ""] if links else []
            for r in group:
                lines += _read_entry(r, rank[r["citation_index"]])
    return lines + ["---", ""]


def _grouped(results: list, input_data: dict, config: dict) -> tuple:
    """Every citation of the job by outcome, and the total."""
    run = {(r["ref_number"], r["claim"]) for r in results}  # an interrupted job left these out of citations/
    results = results + [{"citation_index": i, "ref_number": c["ref_number"], "claim": c["claim"], "skip_reason": "not_run"}
                         for i, c in enumerate(input_data.get("citations", [])) if (c["ref_number"], c["claim"]) not in run]
    groups = _outcomes(results, config.get("read_cut"), config.get("read_cut_abstract"))
    groups["NOT_CHECKED"].sort(key=lambda r: r["citation_index"])
    return groups, len(results)


def _shown(read_cut) -> list:
    """The outcomes a job can have, for its summary."""
    return [k for k in OUTCOME_ORDER if not (k == "NO_PROBLEM" and read_cut is None)]


def _outcome_lines(results: list, input_data: dict, timing: dict, config: dict, job_dir: Path) -> list:
    """The report body for a verdict.py job: read_cut splits the scored citations."""
    read_cut, read_cut_note = config.get("read_cut"), config.get("read_cut_note")
    label = _labels(read_cut)
    results = [{**r, "_before": _before_text(r, config, label)} if r.get("before_library") else r for r in results]
    flagged = {n: what for n, _, what in flagged_refs(job_dir, input_data)}
    results = [{**r, "_flagged": flagged[r["ref_number"]]} if r["ref_number"] in flagged else r for r in results]
    groups, total = _grouped(results, input_data, config)
    uncited = _uncited_refs(input_data)
    if not input_data.get("refs") and len(groups["NOT_CHECKED"]) == total:   # as compact(): a list would only be read
        # as a substitute for the check
        return [f"**{NO_LIST}** The tool did not work on this paper: {total} citations were found in the text, but "
                f"with no reference entries none could be checked, so there is no ranking. Do not read the citations "
                f"as a substitute.", ""]

    lines = ["## Summary", "", "| Outcome | Count |", "|---|---|"]
    lines += [f"| {label[k]} | {len(groups[k])} |" for k in _shown(read_cut)]
    lines += [f"| **Total** | **{total}** |", ""]
    lines += _timing_lines(timing)

    if read_cut is None:
        lines += ["**The read cutoff is not set** (no `read_cut` in this job's config.json: it ran before the cutoff was set, on other weights), so no citation has passed. "
                  "Citations are ranked, highest flag score first; a high score means \"check this\", not \"wrong\".", ""]
    else:
        lines += [f"How to read this: read {label['CHECK']} from the top and stop when your time runs out; a high score "
                  f"means \"check this\", not \"wrong\". {label['NO_PROBLEM']} means no flag was raised, not that the "
                  f"citation is right: some bad ones are there. {label['NOT_CHECKED']} citations got no check.", ""]
        if read_cut_note:
            lines += [read_cut_note, ""]
    calibrated = _calibration(config) is not None
    at = lambda c, source="": f"{100 * chance({'flag_score': c, 'source': source}, config):.0f}%" if calibrated else f"{c:.2f}"
    cut = "" if read_cut is None else f"; the cutoff is {at(read_cut)}" + (
        f" ({at(config['read_cut_abstract'], 'abstract')} on the abstract only)" if config.get("read_cut_abstract") is not None else "")
    if calibrated:
        lines += [f"Score: from the model's P(yes) that the claim says more than the cited text (the abstract plus the 10 "
                  f"full-text sentences closest to the claim), calibrated on human labels for full-text and abstract-only "
                  f"reads apart{cut}. {_score_note(config)}", "", "---", ""]
    elif config.get("score_bands"):
        lines += [f"Score: the model's P(yes) that the claim says more than the cited text (the abstract plus the 10 "
                  f"full-text sentences closest to the claim){cut}. {_score_note(config)}", "", "---", ""]
    else:
        lines += [f"Flag score: the model's answers on the abstract plus the 10 full-text sentences closest to the claim, "
                  f"combined into the log-odds that the citation is inaccurate{cut}.", "", "---", ""]

    lines += _flagged_lines(job_dir, input_data, results)
    rank = {r["citation_index"]: n for n, r in enumerate(groups["CHECK"] + groups["NO_PROBLEM"], 1)}
    if groups["CHECK"]:
        lines += _read_section(label["CHECK"], groups["CHECK"], rank, job_dir, input_data)
    rechecked = _rechecked(results)
    if rechecked:
        lines += [f"## Checked again with library/ PDFs ({len(rechecked)})", "",
                  "Citations whose reference's PDF was saved in library/ since the first run, before and after it was "
                  "read. They are also in their place above and below.", ""]
        for group in _by_reference(rechecked):
            lines += [f"### Ref [{group[0]['ref_number']}]  ·  {_ref_name(job_dir, input_data, group[0]['ref_number'])}", ""]
            lines += [_rechecked_entry(r, config, label) for r in group] + [""]
        lines += ["---", ""]
    open_refs = _open_refs(groups["CHECK"], groups["NOT_CHECKED"])
    if open_refs:
        lines += [f"## Full text to get ({len(open_refs)})", "",
                  "The full text of these references was not read, the one with most citations at stake first: the "
                  "citations flagged on the abstract only, and those not checked because neither the abstract nor the "
                  "full text was found. A PDF saved in `library/` under the name given is read by every later run.", ""]
        lines += ["- " + _ref_link_line(job_dir, input_data, n, _open_what(f, u)) for n, f, u in open_refs] + ["", "---", ""]
    if groups["NOT_CHECKED"]:
        lines += [f"## {label['NOT_CHECKED']} ({len(groups['NOT_CHECKED'])})", ""]
        lines += [_not_checked_entry(r) for r in groups["NOT_CHECKED"]] + ["", "---", ""]
    if uncited:
        lines += [f"## No citation found in the text ({len(uncited)})", "",
                  "No extracted citation points to these reference entries: they may be uncited in the paper, or "
                  "cited in a place extraction missed.", ""]
        lines += uncited + ["", "---", ""]
    if groups["NO_PROBLEM"]:
        lines += [f"## {label['NO_PROBLEM']} ({len(groups['NO_PROBLEM'])})", ""]
        lines += [_pass_entry(r, rank[r["citation_index"]]) for r in groups["NO_PROBLEM"]] + ["", "---", ""]
    return lines


def _checker_lines(results: list, verdicts: dict, timing: dict) -> list:
    """The report body for a SemanticCite checker job: one section per verdict."""
    groups = {v: [] for v in VERDICT_ORDER}
    for r in results:
        key = r.get("verdict") or ("skipped" if r.get("skipped") else "UNCERTAIN")
        groups[key if key in groups else "skipped"].append(r)
    groups["PARTIALLY_SUPPORTED"].sort(key=lambda r: r.get("partial_type") != "extrapolation")   # then reframings

    lines = ["## Summary", "", "| Verdict | Count |", "|---|---|"]
    total = 0
    for key in VERDICT_ORDER:
        count = verdicts.get(key, len(groups[key]))
        if not count:
            continue
        lines.append(f"| {VERDICT_LABEL[key]} | {count} |")
        kinds = Counter(r.get("partial_type") for r in groups[key]) if key == "PARTIALLY_SUPPORTED" else {}
        if kinds.get("extrapolation") or kinds.get("reframing"):
            lines += [f"| &nbsp;&nbsp;↳ extrapolation | {kinds['extrapolation']} |",
                      f"| &nbsp;&nbsp;↳ reframing | {kinds['reframing']} |"]
        total += count
    lines += [f"| **Total** | **{total}** |", ""] + _timing_lines(timing) + ["---", ""]

    for key in VERDICT_ORDER:
        if not groups[key]:
            continue
        lines += [f"## {VERDICT_LABEL[key]} ({len(groups[key])})", ""]
        for r in groups[key]:
            conf, source = r.get("confidence_score"), r.get("source", "")
            sub = ""
            if key == "PARTIALLY_SUPPORTED" and r.get("partial_type"):
                sub = f"  [{PARTIAL_TYPE_LABEL.get(r['partial_type'], r['partial_type'])}]"
            elif key == "UNCERTAIN" and r.get("uncertain_reason"):
                sub = f"  [{r['uncertain_reason']}]"
            lines += [f"### Citation {r['citation_index'] + 1}  ·  Ref [{r['ref_number']}]"
                      + (f"  conf {conf:.2f}" if conf is not None else "") + (f"  [{source}]" if source else "") + sub,
                      "", f"> {r.get('claim', '')}", ""]
            if r.get("skip_reason"):
                lines.append(f"*Skipped: {r['skip_reason']}*")
            elif r.get("reasoning"):
                if r.get("abstract_verdict") and r["abstract_verdict"] != key:
                    lines.append(f"*Abstract verdict: {r['abstract_verdict']} — escalated to full text*  ")
                lines.append(_wrap(r["reasoning"]))
            lines.append("")
        lines += ["---", ""]
    return lines


def _results(job_dir: Path) -> list:
    """The job's citation results in order, each (and its before_library) with "_chance", the score shown (chance)."""
    cfg = job_dir / "config.json"
    config = json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}
    results = sorted((json.loads(p.read_text(encoding="utf-8")) for p in sorted((job_dir / "citations").glob("*.json"))),
                     key=lambda r: r["citation_index"])
    for r in results:
        for x in (r, r.get("before_library") or {}):
            x["_chance"] = chance(x, config)
    return results


def _input(job_dir: Path) -> tuple:
    return (json.loads((job_dir / "config.json").read_text(encoding="utf-8")),
            json.loads((job_dir / "input.json").read_text(encoding="utf-8")))


def _short(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 1].rstrip() + "…"


def compact(job_dir: Path, start: int = 0) -> str:
    """The summary for an agent: counts, where the rest is, one line per citation to check first, each with its whole
    claim and closest passage (a cut passage cannot be judged). COMPACT_MAX lines from the `start`th (0-based); the
    first page also ends with the references to open."""
    config, input_data = _input(job_dir)
    groups, total = _grouped(_results(job_dir), input_data, config)
    read_cut = config.get("read_cut")
    label = _labels(read_cut)
    top = "CHECK"
    if total and len(groups["NOT_CHECKED"]) == total:   # nothing scored: no ranking to read
        reason = Counter(r.get("skip_reason") for r in groups["NOT_CHECKED"]).most_common(1)[0]
        return (f"{_paper_name(config, input_data)}: {total} citations, none could be checked "
                f"(all NOT CHECKED; most often {reason[0]}, {reason[1]} times)."
                + ("" if input_data.get("refs") else f" {NO_LIST}")
                + f"\nThe tool did not work on this paper, so there is no ranking. Stop and tell the user; do not read the "
                  f"citations as a substitute. Details: python report.py {job_dir}\n")
    lines = [f"{_paper_name(config, input_data)}: {total} citations, "
             + ", ".join(f"{label[k]} {len(groups[k])}" + (f" ({sum(map(_abstract_only, groups[k]))} on the abstract only)"
                                                          if k == top and any(map(_abstract_only, groups[k])) else "")
                         for k in _shown(read_cut)),
             f"Full report: {job_dir / 'report.md'}", f"One citation in full: python report.py {job_dir} --citation N",
             "A high score means \"check this\", not \"wrong\". " + (_score_note(config) + " " if _score_note(config) else "")]
    flagged = flagged_refs(job_dir, input_data) if start == 0 else []
    if flagged:
        lines.append("Retracted references and notices cited (check why the paper cites them): "
                     + "; ".join(f"[{n}] {_short(name, 80)} ({what})" for n, name, what in flagged))
    rechecked = _rechecked(groups["CHECK"] + groups["NO_PROBLEM"] + groups["NOT_CHECKED"]) if start == 0 else []
    if rechecked:
        moves = Counter(tuple(side[0] for side in _before_after(r, config)) for r in rechecked)
        n_refs = len({r['ref_number'] for r in rechecked})
        lines += [f"Checked again with library/ PDFs: {len(rechecked)} citation{'s' if len(rechecked) != 1 else ''} of {n_refs} "
                  f"reference{'s' if n_refs != 1 else ''}; " + ", ".join(f"{label[a]} -> {label[b]} {n}" for (a, b), n in sorted(moves.items())) + ":"]
        lines += [_rechecked_entry(r, config, label).removeprefix("- ") for r in rechecked[:COMPACT_MAX]]
        if len(rechecked) > COMPACT_MAX:
            lines.append(f"... {len(rechecked) - COMPACT_MAX} more in {job_dir / 'report.md'}")
    open_refs = _open_refs(groups["CHECK"], groups["NOT_CHECKED"]) if start == 0 else []
    if open_refs:
        lines.append(f"Before reading: {len(open_refs)} references' full text was not read, {sum(f + u for _, f, u in open_refs)} "
                     f"citations at stake. Get what you can of the list at the end, then run again with the command after it.")
    lines += ["", f"{label[top]}: citation | ref | score | claim | closest passage (one sentence's other references "
                  f"in CHECK below it: citation | ref | score | closest passage)"]
    sentences = _check_sentences(groups[top])
    shown = sentences[start:start + COMPACT_MAX]
    marked = 0 < start <= len(sentences) and _abstract_only(sentences[start - 1][0])
    first = {}
    for s in sentences:
        for r in s:
            first.setdefault(r["ref_number"], r["citation_index"])
    for s in shown:
        if _abstract_only(s[0]) and not marked and (start > 0 or shown[0] is not s):
            lines.append("-- checked on the abstract only: open each (--citation N); judge it on the abstract if that "
                         "settles the claim, else cannot_check; keep going down the list --")
        marked = marked or _abstract_only(s[0])
        for r in s:
            if r is s[0]:
                lines.append(_line(r))
            else:
                lines.append(f"   same sentence: {r['citation_index'] + 1} | [{r['ref_number']}] | {_score_of(r)} | {_passage(r)}")
            if first[r["ref_number"]] == r["citation_index"]:
                lines += _also_cited(r, groups)
    if len(sentences) > start + COMPACT_MAX:
        lines.append(f"... {len(sentences) - start - COMPACT_MAX} more sentences in CHECK, read them next: "
                     f"python report.py {job_dir} --compact --from {start + COMPACT_MAX + 1}")
    if start == 0:
        lines += _open_list(job_dir, input_data, groups)
    return "\n".join(lines) + "\n"


ALSO_MAX = 5  # a reference's citations below the cut shown under its first CHECK line


def _also_cited(r: dict, groups: dict) -> list:
    """Under a reference's first CHECK line: the paper's other citations of it, so a reader who has the reference open
    checks them too (a misread reference is often misread again). Display only: the order stays by score, since reading
    whole references in turn cost reads on the labelled set (2026-11-08)."""
    n, i = r["ref_number"], r["citation_index"]
    check = [x["citation_index"] + 1 for x in groups["CHECK"] if x["ref_number"] == n and x["citation_index"] != i]
    below = sorted((x for x in groups.get("NO_PROBLEM", []) if x["ref_number"] == n), key=lambda x: -_value(x))
    unchecked = [x["citation_index"] + 1 for x in groups["NOT_CHECKED"] if x["ref_number"] == n]
    parts = ([f"in CHECK {', '.join(map(str, sorted(check)))}"] if check else [])
    if below:
        parts.append("below the cut " + ", ".join(f"{x['citation_index'] + 1} ({_score_of(x)}) \"{_short(x['claim'], 60)}\""
                                                  for x in below[:ALSO_MAX])
                     + (f", {len(below) - ALSO_MAX} more (--lines --ref {n})" if len(below) > ALSO_MAX else ""))
    parts += [f"not checked {', '.join(map(str, unchecked))}"] if unchecked else []
    return [f"   also cites [{n}]: " + "; ".join(parts)] if parts else []


def _open_refs(check: list, not_checked: list) -> list:
    """The references whose full text could change the report, as (ref, flagged on the abstract, not checked): its
    citations in CHECK on the abstract only, and those not checked for want of an abstract or of the reference itself
    (PDF_HELPS: a PDF lets them be scored). Most such citations first, then the highest score."""
    flagged = Counter(r["ref_number"] for r in check if _abstract_only(r))
    unchecked = Counter(r["ref_number"] for r in not_checked if r.get("skip_reason") in PDF_HELPS)
    best = {}
    for r in check:
        best.setdefault(r["ref_number"], _value(r))   # CHECK is highest score first within each half
    refs = set(flagged) | set(unchecked)
    order = sorted(refs, key=lambda n: (-(flagged[n] + unchecked[n]), -best.get(n, float("-inf")), n))
    return [(n, flagged[n], unchecked[n]) for n in order]


def _ref_link_line(job_dir: Path, input_data: dict, n: int, what: str = "") -> str:
    links = _links(_reading_links(job_dir, input_data, n), _library_hint(job_dir, input_data, n))
    return f"[{n}] {_short(_ref_name(job_dir, input_data, n), 70)} | " + (f"{what} | " if what else "") + (links or "no link")


def _open_what(flagged: int, unchecked: int) -> str:
    parts = ([f"{flagged} flagged on the abstract"] if flagged else []) + ([f"{unchecked} not checked"] if unchecked else [])
    return ", ".join(parts)


def _open_list(job_dir: Path, input_data: dict, groups: dict) -> list:
    """The references whose full text could change the report, most citations first (_open_refs), each with where to
    open its full text: the list a reader (or an agent that reads the paper itself) works through."""
    refs = _open_refs(groups["CHECK"], groups["NOT_CHECKED"])
    if not refs:
        return []
    lines = ["", "Full text not read for these references, the one with most citations at stake first. A PDF saved in "
                 "library/ under the name given is read by every later run: it rechecks the citations flagged on the "
                 "abstract and checks the ones not checked:"]
    lines += [_ref_link_line(job_dir, input_data, n, _open_what(f, u)) for n, f, u in refs[:OPEN_LIST_MAX]]
    if len(refs) > OPEN_LIST_MAX:
        lines.append(f"... {len(refs) - OPEN_LIST_MAX} more references in {job_dir / 'report.md'}")
    source = input_data.get("source_pdf") or "PAPER"
    lines.append(f"Once PDFs are saved there, run again on this job (only their citations are checked again): "
                 f"python check_paper.py \"{source}\" --quiet --job {job_dir}")
    return lines


def _passage(r: dict) -> str:
    """The closest passage, or what the citation was checked on when there is none."""
    evidence = r.get("evidence") or ["(" + CHECKED_ON.get(r.get("source"), "no text").removeprefix("checked on ") + ")"]
    return " ".join(evidence[0].split())


def _line(r: dict, width: tuple = None) -> str:
    """One citation: number, ref, score, claim, closest passage; whole unless `width` = (claim, passage) cuts them."""
    claim, passage = " ".join(r.get("claim", "").split()), _passage(r)
    if width:
        claim, passage = _short(claim, width[0]), _short(passage, width[1])
    ref = f"[{r['ref_number']}]" + (f" (with {r['cited_with']} other{'s' if r['cited_with'] > 1 else ''})" if r.get("cited_with") else "")
    return f"{r['citation_index'] + 1} | {ref} | {_score_of(r)} | {claim} | {passage}"


def citation_lines(job_dir: Path, ref_number: int = None) -> str:
    """A compact line for every scored citation, any tier, highest score first; one reference's if `ref_number` is given.
    For an agent that found a problem and wants the other citations of the same kind."""
    scored = [r for r in _results(job_dir) if not r.get("skipped") and r.get("flag_score") is not None
              and (ref_number is None or r["ref_number"] == ref_number)]
    scored.sort(key=lambda r: -_value(r))
    width = None if ref_number is not None else (150, 100)   # all citations: a list to scan, open one with --citation
    return "citation | ref | score | claim | closest passage\n" + "\n".join(_line(r, width) for r in scored) + "\n"


def citation_detail(job_dir: Path, number: int) -> str:
    """One citation in full, by its number in the report: the reference, the abstract, every passage the model saw."""
    config, input_data = _input(job_dir)
    groups, _ = _grouped(_results(job_dir), input_data, config)
    label = _labels(config.get("read_cut"))
    for k, citations in groups.items():
        for r in citations:
            if r["citation_index"] + 1 == number:
                lines = [f"{label[k]}  ·  Ref [{r['ref_number']}]  ·  {_ref_name(job_dir, input_data, r['ref_number'])}", ""]
                if k == "NOT_CHECKED":
                    return "\n".join(lines + [_not_checked_entry(r)]) + "\n"
                # no missing-number note: the agent searches the fetched text itself (SKILL.md)
                lines += _read_entry({**r, "evidence": r.get("retrieved") or r.get("evidence"), "missing_numbers": None})
                if r.get("kev_context"):   # pairs with prev_gate: the claim seemed to point back to it
                    lines += ["The model also read the sentence before it:", f"> {r['kev_context']}", ""]
                links = _reading_links(job_dir, input_data, r["ref_number"]) if _abstract_only(r) else []
                lines += [_links_line(links, _library_hint(job_dir, input_data, r["ref_number"])), ""] if links else []
                abstract = _fetched(job_dir, r["ref_number"]).get("abstract")
                lines += ["Abstract:", _wrap(abstract), ""] if abstract else []
                return "\n".join(lines + _partner_lines(job_dir, input_data, groups, label, r)) + "\n"
    return f"No citation {number} in {job_dir}\n"


def _partner_lines(job_dir: Path, input_data: dict, groups: dict, label: dict, r: dict) -> list:
    """The other references the same sentence cites, each with its tier and closest passage: a claim one reference
    does not hold may be another's in the group."""
    tier = {p["citation_index"]: k for k, ps in groups.items() for p in ps}
    partners = sorted((p for ps in groups.values() for p in ps
                       if p["claim"] == r["claim"] and p["citation_index"] != r["citation_index"]),
                      key=lambda p: p["citation_index"])
    if not partners:
        return []
    lines = ["Other references cited in this sentence:"]
    for p in partners:
        k = tier[p["citation_index"]]
        head = (f"- Citation {p['citation_index'] + 1} · Ref [{p['ref_number']}] "
                f"{_ref_name(job_dir, input_data, p['ref_number'])[:90]} · {label[k]}")
        if k == "NOT_CHECKED":
            lines.append(head + " · " + _reason(p))
        elif p.get("evidence"):
            lines.append(head + f" · closest passage: {_short(p['evidence'][0], 300)}")
        else:
            lines.append(head + f" · {CHECKED_ON.get(p.get('source'), 'no passage')}")
    return lines + [""]


AGENT_K = 8  # the skill's default stop rule: k fine in a row


def _agent_run(verdicts: list) -> int:
    """The run of fine citations at the end of the agent's reading, counted as the skill says: a flag resets it,
    supported or partial without a flag adds one, cannot_check and not_a_citation change nothing."""
    run = 0
    for v in verdicts:
        if v.get("flag") or v["verdict"] == "unsupported":
            run = 0
        elif v["verdict"] in ("supported", "partial"):
            run += 1
    return run


def agent_report(job_dir: Path, verdict: str, k: int = AGENT_K) -> str:
    """JOB/agent_report.md from the agent's agent_verdicts.jsonl and the job: the agent writes the verdict sentence,
    everything else (counts, flags with their quotes, what could not be checked, what was left unread) comes from the
    files. Written to the job and returned."""
    config, input_data = _input(job_dir)
    groups, total = _grouped(_results(job_dir), input_data, config)
    label = _labels(config.get("read_cut"))
    path = job_dir / "agent_verdicts.jsonl"
    verdicts = [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()] if path.exists() else []
    by_number = {r["citation_index"] + 1: r for rs in groups.values() for r in rs}
    tier = {r["citation_index"] + 1: k_ for k_, rs in groups.items() for r in rs}
    read = {v["citation"] for v in verdicts}

    def ref_of(n: int) -> int:
        return by_number[n]["ref_number"] if n in by_number else 0

    def name(ref: int) -> str:
        return _short(_ref_name(job_dir, input_data, ref), 80)

    paper = _paper_name(config, input_data)
    counts = ", ".join(f"{label[t]} {sum(tier[n] == t for n in read if n in tier)} of {len(groups[t])}"
                       for t in _shown(config.get("read_cut")) if t != "NOT_CHECKED" and groups[t])
    stop = (f"stopped after k = {k} fine in a row" if _agent_run(verdicts) >= k
            else f"stopped before k = {k} fine in a row (token cap or end of list)")
    lines = [f"# Citation check: {paper}", "", verdict.strip(), "",
             f"Read {len(read)} of {total} citations ({counts}); {stop}. Job: {job_dir.as_posix()}; "
             "one line per citation read in agent_verdicts.jsonl.", ""]

    def section(title: str, entries: list):
        if entries:
            lines.extend([f"## {title} ({len(entries)})", *entries, ""])

    flagged = [v for v in verdicts if v.get("flag") or v["verdict"] == "unsupported"]
    section("Flagged", [f"- Citation {v['citation']} (ref {ref_of(v['citation'])}, {name(ref_of(v['citation']))}): "
                        f"{v.get('note', '').strip()} Source: \"{v.get('quote', '')}\"" for v in flagged])
    section("Partly supported, not flagged", [f"- Citation {v['citation']} (ref {ref_of(v['citation'])}): {v.get('note', '').strip()}"
                                              for v in verdicts if v["verdict"] == "partial" and not v.get("flag")])
    section("Not citations", [f"- Citation {v['citation']}: {v.get('note', '').strip()}"
                              for v in verdicts if v["verdict"] == "not_a_citation"])
    # what could not be checked, by reference: the agent's cannot_check and the tool's NOT CHECKED
    unchecked = {}
    for v in verdicts:
        if v["verdict"] == "cannot_check":
            unchecked.setdefault(ref_of(v["citation"]), []).append((v["citation"], v.get("note", "").strip()))
    for r in groups["NOT_CHECKED"]:
        n = r["citation_index"] + 1
        if n not in read:
            unchecked.setdefault(r["ref_number"], []).append((n, "tool: " + _reason(r)))
    section("Could not check", [f"- Ref {ref} ({name(ref)}): citation{'s' if len(items) > 1 else ''} "
                                f"{', '.join(str(n) for n, _ in items)}. "
                                + next((note for _, note in items if note), "")   # one note per reference
                                for ref, items in sorted(unchecked.items())])
    unread = [(t, [r["citation_index"] + 1 for r in groups[t] if r["citation_index"] + 1 not in read])
              for t in _shown(config.get("read_cut")) if t != "NOT_CHECKED"]
    unread = [f"{len(ns)} {label[t]}" + (f" ({', '.join(map(str, sorted(ns)))})" if t == "CHECK" else "")
              for t, ns in unread if ns]
    if unread:
        lines += ["## Not read", ", ".join(unread) + ".", ""]
    text = "\n".join(lines)
    (job_dir / "agent_report.md").write_text(text, encoding="utf-8")
    return text


def _paper_name(config: dict, input_data: dict) -> str:
    """The paper as the summaries name it: a file's name, or a DOI whole (its last part alone names nothing)."""
    source = input_data.get("source_pdf") or config.get("input_file") or "unknown"
    return source if re.match(r"(doi:|https?://(dx\.)?doi\.org/)?10\.\d+/", source, re.I) else Path(source).name


def generate(job_dir: Path) -> str:
    config, input_data = _input(job_dir)
    summary = _json(job_dir / "verify_summary.json")
    timing = summary.get("timing", {})
    results = _results(job_dir)
    lines = ["# Citation Verification Report", "",
             f"**Paper:** {_paper_name(config, input_data)}  ",
             f"**Job:** {config['job_id']}  ",
             f"**Date:** {config['timestamp'][:16].replace('T', ' ')}  ",
             f"**Checker:** {config['checker_model'].split('/')[-1]}", ""]
    if "SemanticCite" in config["checker_model"]:
        lines += _checker_lines(results, summary.get("verdicts", {}), timing)
    else:
        lines += _outcome_lines(results, input_data, timing, config, job_dir)
    return "\n".join(lines)


def _pct(values: list, q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0.0


def fetch_trace(job_dir: Path, ref: int = None) -> str:
    """Where the fetch threads' time went, from fetch_trace.jsonl (verify_citations writes it): waits (Crossref's
    pace, slots and pauses, PubMed's slot, the prefill), requests by host, and local work (the rest of a stage: PDF
    text, parsing); then the slowest references step by step. With ref, that reference's steps only."""
    path = job_dir / "fetch_trace.jsonl"
    if not path.exists():
        return f"No fetch trace in {job_dir} (runs before 2026-11-24 have none; answers from the HTTP cache are not in it).\n"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stages = [e for e in events if e["kind"] == "stage"]
    steps = defaultdict(list)   # (ref, stage) → its waits and requests, in order
    for e in events:
        if e["kind"] != "stage":
            steps[(e["ref"], e["stage"])].append(e)

    def line(e):
        status = f" {e['status']}" if "status" in e else ""
        return f"{e['what']}{status} {e['s']:.1f}"

    if ref is not None:
        out = [f"Reference [{ref}]"]
        for st in sorted((s for s in stages if s["ref"] == ref), key=lambda s: s["t"]):
            out.append(f"  {st['what']}: {st['s']:.1f} s, from {st['t']:.1f} s into the run")
            out += [f"    +{e['t'] - st['t']:5.1f}  {e['kind']:4}  {line(e)}" for e in sorted(steps[(ref, st['what'])], key=lambda e: e["t"])]
        return "\n".join(out) + "\n"

    busy = sum(s["s"] for s in stages)
    span = max((e["t"] + e["s"] for e in events), default=0.0)
    waits, hosts, local = defaultdict(float), defaultdict(list), 0.0
    for s in stages:
        inner = steps[(s["ref"], s["what"])]
        local += max(0.0, s["s"] - sum(e["s"] for e in inner))
    for e in events:
        if e["kind"] == "wait":
            waits[e["what"]] += e["s"]
        elif e["kind"] == "http":
            hosts[e["what"].split("/")[0]].append(e)
    out = [f"Fetch trace: {len({s['ref'] for s in stages})} references, the fetch threads busy {busy:.0f} s in all "
           f"(summed over threads), {span:.0f} s from the first request to the last.",
           "", "Waiting (seconds, share of the busy time):"]
    share = lambda x: f"{x:7.1f} s  {100 * x / busy:4.1f}%" if busy else f"{x:7.1f} s"
    out += [f"  {w:18} {share(s)}" for w, s in sorted(waits.items(), key=lambda kv: -kv[1])]
    out += ["", "Requests by host (seconds the threads spent in them; calls; median and 90th percentile; answers):"]
    ranked = sorted(hosts.items(), key=lambda kv: -sum(e["s"] for e in kv[1]))
    for h, es in ranked[:10]:
        codes = defaultdict(int)
        for e in es:
            codes[str(e.get("status"))] += 1
        sec = [e["s"] for e in es]
        out.append(f"  {h:32} {share(sum(sec))}  {len(es):4} calls  {_pct(sec, .5):5.2f} / {_pct(sec, .9):5.2f} s  "
                   + ", ".join(f"{c}×{n}" for c, n in sorted(codes.items())))
    rest = [e for _, es in ranked[10:] for e in es]
    if rest:
        out.append(f"  {f'{len(ranked) - 10} other hosts':32} {share(sum(e['s'] for e in rest))}  {len(rest):4} calls")
    out += ["", f"Local work (the rest of each stage: PDF text, parsing): {share(local)}", "",
            "By stage: " + ", ".join(f"{k} {sum(s['s'] for s in stages if s['what'] == k):.0f} s"
                                     for k in ("abstract", "fulltext")),
            "", "Slowest references (stage seconds; its waits and requests, seconds each):"]
    for s in sorted(stages, key=lambda s: -s["s"])[:12]:
        inner = sorted(steps[(s["ref"], s["what"])], key=lambda e: e["t"])
        out.append(f"  [{s['ref']}] {s['what']} {s['s']:.1f} s: " + " · ".join(line(e) for e in inner if e["s"] >= 0.05 or e.get("status") not in (200, None)))
    out += ["", f"One reference step by step: python report.py {job_dir} --fetch-trace --ref N"]
    return "\n".join(out) + "\n"


def main():
    args = sys.argv
    if len(args) < 2 or args[1] in ("-h", "--help") or not Path(args[1]).is_dir():
        print("Usage: python report.py JOB_DIR [--stdout | --compact [--from N] | --citation N | --fetch-trace [--ref N]\n"
              "                                  | --agent-report \"<verdict>\" [--k N]]")
        sys.exit(0 if len(args) > 1 and args[1] in ("-h", "--help") else 1)

    def value(flag, default=None, kind=int):
        return kind(args[args.index(flag) + 1]) if flag in args else default

    job_dir = Path(args[1])
    if "--compact" in args:
        text = compact(job_dir, value("--from", 1) - 1)   # --from N: from the Nth line
    elif "--fetch-trace" in args:   # where the fetch time went; with --ref N, one reference step by step
        text = fetch_trace(job_dir, value("--ref"))
    elif "--lines" in args:   # all tiers; with --ref N, one reference's citations
        text = citation_lines(job_dir, value("--ref"))
    elif "--citation" in args:
        text = citation_detail(job_dir, value("--citation"))
    elif "--agent-report" in args:   # --agent-report "<verdict in one or two sentences>" [--k 8]
        text = agent_report(job_dir, value("--agent-report", kind=str), value("--k", AGENT_K))
    elif "--stdout" in args:
        text = generate(job_dir)
    else:
        out_path = job_dir / "report.md"
        out_path.write_text(generate(job_dir), encoding="utf-8")
        print(f"Report written to {out_path}")
        return
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
