"""
alpha/server.py — The alpha-test web page: one shared password, a PDF upload, a queue that runs check_paper.py one paper
at a time, the report as a page, and an upload for the references' PDFs the run could not get (the second run).

    .venv\\Scripts\\python alpha\\server.py        (start_alpha.bat starts it and the tunnel; stop_alpha.bat stops both)
    .venv\\Scripts\\python alpha\\server.py --dev  (a local copy for development: see main())

Listens on 127.0.0.1 only; the Cloudflare tunnel is the way in from outside. The password is the first line of
alpha/password.txt (git-ignored), or CITECHECK_PASSWORD. Each upload gets a folder jobs/alpha/<id>/ where check_paper.py
runs (paper.pdf, library/, out_citations.json, jobs/job_xxx/, check.log, meta.json). All of it is kept until the user
deletes the report: the page says so, and deleting only the PDF while keeping its text and logs would not be honest.
"""

import argparse
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, flash, redirect, render_template, request, session, url_for
from waitress import serve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import report  # noqa: E402
from fetch_full_text import attached_pdf_refusal, library_name  # noqa: E402
from fetch_papers import _extract_title_from_ref  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = ROOT / "jobs" / "alpha"
PORT = int(os.environ.get("CITECHECK_PORT", "8000"))
SURVEY_URL = os.environ.get("CITECHECK_SURVEY_URL", "")
# Links in every page's footer, each shown only when set (the paper's preprint, the public repository)
PAPER_URL = os.environ.get("CITECHECK_PAPER_URL", "")
CODE_URL = os.environ.get("CITECHECK_CODE_URL", "")
MAX_UPLOAD_MB = 100           # Cloudflare's free plan refuses larger requests
LOGIN_TRIES, LOGIN_WINDOW_S = 5, 15 * 60
LIST_SHOWN = 5               # cards shown per list before "Show more"
ALSO_MAX = 5                 # other citations of a reference listed on its first card
ID_RE = re.compile(r"^[A-Za-z0-9_-]{16}$")
JOBS = ROOT / "jobs"
DEV = False                  # --dev: no password, uploads in jobs/alpha_dev, any job folder under jobs/ opens


def _password() -> str:
    pw = os.environ.get("CITECHECK_PASSWORD")
    if not pw and (HERE / "password.txt").exists():
        pw = (HERE / "password.txt").read_text(encoding="utf-8").splitlines()[0].strip()
    if not pw:
        sys.exit("No password: put one on the first line of alpha/password.txt (or set CITECHECK_PASSWORD).")
    return pw


def _secret_key() -> str:
    """Kept across restarts so a restart does not log everyone out."""
    path = HERE / "secret.key"
    if not path.exists():
        path.write_text(secrets.token_hex(32), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))
app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024, SESSION_COOKIE_SECURE=True,
                  SESSION_COOKIE_SAMESITE="Lax", PERMANENT_SESSION_LIFETIME=timedelta(days=30))
PASSWORD = ""
_failed = defaultdict(list)   # client IP -> times of wrong passwords
log = logging.getLogger("alpha")   # alpha/server.log: logins, uploads, runs, deletions (each run's output: check.log)


# ---- jobs and the queue ----

_lock = threading.Condition()
_pending = []   # job ids waiting, oldest first; the worker takes them one at a time (one GPU job at a time)


def _pdf(m: dict) -> str:
    """The uploaded paper's file in its folder: the user's own name (made safe), so report.md names the paper."""
    return m.get("pdf", "paper.pdf")


def _safe_name(filename: str, suffix: str = ".pdf") -> str:
    stem = re.sub(r"[^\w.() -]", "_", Path(filename).stem).strip(" .")[:100] or "paper"
    return stem + suffix


def _meta(jid: str) -> dict:
    return json.loads((WORK / jid / "meta.json").read_text(encoding="utf-8"))


def _save(m: dict) -> None:
    (WORK / m["id"] / "meta.json").write_text(json.dumps(m, indent=1), encoding="utf-8")


def _enqueue(m: dict) -> None:
    with _lock:
        m.update(state="queued", error=None)
        _save(m)
        _pending.append(m["id"])
        _lock.notify()


def _failure(stderr: str) -> str:
    """What to tell the user: check_paper.py's own exit message, else a generic one (the details stay in check.log)."""
    last = [line for line in stderr.strip().splitlines() if line.strip()][-1:]
    if last and "Traceback" not in stderr:
        return last[0]
    return "The check stopped with an error. It has been logged; try again later or tell the organiser."


def _run(m: dict) -> None:
    ws = WORK / m["id"]
    env = {**os.environ, "CITECHECK_LIBRARY": str(ws / "library"), "PYTHONIOENCODING": "utf-8"}
    if m["kind"] == "check":
        shutil.rmtree(ws / "jobs", ignore_errors=True)   # a run cut short by a restart starts over
        cmd = [sys.executable, str(ROOT / "check_paper.py"), _pdf(m), "--quiet"]
    else:
        cmd = [sys.executable, str(ROOT / "verify_citations.py"), "out_citations.json", "--job", m["job"]]
    m.update(state="running", started=time.time())
    _save(m)
    log.info("run %s %s %s", m["id"], m["kind"], m["filename"])
    with open(ws / "check.log", "a", encoding="utf-8") as out:
        out.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        out.flush()
        p = subprocess.run(cmd, cwd=ws, env=env, stdout=out, stderr=subprocess.PIPE, text=True,
                           encoding="utf-8", errors="replace")
        out.write(p.stderr)
    jobs = sorted((ws / "jobs").glob("job_*"))
    if jobs:
        m["job"] = jobs[-1].relative_to(ws).as_posix()
    ok = p.returncode == 0 and jobs and (jobs[-1] / "report.md").exists()
    m.update(state="done" if ok else "failed", finished=time.time(), error=None if ok else _failure(p.stderr),
             runs=m.get("runs", 0) + (1 if ok else 0))
    _save(m)
    log.info("end %s %s in %.0f s%s", m["id"], m["state"], m["finished"] - m["started"], f": {m['error']}" if m["error"] else "")


def _worker() -> None:
    while True:
        with _lock:
            while not _pending:
                _lock.wait()
            jid = _pending[0]
        try:
            _run(_meta(jid))
        except Exception as e:   # one bad job must not stop the queue
            log.exception("server failure on %s", jid)
            m = _meta(jid)
            m.update(state="failed", error=f"The server failed on this paper ({type(e).__name__}).")
            _save(m)
        with _lock:
            _pending.pop(0)


def _resume_queue() -> None:
    """Jobs left queued or running by a stop go back in the queue, oldest first."""
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in WORK.glob("*/meta.json")]
    for m in sorted(metas, key=lambda m: m["created"]):
        if m["state"] in ("queued", "running"):
            if m["kind"] == "check" and not (WORK / m["id"] / _pdf(m)).exists():
                m.update(state="failed", error="The uploaded PDF is gone; upload it again.")
                _save(m)
            else:
                _enqueue(m)


def _progress(m: dict) -> str:
    """A line on how far a running job has got."""
    if m["state"] == "queued":
        with _lock:
            ahead = _pending.index(m["id"]) if m["id"] in _pending else 0
        return "Waiting: " + (f"{ahead} paper{'s' if ahead > 1 else ''} ahead in the queue." if ahead else "next in the queue.")
    ws = WORK / m["id"]
    jobs = sorted((ws / "jobs").glob("job_*"))
    if m["kind"] == "rerun" and m.get("job"):
        jobs = [ws / m["job"]]
    if not jobs or not (jobs[-1] / "input.json").exists():
        return "Reading the paper and finding its citations."
    total = len(json.loads((jobs[-1] / "input.json").read_text(encoding="utf-8")).get("citations", []))
    done = len(list((jobs[-1] / "citations").glob("*.json")))
    if m["kind"] == "rerun":
        return "Reading the PDFs you added and checking their citations again."
    if not done:
        return f"Fetching the cited papers ({total} citations found)."
    return f"Checking citations: {done} of {total} done."


# ---- the report as a page ----

# Unpaywall's free copies, which report._reading_links lists as "free copy", named for a reader by their host: a PMC
# page (NCBI's or Europe PMC's), a repository or preprint server (known hosts, institutional repositories by their usual
# names: 2026-11-26, the commonest hosts in the jobs' full-text links), a DOI link, else the publisher's page. The host
# is shown beside it, so a wrong guess is visible.
REPOSITORY_RE = re.compile(r"(^|\.)(arxiv\.org|biorxiv\.org|medrxiv\.org|zenodo\.org|osf\.io|figshare\.com|ssrn\.com|"
                           r"researchgate\.net|core\.ac\.uk|semanticscholar\.org|preprints\.org|handle\.net|hal\.science|"
                           r"biodiversitylibrary\.org|urn\.kb\.se|qucosa\.de|scielo\.\w+)(:\d+)?$|"
                           r"repositor|archive|eprint|dspace|scholar|pure|digitalcommons|infoscience|orbi|"
                           r"(^|[.-])(research|discovery|digital|openaccess|opus|edoc|edepot|dare|oa|cris|vbn|orbit|sedici|"
                           r"locus|oatao|ir|hal|boris|zora|elib|publications?|pub|library|lib|repub|uni|univ)[.-]|"
                           r"\.(edu|ac\.[a-z]{2}|edu\.[a-z]{2})(:\d+)?$")


def _link_label(label: str, url: str) -> str:
    """What a reading link is, for the page: PMC page, repository copy, publisher page, DOI, Scholar search."""
    host = urlparse(url).netloc.lower().removeprefix("www.")
    if label == "free copy":
        if host.endswith(("ncbi.nlm.nih.gov", "europepmc.org")):
            return "PMC page"
        if host in ("doi.org", "dx.doi.org"):
            return "DOI link"
        return f"{'repository copy' if REPOSITORY_RE.search(host) else 'publisher page'} ({host})"
    return {"search": "Scholar search", "DOI, free to read": "DOI (free to read)"}.get(label, label)


def _shown_entry(text: str) -> str:
    """A reference entry as the page shows it: Markdown links as their text (URLs may hold "(23)"), emphasis marks out."""
    text = re.sub(r"\[([^\[\]]*)\]\((?:https?:|doi:)\S*?\)(?=[\s.,;]|$)", r"\1", text)
    text = re.sub(r"\]\(https?:\S*?\)(?=[\s.,;]|$)|\]\(https?:\S*$", "", text)   # also one cut off at 150 characters
    return " ".join(re.sub(r"\*+|(?<!\w)_|_(?!\w)", "", text).split())


def report_view(job_dir: Path, dev: bool = False) -> dict:
    """Everything the report page shows, from the job's files, through report.py's own grouping and cuts. dev (the dev
    copy's developer view): each citation's inputs and answers, and the paper's timings and fetch misses."""
    config, input_data = report._input(job_dir)
    results = report._results(job_dir)
    groups, total = report._grouped(results, input_data, config)
    titles, records = {}, {}
    notices = {n: what for n, _, what in report.flagged_refs(job_dir, input_data)}   # retracted, correction notice

    def printed(n):
        """The reference as the paper's list prints it, for the line under the found title (entry), or for a warning
        when the entry does not hold most of the found title's words: the paper found may not be the one listed
        (mismatch). Neither when nothing was found: the title shown is then the entry itself."""
        entry = report._entry(input_data, n)
        text = _shown_entry(entry.get("ref_text") or "")
        found = report._fetched(job_dir, n).get("title") or ""
        found = "" if found.strip("[]. ").lower() == "not available" else found   # PubMed's placeholder title
        words = set(re.findall(r"[a-z]{3,}", found.lower()))
        letters = re.sub(r"[^a-z]", "", text.lower())   # words run together or split ("crossfire", "Cross Fire") still match
        same = not words or sum(w in letters for w in words) >= 0.8 * len(words)
        return {"entry": text if found and same else "", "mismatch": text if found and text and not same else ""}

    def title(n):
        if n not in titles:
            titles[n] = _shown_entry(report._ref_name(job_dir, input_data, n))
        return titles[n]

    # Above the cut, highest score first, in two lists (full text, abstract only); below it, NO PROBLEM FOUND
    by_ref = defaultdict(list)
    for r in sorted(groups["CHECK"] + groups["NO_PROBLEM"], key=lambda r: -report._value(r)) + groups["NOT_CHECKED"]:
        by_ref[r["ref_number"]].append(r)

    def also(r):
        """The paper's other citations of the same reference (one per sentence), highest score first, each a link to its
        card: a reader with the paper open checks them too. ALSO_MAX scored ones by name, then a count."""
        others = [x for x in by_ref[r["ref_number"]] if x is not r]
        rated = [x for x in others if x.get("flag_score") is not None and not x.get("skipped")]
        links = [{"n": x["citation_index"] + 1, "label": report._score_of(x)} for x in rated[:ALSO_MAX]]
        links += [{"n": x["citation_index"] + 1, "label": "not checked"} for x in others if x not in rated]
        return {"count": len(others), "links": links, "more": max(0, len(rated) - ALSO_MAX)} if others else None

    def where(x):
        """The tab a result sits in, as the page names them."""
        k = report._outcome(x, config.get("read_cut"), config.get("read_cut_abstract"))
        if k == "NOT_CHECKED":
            reason = (x.get("skip_reason") or "not scored").split(":")[0]
            return f"Not checked ({report.NOT_CHECKED_REASON.get(reason, reason)})"
        tab = "Not flagged" if k == "NO_PROBLEM" else "Flagged: abstract only" if report._abstract_only(x) else "Flagged: full text"
        return f"{report._score_of(x)} in {tab}"

    def beside(x):
        """Another reference of the sentence, as the card names it: '[5] (12%, under Not flagged)'."""
        k = report._outcome(x, config.get("read_cut"), config.get("read_cut_abstract"))
        if k == "NOT_CHECKED":
            reason = (x.get("skip_reason") or "not scored").split(":")[0]
            return f"[{x['ref_number']}] (not checked: {report.NOT_CHECKED_REASON.get(reason, reason)})"
        tab = "Not flagged" if k == "NO_PROBLEM" else "Flagged: abstract only" if report._abstract_only(x) else "Flagged: full text"
        return f"[{x['ref_number']}] ({report._score_of(x)}, under {tab})"

    def item(r, first):
        evidence = r.get("evidence") or []
        return {"number": r["citation_index"] + 1, "ref": r["ref_number"], "title": title(r["ref_number"]),
                "score": report._score_of(r), "value": report._value(r),
                "claim": " ".join(r.get("claim", "").split()), "passage": " ".join(evidence[0].split()) if evidence else "",
                "checked_on": report.CHECKED_ON.get(r.get("source")),
                "cited_with": r.get("cited_with") or 0,
                "missing": r["missing_numbers"] if report._figure_missing(r) else [],
                "flagged": notices.get(r["ref_number"], ""),
                "also": also(r) if first else None,
                "has_abstract": has_abstract(r["ref_number"]), **printed(r["ref_number"]),
                "full": bool(r.get("retrieved") or r.get("evidence")) and not report._abstract_only(r),
                "before": where(r["before_library"]) if r.get("before_library") else "", "now": where(r),
                "dev": _dev_citation(job_dir, input_data, r, records) if dev else None}

    abstracts = {}   # the cited papers' abstracts, once each, filled into the cards by the page's script

    def has_abstract(n):
        if n not in abstracts:
            ref = report._fetched(job_dir, n)
            text = ref.get("abstract") if ref.get("content_type") != "webpage" else None
            abstracts[n] = " ".join(text.split()) if text else None
        return bool(abstracts[n])

    sentence_of = defaultdict(list)   # every citation of a sentence, whatever its tab
    for r in results:
        sentence_of[" ".join(r.get("claim", "").split())].append(r)

    def listed(sentences):
        """One card per sentence, its references highest score first; the sentence's citations in other tabs named on
        it; a reference's other citations shown on its first row only."""
        seen, out = set(), []
        for s in sentences:
            rows = []
            for r in s:
                rows.append(item(r, r["ref_number"] not in seen))
                seen.add(r["ref_number"])
            claim = rows[0]["claim"]
            here = {id(r) for r in s}
            elsewhere = [x for x in sorted(sentence_of[claim], key=lambda x: -report._value(x) if x.get("flag_score") is not None else 9) if id(x) not in here]
            out.append({"claim": claim, "rows": rows, "value": rows[0]["value"],
                        "together": max(r["cited_with"] for r in rows),
                        "elsewhere": ", ".join(beside(x) for x in elsewhere)})
        return out

    check = report._check_sentences(groups["CHECK"])
    calibration = report._calibration(config)
    def reason(r):
        return report.NOT_CHECKED_REASON.get((r.get("skip_reason") or "not scored").split(":")[0], r.get("skip_reason") or "not scored")

    # Not fully checked: the references whose PDF would change the report (report._open_refs), each with its citations
    # flagged on the abstract (links to their cards) and its sentences not checked for want of an abstract; then the
    # citations not checked for reasons a PDF does not fix (not found, not a sentence, a methods citation)
    open_refs = []
    for n, flagged, unchecked in report._open_refs(groups["CHECK"], groups["NOT_CHECKED"]):
        mine = by_ref[n]
        open_refs.append({"n": n, "title": title(n), "what": report._open_what(flagged, unchecked),
                          "flagged": [{"n": x["citation_index"] + 1, "label": report._score_of(x)} for x in mine
                                      if x in groups["CHECK"] and report._abstract_only(x)],
                          "unchecked": [{"n": x["citation_index"] + 1, "claim": " ".join(x.get("claim", "").split()),
                                         "why": "not found" if x.get("skip_reason") == "ref_not_found" else "no abstract",
                                         "dev": _dev_citation(job_dir, input_data, x, records) if dev else None}
                                        for x in mine if x.get("skip_reason") in report.PDF_HELPS],
                          "links": [(_link_label(label, url), url) for label, url in report._reading_links(job_dir, input_data, n)], "key": library_name(report._ref_doi(job_dir, input_data, n), report._entry(input_data, n).get("ref_text")),
                          "rejected": bool(report.library_rejected(job_dir, n))})
    return {
        "total": total,
        # the labelled set's share of inaccurate citations the shown chances hold for; None: raw scores shown
        "bad": round(100 * calibration["calibration_bad"]) if calibration else None,
        "full": listed([s for s in check if not report._abstract_only(s[0])]),
        "abstract": listed([s for s in check if report._abstract_only(s[0])]),
        "passed": listed(report._by_sentence(groups["NO_PROBLEM"])),
        "not_checked": [{"claim": " ".join(s[0].get("claim", "").split()),
                         "rows": [{"number": r["citation_index"] + 1, "ref": r["ref_number"], "title": title(r["ref_number"]),
                                   "reason": reason(r), "dev": _dev_citation(job_dir, input_data, r, records) if dev else None}
                                  for r in s if r.get("skip_reason") not in report.PDF_HELPS]}
                        for s in report._by_sentence(groups["NOT_CHECKED"])
                        if any(r.get("skip_reason") not in report.PDF_HELPS for r in s)],
        # the tab's count: citations flagged on the abstract only, and every citation not checked
        "not_full": sum(map(report._abstract_only, groups["CHECK"])) + len(groups["NOT_CHECKED"]),
        "open_refs": open_refs,
        "rejected": [{"n": int(n), "title": title(int(n))} for n in input_data.get("refs", {})
                     if report.library_rejected(job_dir, int(n))],
        "rechecked": [item(r, False) for r in report._rechecked(groups["CHECK"] + groups["NO_PROBLEM"])],
        "rechecked_unscored": [{"number": r["citation_index"] + 1, "ref": r["ref_number"], "title": title(r["ref_number"]),
                                "before": where(r["before_library"]), "now": where(r), "claim": " ".join(r.get("claim", "").split())}
                               for r in report._rechecked(groups["NOT_CHECKED"])],
        "nothing_scored": bool(total) and len(groups["NOT_CHECKED"]) == total, "has_refs": bool(input_data.get("refs")),
        "dev": _dev_paper(job_dir, input_data, results, title, records) if dev else None,
        "abstracts": {str(k): a for k, a in abstracts.items() if a},
    }


def _records(job_dir: Path, n: int, cache: dict) -> tuple:
    """A reference's fetched record and full-text record (without its text, which can be 1 MB), read once per page."""
    if n not in cache:
        ft = report._fulltext(job_dir, n)
        cache[n] = report._fetched(job_dir, n), {**ft, "text": len(ft.get("text") or "")}
    return cache[n]


def _dev_citation(job_dir: Path, input_data: dict, r: dict, cache: dict) -> list:
    """The developer view of one citation, as (label, value) rows: what the model was given and what it answered."""
    n = r["ref_number"]
    ref, ft = _records(job_dir, n, cache)
    status = ref.get("status") or "not fetched"
    status = "found, no abstract" if status == "found" and not ref.get("abstract") else status
    abstract = " · ".join(str(x) for x in (status, ref.get("content_type") if ref.get("abstract") else None, ref.get("reason"),
                                           f"DOI {ref['doi']}" if ref.get("doi") else None,
                                           f"DOI from {ref['doi_from']}" if ref.get("doi_from") else None,
                                           f"{ref['fetch_s']} s" if ref.get("fetch_s") is not None else None) if x)
    full = " · ".join(str(x) for x in (r.get("full_text_status") or ft.get("status"), r.get("full_text_source") or ft.get("source"),
                                       ft.get("reason"), f"{ft['text']:,} chars" if ft.get("text") else None,
                                       f"{ft['fetch_s']} s" if ft.get("fetch_s") is not None else None) if x)
    rows = [("entry as printed", report._entry(input_data, n).get("ref_text") or "none"),
            ("entry the model saw", r.get("kev_entry") or "none"),
            ("claim as cut", r.get("kev_claim") or "none"),
            ("checked on", r.get("source") or "none"), ("abstract fetch", abstract), ("full text", full or "not fetched")]
    rows += [("refused copies", "; ".join(f"{c.get('source')} {c.get('url', '')} ({c.get('why')})" for c in ft["rejected_copies"]))] if ft.get("rejected_copies") else []
    rows += [("model answers", ", ".join(f"{k} {v:.3f}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in (r.get("kev") or {}).items()) or "none"),
             ("score", report._score(r["flag_score"]) + (f" (shown {report._score_of(r)})" if r.get("_chance") is not None else "")
              if r.get("flag_score") is not None else "none"),
             ("skip reason", r.get("skip_reason") or "none")]
    rows += [(k.replace("_", " "), str(r[k])) for k in ("standalone", "kev_year", "kev_context", "fragment") if r.get(k) is not None]
    rows += [("timing", ", ".join(f"{k} {v}" for k, v in r["timing"].items()))] if r.get("timing") else []
    return rows


def _dev_paper(job_dir: Path, input_data: dict, results: list, title, cache: dict) -> dict:
    """The developer view of a paper: verify_summary.json's timing and counts, the fetch misses (references and full
    texts not found, with their reasons), and report.fetch_trace's text."""
    summary = report._json(job_dir / "verify_summary.json")
    timing = summary.get("timing") or {}
    backoff = [f"{h}: {b.get('pauses', 0)} pauses, {b.get('skipped', 0)} skipped, " + ", ".join(f"{c}×{k}" for c, k in b.get("codes", {}).items())
               for h, b in (timing.get("http_backoff") or {}).items() if b.get("pauses") or b.get("skipped")]
    cited = sorted({r["ref_number"] for r in results})
    refs, fulltexts = [], []
    for n in cited:
        ref, ft = _records(job_dir, n, cache)
        if ref.get("status") != "found" or not ref.get("abstract"):
            status = "found, no abstract" if ref.get("status") == "found" else ref.get("status") or "not fetched"
            refs.append({"n": n, "title": title(n), "why": " · ".join(str(x) for x in (status, ref.get("reason") or ref.get("skip_reason"),
                                                                                         f"DOI {ref['doi']}" if ref.get("doi") else None,
                                                                                         f"DOI from {ref['doi_from']}" if ref.get("doi_from") else None) if x),
                         "entry": report._entry(input_data, n).get("ref_text") or ""})
        if ft and ft.get("status") != "found":
            fulltexts.append({"n": n, "title": title(n), "why": " · ".join(str(x) for x in (ft.get("status"), ft.get("reason")) if x)
                              + ("; refused: " + ", ".join(c.get("why", "") for c in ft["rejected_copies"]) if ft.get("rejected_copies") else "")
                              + (f"; library file not the paper: {ft['library_rejected']['file']}" if ft.get("library_rejected") else "")})
    return {"timing": [(k.removesuffix("_s").replace("_", " "), f"{v} s" if k.endswith("_s") else v) for k, v in timing.items() if k != "http_backoff"],
            "backoff": backoff,
            "counts": [(k.replace("_", " "), ", ".join(f"{a} {b}" for a, b in summary[k].items()) if isinstance(summary[k], dict) else summary[k])
                       for k in ("checker_model", "outcomes", "skip_reasons", "reference_list") if summary.get(k)],
            "refs": refs, "fulltexts": fulltexts, "cited": len(cited),
            "trace": report.fetch_trace(job_dir) if (job_dir / "fetch_trace.jsonl").exists() else ""}


# ---- pages ----

def _client() -> str:
    return request.headers.get("CF-Connecting-IP") or request.remote_addr or "?"


@app.before_request
def _gate():
    if not DEV and request.endpoint not in ("login", "static") and not session.get("ok"):
        return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        ip, now = _client(), time.time()
        _failed[ip] = [t for t in _failed[ip] if now - t < LOGIN_WINDOW_S]
        if len(_failed[ip]) >= LOGIN_TRIES:
            log.info("login locked %s", ip)
            return render_template("login.html", error="Too many wrong tries. Wait 15 minutes."), 429
        if hmac.compare_digest(request.form.get("password", "").encode(), PASSWORD.encode()):
            _failed.pop(ip, None)
            session.permanent, session["ok"] = True, True
            log.info("login ok %s", ip)
            return redirect(url_for("home"))
        _failed[ip].append(now)
        log.info("login wrong %s", ip)
        error = "Wrong password."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


def _mine() -> list:
    out = []
    for jid in reversed(session.get("jobs", [])):
        if (WORK / jid / "meta.json").exists():
            out.append(_meta(jid))
    return out


@app.route("/")
def home():
    return render_template("home.html", jobs=_mine(), max_mb=MAX_UPLOAD_MB, dev=DEV)


def _is_pdf(f) -> bool:
    head = f.stream.read(5)
    f.stream.seek(0)
    return head == b"%PDF-"


def _paper_suffix(f) -> str:
    """The upload's file type, by its content and name: .pdf, .docx (Word), .xml (JATS), .md or .txt; "" for others."""
    if _is_pdf(f):
        return ".pdf"
    suffix = Path(f.filename).suffix.lower()
    head = f.stream.read(4096)
    f.stream.seek(0)
    if suffix == ".docx" and head.startswith(b"PK"):
        try:
            with zipfile.ZipFile(f.stream) as z:
                ok = "word/document.xml" in z.namelist()
        except zipfile.BadZipFile:
            ok = False
        f.stream.seek(0)
        return ".docx" if ok else ""
    if bytes(1) in head:   # a NUL: not text
        return ""
    if suffix in (".xml", ".nxml") and re.search(rb"<article[\s>]", head):
        return ".xml"
    return suffix if suffix in (".md", ".txt") else ""


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("paper")
    if not f or not f.filename:
        flash("Choose a paper first.")
        return redirect(url_for("home"))
    suffix = _paper_suffix(f)
    if not suffix:
        flash(f"{f.filename} is not a PDF or a Word .docx file." +
              (" Save it as .docx in Word (File > Save As), or as PDF." if f.filename.lower().endswith((".doc", ".odt", ".rtf")) else ""))
        return redirect(url_for("home"))
    jid = secrets.token_urlsafe(12)
    ws = WORK / jid
    ws.mkdir(parents=True)
    m = {"id": jid, "filename": Path(f.filename).name[:150], "pdf": _safe_name(f.filename, suffix),
         "nickname": request.form.get("nickname", "").strip()[:60], "created": time.time(), "kind": "check",
         "state": "queued", "runs": 0}
    f.save(ws / m["pdf"])
    _save(m)
    log.info("upload %s %s (%s) from %s", jid, m["filename"], m["nickname"] or "no name", _client())
    _enqueue(m)
    session["jobs"] = (session.get("jobs", []) + [jid])[-50:]
    return redirect(url_for("job", jid=jid))


def _job_meta(jid: str) -> dict:
    if not ID_RE.match(jid) or not (WORK / jid / "meta.json").exists():
        abort(404)
    return _meta(jid)


@app.route("/r/<jid>")
def job(jid):
    m = _job_meta(jid)
    view = None
    if m.get("job") and (WORK / jid / m["job"] / "report.md").exists() and m["state"] != "running":
        view = report_view(WORK / jid / m["job"])
    progress = _progress(m) if m["state"] in ("queued", "running") else ""
    elapsed = int(time.time() - m.get("started", m["created"])) if progress else 0
    return render_template("job.html", m=m, v=view, progress=progress, elapsed=elapsed, survey=SURVEY_URL,
                           shown=LIST_SHOWN, base=url_for("job", jid=jid))


def _not_read(f, job_dir: Path, input_data: dict, n: int, doi: str) -> str:
    """Why a PDF attached for reference n would not be read by the rerun (fetch_full_text's own test on the bytes, with
    the titles the full-text step uses), as a sentence for the page; "" if it would be."""
    data = f.stream.read()
    f.stream.seek(0)
    titles = [report._fetched(job_dir, n).get("title") or report._entry(input_data, n).get("title"),
              _extract_title_from_ref(report._entry(input_data, n).get("ref_text") or "")]
    why = attached_pdf_refusal(data, doi, titles)
    if why == "no_text":
        return f"for [{n}] has no text to read (a scanned PDF?), so it was not added."
    if why == "not_the_reference":
        return (f"is not [{n}] {report._ref_name(job_dir, input_data, n)}: neither its DOI nor its title is on its first "
                f"pages, so it was not added. Attach that paper's PDF.")
    return ""


@app.route("/r/<jid>/pdfs", methods=["POST"])
def add_pdfs(jid):
    m = _job_meta(jid)
    if m["state"] not in ("done", "failed") or not m.get("job"):
        abort(409)
    job_dir = WORK / jid / m["job"]
    _, input_data = report._input(job_dir)
    saved, bad, refused = 0, [], []
    for key, f in request.files.items():
        n = int(key.removeprefix("ref_")) if key.startswith("ref_") and key[4:].isdigit() else None
        doi = report._ref_doi(job_dir, input_data, n) if n else None
        name = library_name(doi, report._entry(input_data, n).get("ref_text")) if n else None   # no DOI: the printed entry
        if not f or not f.filename or not name:
            continue
        if not _is_pdf(f):
            bad.append(f.filename)
            continue
        why = _not_read(f, job_dir, input_data, n, doi)
        if why:
            refused.append(f"{f.filename} {why}")
            log.info("reference PDF %s for [%d] refused: %s", jid, n, why)
            continue
        (WORK / jid / "library").mkdir(exist_ok=True)
        f.save(WORK / jid / "library" / f"{name}.pdf")
        saved += 1
    for msg in refused:
        flash(msg)
    if bad:
        flash("Not PDFs, left out: " + ", ".join(bad))
    if not saved:
        flash("No PDFs added.")
        return redirect(url_for("job", jid=jid) + "#notfull")
    m["kind"] = "rerun"
    _enqueue(m)
    log.info("reference PDFs %s: %d added", jid, saved)
    return redirect(url_for("job", jid=jid))


@app.route("/r/<jid>/read/<int:number>")
def model_read(jid, number):
    """What the model read for one citation (the reference entry, the abstract and the passages), loaded when a reader opens it: in the
    page itself these made about 1 MB for a 300-citation paper."""
    m = _job_meta(jid)
    if not m.get("job"):
        abort(404)
    return _read(WORK / jid / m["job"], number)


def _read(job_dir: Path, number: int):
    for p in (job_dir / "citations").glob(f"{number - 1:03d}_ref*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        return {"entry": r.get("kev_entry") or "", "context": r.get("kev_context") or "",
                "abstract": report._fetched(job_dir, r["ref_number"]).get("abstract") or "",
                "passages": r.get("retrieved") or r.get("evidence") or []}
    abort(404)


@app.route("/r/<jid>/delete", methods=["POST"])
def delete(jid):
    m = _job_meta(jid)
    if m["state"] in ("queued", "running"):
        flash("Wait until the check has finished, then delete it.")
        return redirect(url_for("job", jid=jid))
    shutil.rmtree(WORK / jid)
    log.info("delete %s %s", jid, m["filename"])
    session["jobs"] = [j for j in session.get("jobs", []) if j != jid]
    flash(f"Deleted {m['filename']} and its report.")
    return redirect(url_for("home"))


# ---- --dev only: any job folder under jobs/ (whole-paper runs, the labelled set's papers, uploads), read-only ----

def _dev_job(rel: str) -> Path:
    if not DEV:
        abort(404)
    job_dir = (JOBS / rel).resolve()
    if not job_dir.is_relative_to(JOBS.resolve()) or not (job_dir / "input.json").exists():
        abort(404)
    return job_dir


def _paper_name(job_dir: Path) -> str:
    return Path(report._input(job_dir)[0].get("source_pdf") or "").name


@app.route("/dev")
def dev_jobs():
    if not DEV:
        abort(404)
    dirs = sorted((p.parent for p in JOBS.glob("**/report.md")), key=lambda d: d.stat().st_mtime, reverse=True)
    rows = [{"rel": d.relative_to(JOBS).as_posix(), "paper": _paper_name(d)} for d in dirs if (d / "input.json").exists()]
    return render_template("dev.html", rows=rows)


@app.route("/dev/job/<path:rel>/read/<int:number>")
def dev_read(rel, number):
    return _read(_dev_job(rel), number)


@app.route("/dev/job/<path:rel>")
def dev_job(rel):
    return _dev_page(rel, False)


@app.route("/dev/debug/<path:rel>")
def dev_debug(rel):
    """The developer view: the report page with each card's inputs and answers, and the paper's timings and fetch misses."""
    return _dev_page(rel, True)


def _dev_page(rel: str, debug: bool):
    job_dir = _dev_job(rel)
    m = {"id": None, "filename": f"{_paper_name(job_dir) or 'job'} ({rel})", "state": "done", "runs": 0}
    return render_template("job.html", m=m, v=report_view(job_dir, dev=debug), progress="", elapsed=0, survey="",
                           shown=LIST_SHOWN, base=url_for("dev_job", rel=rel), readonly=True, rel=rel)


@app.route("/dev/quit", methods=["POST"])
def dev_quit():
    """Stops the dev server (a check it is running carries on to its end)."""
    if not DEV:
        abort(404)
    threading.Timer(0.2, os._exit, (0,)).start()
    return "stopping\n"


@app.context_processor
def _links():
    return {"paper_url": PAPER_URL, "code_url": CODE_URL}


@app.template_filter("when")
def _when(t) -> str:
    """When a paper was uploaded, by the server's clock: "10 Nov 15:21". The same paper uploaded twice is told apart by it."""
    lt = time.localtime(t)
    return f"{lt.tm_mday} {time.strftime('%b %H:%M', lt)}"


@app.template_filter("minutes")
def _minutes(seconds) -> str:
    seconds = int(seconds or 0)
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def main():
    """--dev: a local copy for development beside the live site, never behind the tunnel (which points at port 8000):
    port 8001 (CITECHECK_PORT), no password, uploads in jobs/alpha_dev, alpha/server_dev.log; /dev lists every job
    folder under jobs/ and opens it read-only, as a reader sees it or in the developer view (/dev/debug/...). Stop it with `curl -X POST http://127.0.0.1:8001/dev/quit`."""
    global PASSWORD, DEV, WORK, PORT
    parser = argparse.ArgumentParser(description="The web page. Port 8000 (8001 with --dev), or CITECHECK_PORT; "
                                                 "stop it with Ctrl+C.")
    parser.add_argument("--dev", action="store_true", help="a copy on this computer only: no password, port 8001, "
                                                           "uploads in jobs/alpha_dev, /dev lists every job folder")
    parser.add_argument("--open", action="store_true", help="open the page in the browser once it is up")
    args = parser.parse_args()
    DEV = args.dev
    if DEV:
        WORK, PORT = ROOT / "jobs" / "alpha_dev", int(os.environ.get("CITECHECK_PORT", "8001"))
        app.config["SESSION_COOKIE_SECURE"] = False   # plain http on 127.0.0.1; flash messages need the cookie
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(HERE / ("server_dev.log" if DEV else "server.log"), encoding="utf-8"),
                                  logging.StreamHandler()])
    PASSWORD = "" if DEV else _password()
    app.secret_key = _secret_key()
    WORK.mkdir(parents=True, exist_ok=True)
    _resume_queue()
    threading.Thread(target=_worker, daemon=True).start()
    print(f"CiteTriage web page{' (dev)' if DEV else ''} on http://127.0.0.1:{PORT} (jobs in {WORK})", flush=True)
    if args.open:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, (f"http://127.0.0.1:{PORT}/",)).start()
    serve(app, host="127.0.0.1", port=PORT, threads=8)


if __name__ == "__main__":
    main()
