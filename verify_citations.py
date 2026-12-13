"""
verify_citations.py — Score each citation in out_citations.json against its reference.

Per citation (verdict.py):
  1. Abstract (job_dir/refs/) and open-access full text (job_dir/fulltext/), fetched
     deterministically in PREFETCH_WORKERS threads, once per ref, cached in the job dir
  2. Skip if the ref isn't found, the claim is a data-source citation ("X were downloaded from
     Y"), or there is neither an abstract nor a text to retrieve from
  3. Retrieve the 10 full-text sentences closest to the claim (BM25), ask the decision model's yes/no
     questions on the abstract plus those sentences, combine the answers into a flag score.
     Grey-literature refs are scored on the page they link to (source "webpage"), papers without
     an abstract on the retrieved sentences alone (source "full_text")
  4. Write verdict SCORED with its flag score to job_dir/citations/NNN.json; report.py splits them by the cutoff
The decision model runs in SCORE_WORKERS threads, one per llama.cpp slot (model_server.py starts the server).

The SemanticCite checker path, UNCERTAIN-triggered full-text escalation and the LLM fetch agent
were removed 2026-10-29 (ROADMAP "Next steps" item 3); the checker client lives on in
experiments/semanticcite_checker.py for the experiments that score it.

Usage:
    python verify_citations.py out_citations.json                       (creates a new job dir)
    python verify_citations.py out_citations.json --job jobs/job_xxx    (resume)
    python verify_citations.py out_citations.json --job jobs/job_xxx --refs 17,18
"""

import argparse
import collections
import html
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

# Importing fetch_papers handles the sys.stdout UTF-8 wrapper as a side effect.
import fetch_papers
import http_client
from fetch_papers import fetch_ref
from fetch_full_text import fetch_fulltext_deterministic, fetch_page, library_files
import model_server
import verdict

# Fetching is network-bound; the decision model gets one thread per server slot (verdict.SERVER_ARGS).
PREFETCH_WORKERS = 8
SCORE_WORKERS = 4
SCORER = "stock"  # set by --scorer
PAPER_DOI = None  # the citing paper's own DOI (input "paper_doi"): no reference is matched to it
PAPER_YEAR = None  # the citing paper's year, for pairs with "year": true (paper_year)

# Minimum full-text length (chars) to retrieve from. Below this the fetch likely returned a
# redirect or paywall page, not the paper; the citation is scored on the abstract alone.
FULLTEXT_MIN_CHARS = 2000

# A page the decision model calls this likely to be an unrelated document or error page stays webpage_ref.
WRONG_DOC_MIN = 0.5

# Abort after this many decision-model errors in a row (server down); resume with --job.
MAX_CONSECUTIVE_ERRORS = 3

# Pre-filter for unambiguous data-source citations: "X were downloaded/obtained/retrieved from Y".
# Passive-voice data-provenance phrases cannot be factual claims about findings.
# Kept deliberately narrow — only patterns with near-zero false-positive risk across paper types.
_METHODS_RE = re.compile(
    r"\bwere\s+(downloaded|obtained|retrieved|extracted|accessed)\s+(from|via|through)\b",
    re.IGNORECASE,
)


def _is_methods_citation(claim: str) -> bool:
    return bool(_METHODS_RE.search(claim))


def _unescape(text):
    """HTML entities to characters: Europe PMC's XML and scraped pages keep "&lt;", "&gt;", "&amp;" once the tags are
    stripped (83% of Europe PMC full texts in the QC corpus; 1,665 of 14,341 citations had one in a passage the model
    read, "p &lt; 0.05"). Here rather than at fetch, so cached texts get it too."""
    return html.unescape(text) if text and "&" in text else text


_CLAIM_MARKER_RE = re.compile(r"\[[^\]]*\]|\(\s*[\d\s,;–\-]+\)")


def not_a_sentence(claim: str) -> bool:
    """A table cell, a sentence fragment or an author line taken as a citing sentence: under 3 words of 3+ letters
    once the markers are out ("Other 9 (18 %) [8, 29, 39]", "Severe[1]: 35.3%", "Stengel [a][,][b][,][1], P.",
    "elicited antibodies (30)."). QC 2026-11-09: 131 of 14,341 citations on 124 papers, 65 of them in CHECK, every
    one read; none of the 2,237 labelled citations. "More digits than letters" also caught table rows but one
    labelled claim too (rates with CIs), so it is not used."""
    bare = _CLAIM_MARKER_RE.sub(" ", claim)
    return len(re.findall(r"[^\W\d_]{3,}", bare)) < 3


def set_pair(args: argparse.Namespace) -> None:
    """The scorer and the weights. A resumed job keeps its own: its answers and cuts belong to them."""
    global SCORER
    config = Path(args.job) / "config.json" if args.job else None
    if config and config.exists():
        job = json.loads(config.read_text(encoding="utf-8"))
        SCORER = job.get("scorer", "stock")
        verdict.use_params(job.get("params", "verdict_params.json"))   # jobs older than the pair file were d3-nano's
    else:
        SCORER = args.scorer


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _log(msg: str):
    """Print with a HH:MM:SS timestamp prefix."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


class _Tee:
    """Write to both the original stdout and run.log simultaneously."""
    def __init__(self, original, logfile):
        self._orig = original
        self._log = logfile
    def write(self, data):
        self._orig.write(data)
        self._log.write(data)
        self._log.flush()
    def flush(self):
        self._orig.flush()
    def isatty(self):
        return False


# ---------------------------------------------------------------------------
# Thread-safe fetching, cached per ref in the job dir
# ---------------------------------------------------------------------------

_ref_fetch_locks: dict = {}
_ref_fetch_locks_mu = threading.Lock()


def _get_ref_lock(key) -> threading.Lock:
    with _ref_fetch_locks_mu:
        if key not in _ref_fetch_locks:
            _ref_fetch_locks[key] = threading.Lock()
        return _ref_fetch_locks[key]


def _load_or_fetch_ref(ref_number: int, job_dir: Path, refs: dict) -> dict:
    """Cached abstract result (refs/NNN.json), or fetch it and cache it. Thread-safe."""
    ref_path = job_dir / "refs" / f"{ref_number:03d}.json"
    with _get_ref_lock(("abstract", ref_number)):
        if ref_path.exists():
            return json.loads(ref_path.read_text(encoding="utf-8"))
        _log(f"    [fetch] ref {ref_number} — fetching abstract")
        t0 = time.time()
        result = fetch_ref({"ref_number": ref_number, **refs.get(str(ref_number), {}), "citing_doi": PAPER_DOI})
        result["fetch_s"] = round(time.time() - t0, 1)
        ref_path.parent.mkdir(exist_ok=True)
        ref_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def shared_doi(job_dir: Path, refs: dict) -> list:
    """References with different entries that resolved to one DOI: at least one match is likely wrong (two WHODAS
    entries matched the citing paper, 2026-11-09). A check, logged and counted; nothing is changed."""
    def same(a, b):   # one entry printed twice ("Zhang NN, Li XF, ..." and "Zhang N, Li XF, et al"): titles match
        ta, tb = (refs.get(str(n), {}).get("ref_text") or "" for n in (a, b))
        return bool(ta and tb) and (fetch_papers._title_matches_ref(fetch_papers._extract_title_from_ref(ta), tb)
                                    or fetch_papers._title_matches_ref(fetch_papers._extract_title_from_ref(tb), ta))
    by_doi = collections.defaultdict(list)
    for p in (job_dir / "refs").glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") == "found" and r.get("doi"):
            by_doi[r["doi"].lower()].append(int(r["ref_number"]))
    out = []
    for doi, ns in sorted(by_doi.items()):
        if len(ns) > 1 and not all(same(ns[0], n) for n in ns[1:]):
            out.append({"doi": doi, "refs": sorted(ns)})
            _log(f"Check: references {', '.join(f'[{n}]' for n in sorted(ns))} differ but resolved to one DOI, {doi}; "
                 f"at least one match may be wrong")
    return out


def _new_in_library(ref_number: int, job_dir: Path, refs: dict, source: Optional[str]) -> bool:
    """A library/ file now exists for this reference, and what was read before (`source`) was not it: the second run
    after someone saved the PDF the report asked for."""
    if source == "library":
        return False
    ref_path = job_dir / "refs" / f"{ref_number:03d}.json"
    doi = (json.loads(ref_path.read_text(encoding="utf-8")).get("doi") if ref_path.exists() else None) \
        or refs.get(str(ref_number), {}).get("doi")
    files = library_files(doi, refs.get(str(ref_number), {}).get("ref_text"))
    ft_path = job_dir / "fulltext" / f"{ref_number:03d}.json"
    rejected = json.loads(ft_path.read_text(encoding="utf-8")).get("library_rejected") if ft_path.exists() else None
    if rejected and any(f.name == rejected["file"] and f.stat().st_size == rejected["size"] for f in files):
        return False   # this very file was looked at and is not the reference; a replaced one is read
    return bool(files)


def _load_or_fetch_fulltext(ref_number: int, ref_result: dict, refs: dict, job_dir: Path) -> dict:
    """Full text for retrieval: cached fulltext/NNN.json if this path wrote it, else the
    deterministic fetcher. Records from older runs (25k cap, web-search or
    agent texts; no retrieval_fetch flag) are refetched, and so is a record made before a library/
    file was saved for the reference. Thread-safe."""
    ft_path = job_dir / "fulltext" / f"{ref_number:03d}.json"
    with _get_ref_lock(("fulltext", ref_number)):
        if ft_path.exists():
            cached = json.loads(ft_path.read_text(encoding="utf-8"))
            if cached.get("retrieval_fetch") and not _new_in_library(ref_number, job_dir, refs, cached.get("source")):
                return cached
        _log(f"    [fulltext] ref {ref_number} — fetching")
        entry = {"ref_number": ref_number, **refs.get(str(ref_number), {})}
        if ref_result.get("doi"):
            entry["doi"] = ref_result["doi"]
        if ref_result.get("title"):
            entry["title"] = ref_result["title"]
        if ref_result.get("abstract") and ref_result.get("content_type") == "abstract":
            entry["abstract"] = ref_result["abstract"]   # fetch_full_text.not_the_paper
        t0 = time.time()
        if ref_result.get("content_type") != "webpage":
            result = fetch_fulltext_deterministic(entry)
        else:
            result = fetch_page(entry["url"], ref_number)
        result = result or {"status": "not_found", "ref_number": ref_number}
        result["retrieval_fetch"] = True
        result["fetch_s"] = round(time.time() - t0, 1)
        ft_path.parent.mkdir(exist_ok=True)
        ft_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def _prefetch(ref_number: int, job_dir: Path, refs: dict) -> dict:
    """The abstract, then the full text or page; each stage's time in the fetch trace."""
    t0 = time.time()
    http_client.trace_as(ref_number, "abstract")
    ref_result = _load_or_fetch_ref(ref_number, job_dir, refs)
    http_client.trace_event("stage", "abstract", t0)
    entry = refs.get(str(ref_number), {})
    if ref_result.get("status") == "found" or library_files(entry.get("doi"), entry.get("ref_text")):   # not found: a PDF by hand
        t0 = time.time()
        http_client.trace_as(ref_number, "fulltext")
        _load_or_fetch_fulltext(ref_number, ref_result, refs, job_dir)
        http_client.trace_event("stage", "fulltext", t0)
    http_client.trace_as(None, None)
    return ref_result


def fetch_all(refs: dict, numbers: list, job_dir: Path, pool: ThreadPoolExecutor, record: dict) -> tuple:
    """The fetch half of run: DOIs from the citing paper's reference list in Crossref (into refs, `record` gets its
    Crossref record), DOIs for the entries still without one from PubMed's title search, Crossref's searches for the
    rest started in their own threads, the bulk index lookups, then
    _prefetch once per reference on `pool`, in the order of `numbers` (each citation's ref_number, in citation order).
    Returns (listed DOIs, matched DOIs, {ref_number: future}); the fetch trace starts here."""
    http_client.trace_reset()
    t0 = time.time()
    listed = fetch_papers.listed_dois(PAPER_DOI, refs, record)   # every printed entry: a list without text pairs by position
    http_client.trace_event("wait", "reference_list", t0, None, paired=len(listed))
    for n, doi in listed.items():   # in memory only: input.json keeps the entries as printed
        refs[n] = {**refs[n], "listed_doi": doi}
    t0 = time.time()
    http_client.trace_as(None, "prefill")
    todo = {str(n): refs[str(n)] for n in dict.fromkeys(numbers)   # cited, and not fetched by an earlier run of the job
            if str(n) in refs and not (job_dir / "refs" / f"{n:03d}.json").exists()}
    matched = fetch_papers.title_dois(todo)   # a draft's entries: one PubMed search per 50, not a Crossref search each
    http_client.trace_event("wait", "title_search", t0, None, paired=len(matched))
    http_client.trace_as(None, None)
    for n, doi in matched.items():
        refs[n] = {**refs[n], "matched_doi": doi}
    fetch_papers.crossref_ahead({n: refs[n] for n in todo})   # the entries still without a DOI: their searches start now
    if PAPER_DOI:
        _log(f"  Reference list of {PAPER_DOI} in Crossref: a DOI for {len(listed)} entries printed without one")
    # Europe PMC's bulk lookup, never cached (0.4 to 50 s), in the background: only record lookups wait for it
    fetch_papers.prefill([refs.get(str(n), {}) for n in numbers], wait=False)
    futures = {n: pool.submit(_prefetch, n, job_dir, refs) for n in dict.fromkeys(numbers)}
    return listed, matched, futures


# ---------------------------------------------------------------------------
# Per-citation verification
# ---------------------------------------------------------------------------

def verify_citation(citation_index: int, citation: dict, job_dir: Path, refs: dict,
                    ref_result: dict, model_url: str = verdict.MODEL_URL) -> dict:
    """Score one citation with the decision model on the abstract + retrieved full-text sentences (verdict.py)."""
    ref_number = citation["ref_number"]
    claim = citation["claim"]
    base = {"citation_index": citation_index, "ref_number": ref_number, "claim": claim}
    t_start = time.time()

    def skipped(reason, **extra):
        return {**base, "verdict": None, "skipped": True, "skip_reason": reason, **extra,
                "timing": {"total_s": round(time.time() - t_start, 1)}}

    found = ref_result.get("status") == "found"
    entry = refs.get(str(ref_number), {})
    if not found and not library_files(entry.get("doi"), entry.get("ref_text")):   # a reference not found can have a PDF by hand
        return skipped("ref_not_found")
    if _is_methods_citation(claim):
        return skipped("methods_citation", citation_type="methods")
    if not_a_sentence(claim):
        return skipped("not_a_sentence")
    cut = verdict.params().get("fragment_min")
    if cut is not None and SCORER != "readout":  # readout mixes endpoints: not asked there
        p = verdict.fragment(" ".join(claim.split()), ref_number, model_url)
        if p >= cut:
            return skipped("fragment", fragment=round(p, 3))
    webpage = ref_result.get("content_type") == "webpage"
    abstract = _unescape(None if webpage else ref_result.get("abstract"))

    t0 = time.time()
    ft = _load_or_fetch_fulltext(ref_number, ref_result, refs, job_dir)  # normally cached by _prefetch
    t_fulltext = time.time() - t0
    text = _unescape(ft.get("text") if ft.get("status") == "found" else None)
    if text and len(text) < FULLTEXT_MIN_CHARS:
        text = None
    if not abstract and not text:
        return skipped("webpage_ref" if webpage else "no_abstract" if found else "ref_not_found")

    # The models were fitted on claims whose cited group reads [1] and other groups [2], [3], ...
    marked, marked_ref = verdict.mark_claim(claim, ref_number, citation.get("marker"),
                                            citation.get("sentence_markers", ()))
    marked = verdict.cut_claim(verdict.join_breaks(marked))
    retrieved = verdict.retrieve(marked, abstract or "", text) if text else []
    if not abstract and not retrieved:
        return skipped("webpage_ref" if webpage else "no_abstract" if found else "ref_not_found")
    entry = None if SCORER == "readout" else verdict.entry_text(refs.get(str(ref_number), {}).get("ref_text"))
    year = PAPER_YEAR if SCORER != "readout" and verdict.params().get("year") else None
    gate, prev, context, alone = verdict.params().get("prev_gate"), citation.get("prev_sentence"), None, None
    t0 = time.time()
    try:
        if gate is not None and prev and SCORER != "readout":   # the sentence before, for a claim that points back to it
            alone = verdict.standalone(" ".join(claim.split()), ref_number, model_url)   # asked with fragment: no extra read
            context = verdict.context_text(prev) if 1 - alone >= gate else None
        ask = verdict.readout_ask if SCORER == "readout" else verdict.ask_model
        answers = ask({"ref_number": marked_ref, "claim": marked, "entry": entry, "year": year, "context": context,
                       "abstract": verdict.reference_text(abstract, retrieved)}, model_url,
                      also=("wrong_doc",) if webpage else ())
    except Exception as e:
        # The URL in skip_reason marks it as a server error: counted towards the abort, redone on resume.
        return {**base, "verdict": None, "skipped": True, "skip_reason": f"error: decision model at {model_url}: {e}",
                "timing": {"fulltext_s": round(t_fulltext, 1), "total_s": round(time.time() - t_start, 1)}}
    t_check = time.time() - t0
    if webpage and answers["wrong_doc"] >= WRONG_DOC_MIN:
        return skipped("webpage_ref")

    return {
        **base,
        "verdict": "SCORED",  # report.py applies the cutoff to flag_score
        "flag_score": round(verdict.score(answers, "top10" if retrieved else "abstract"), 3),
        "citation_type": "factual",
        "source": ("webpage" if webpage else "abstract+full_text" if abstract and retrieved
                   else "full_text" if retrieved else "abstract"),
        "full_text_status": ft.get("status"),
        "full_text_source": ft.get("source"),
        # The three best BM25 matches, best first; "retrieved" is what the model saw, in document order.
        "evidence": [s for _, s in sorted(retrieved)[:3]],
        "retrieved": [s for _, s in retrieved],
        "kev_claim": marked,
        "kev_entry": entry,
        "kev_year": year,
        "kev_context": context,   # the sentence before, when the gate gave it to the model
        "standalone": None if alone is None else round(alone, 3),   # P(yes) it reads alone; asked only with a sentence before
        "kev": answers,
        "missing_numbers": verdict.missing_numbers(marked, verdict.reference_text(abstract, retrieved)),
        "cited_with": verdict.cited_with(claim, ref_number, citation.get("marker"), citation.get("sentence_markers", ())),
        "skipped": False,
        "skip_reason": None,
        "timing": {"check_s": round(t_check, 1), "fulltext_s": round(t_fulltext, 1),
                   "total_s": round(time.time() - t_start, 1)},
    }


def _is_server_error(result: dict, model_url: str) -> bool:
    # "Kev-4B at": jobs from before the pipeline moved to d3-nano, still redone on resume. localhost is 127.0.0.1: jobs
    # from before the default moved.
    def same(s):
        return s.replace("//localhost:", "//127.0.0.1:")
    return same(result.get("skip_reason") or "").startswith(
        (f"error: decision model at {same(model_url)}", f"error: Kev-4B at {same(model_url)}"))


def _result_line(result: dict) -> str:
    t = result.get("timing", {})
    if result["skipped"]:
        return f"→ SKIPPED ({result['skip_reason']})"
    return (f"→ {result['verdict']}  [{result['source']}]  score {result['flag_score']:+.2f}"
            f"    check={t.get('check_s', 0):.1f}s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def claim_only_pass(results: list, citations_dir: Path, model_url: str) -> None:
    """The readout scorer's claim-only answers, which only feed the report's methods note, after all the reads (verdict.readout_ask)."""
    def one(r):
        f = {"ref": 1 if "[1]" in r["kev_claim"] else r["ref_number"], "claim": r["kev_claim"], "abstract": ""}
        r["kev"].update(verdict.claim_only(f, model_url))
        path = citations_dir / f"{r['citation_index']:03d}_ref{r['ref_number']:03d}.json"
        path.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=SCORE_WORKERS) as pool:
        list(pool.map(one, [r for r in results if r.get("verdict") == "SCORED" and "methods_claimonly" not in r["kev"]]))


def add_options(parser: argparse.ArgumentParser) -> None:
    """Everything but the input file; check_paper.py takes the same options."""
    parser.add_argument(
        "--job", default=None,
        help="Existing job dir to use (reads cached refs, writes citations/). "
             "If omitted, a new job dir is created.",
    )
    parser.add_argument(
        "--refs", default=None,
        help="Comma-separated ref numbers to verify (e.g. 17,18). Default: all citations.",
    )
    parser.add_argument("--scorer", choices=verdict.SCORERS, default="stock",
                        help="stock: the pair's answers and regression (d3-mini, one read). readout: stock d3-nano, one read, "
                             "with weights fitted on human labels (verdict_readout.json). A resumed job keeps its own.")
    parser.add_argument("--model-url", default=verdict.MODEL_URL,
                        help="llama.cpp server with the decision model. Used if running, otherwise started and "
                             "stopped again at exit.")
    parser.add_argument("--llama-server", default=None,
                        help="llama-server binary, if one has to be started. Default: $LLAMA_SERVER, a ROCm build "
                             "in llms/, llama-server on PATH.")
    parser.add_argument("--model", default=None,
                        help="GGUF to load, if a server has to be started. Default: $CITECHECK_MODEL, "
                             "then the model the scores are fitted on (llms/screen/d3mini/vllm-d3-mini-Q4_K_M.gguf).")
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Don't use the cross-run HTTP cache (http_cache.sqlite) — for measuring fetch time.",
    )


def run(args: argparse.Namespace) -> Path:
    """Verify args.citations_json and write the report; returns the report's path."""
    if not args.no_cache:
        http_client.enable_http_cache()
    model_url = args.model_url
    server_start_s = 0.0
    set_pair(args)
    # Checked first, so that a missing binary or model leaves no job dir behind.
    server = None if model_server.server_running(model_url) else model_server.server_paths(args.llama_server, args.model, SCORER)

    with open(args.citations_json, encoding="utf-8") as f:
        data = json.load(f)
    refs = data["refs"]
    citations = data["citations"]
    global PAPER_DOI, PAPER_YEAR
    PAPER_DOI = data.get("paper_doi")
    # Author-year citations: the markers of every citation in the same sentence, in order, so
    # mark_claim can number the others [2], [3], ... (before --refs drops any)
    markers = collections.defaultdict(list)
    for c in citations:
        if c.get("marker"):
            markers[c["claim"]].append(c["marker"])
    for c in citations:
        if c.get("marker"):
            c["sentence_markers"] = markers[c["claim"]]
    if args.refs:
        selected = set(int(r) for r in args.refs.split(","))
        citations = [c for c in citations if c["ref_number"] in selected]

    if args.job:
        job_dir = Path(args.job)
    else:
        job_id = datetime.now().strftime("job_%Y%m%d_%H%M%S")
        job_dir = Path("jobs") / job_id
        (job_dir / "refs").mkdir(parents=True)
        (job_dir / "input.json").write_text(
            Path(args.citations_json).read_text(encoding="utf-8"), encoding="utf-8"
        )
        _log(f"Job: {job_id}")
    citations_dir = job_dir / "citations"
    citations_dir.mkdir(exist_ok=True)

    # Tee all stdout to run.log so timing/fetch details survive after the run.
    log_file = open(job_dir / "run.log", "a", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, log_file)

    print(f"Decision model server at {model_url}... ", end="", flush=True)
    proc = None
    if server:   # waited for once the fetches are under way: its 3-4 s of loading overlap them
        print("not running — starting")
        server_args = verdict.SERVER_ARGS + (verdict.READOUT_SERVER_ARGS if SCORER == "readout" else ())
        t_server = time.time()
        proc = model_server.llamacpp_launch(model_url, *server, server_args, job_dir / "llama-server.log")
    else:
        print("ok (already running, left running)")

    t_run_start = time.time()
    results = []
    # Resume: keep cached verdicts except model server errors and citations of a reference whose PDF was saved in
    # library/ since (the two-run loop: the report lists the PDFs to get, the second run reads them).
    # A citation checked again for its new PDF keeps what the earlier run gave it (before_library), so the report can
    # show what the PDF changed.
    todo, from_library, before = [], set(), {}
    for idx, c in enumerate(citations):
        out_path = citations_dir / f"{idx:03d}_ref{c['ref_number']:03d}.json"
        if out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if _new_in_library(c["ref_number"], job_dir, refs, cached.get("full_text_source")):
                from_library.add(c["ref_number"])
                before[idx] = {k: cached.get(k) for k in ("flag_score", "source", "skipped", "skip_reason")}
            elif not _is_server_error(cached, model_url):
                results.append(cached)
                continue
        todo.append(idx)
    fetch_pool = ThreadPoolExecutor(max_workers=PREFETCH_WORKERS, thread_name_prefix="fetch")
    record = {}   # the citing paper's year, from the same Crossref answer
    listed, matched, fetch_futures = fetch_all(refs, [citations[idx]["ref_number"] for idx in todo], job_dir, fetch_pool, record)
    # A resumed job keeps its year; else the input's (JATS), the Crossref record's, today's (a draft is current)
    old = json.loads((job_dir / "config.json").read_text(encoding="utf-8")) if (job_dir / "config.json").exists() else {}
    PAPER_YEAR, year_from = next((y, f) for y, f in ((old.get("paper_year"), old.get("paper_year_from")),
                                                      (data.get("paper_year"), data.get("paper_year_from") or "input"),
                                                      (record.get("year"), "crossref"), (datetime.now().year, "today")) if y)
    if old and "paper_year" not in old:   # a job from before the year was kept: kept from now on
        (job_dir / "config.json").write_text(json.dumps({**old, "paper_year": PAPER_YEAR, "paper_year_from": year_from},
                                                        indent=2), encoding="utf-8")
    if proc:
        try:
            model_server.llamacpp_wait(model_url, proc, job_dir / "llama-server.log")
        except SystemExit:
            fetch_pool.shutdown(wait=False, cancel_futures=True)
            raise
        server_start_s = round(time.time() - t_server, 1)
    served, fitted = model_server.served_model(model_url), Path(model_server.find_model(args.model, SCORER)).stem
    if not server and served not in (fitted, "decision model"):
        _log(f"WARNING: the running server has {served}; these scores are fitted on {fitted}. Stop it, or the scores mean nothing.")
    scorer = f"{served} (verdict.py)"
    if not args.job:
        (job_dir / "config.json").write_text(json.dumps({
            "job_id": job_id,
            "input_file": str(args.citations_json),
            "source_pdf": data.get("source_pdf", ""),
            "checker_model": scorer,
            "checker_url": model_url,
            "fetcher": "keyless",   # the only fetcher since 2026-11-26; kept so old and new jobs read alike
            "web_search": False,
            "scorer": SCORER,
            "params": verdict.PARAMS_PATH.name,
            "paper_year": PAPER_YEAR,
            "paper_year_from": year_from,
            **verdict.cuts(SCORER),  # the job keeps the cuts made for its scores' weights
            "timestamp": datetime.now().isoformat(),
            "total_citations": len(citations),
        }, indent=2), encoding="utf-8")

    _log(f"Job dir:  {job_dir}")
    _log(f"Scorer:   {scorer}, {SCORER}  [@ {model_url}]")
    _log(f"Citations: {len(citations)}  |  {PREFETCH_WORKERS} fetch threads, {SCORE_WORKERS} model threads")
    print()

    counts = collections.Counter()
    skip_reasons = collections.Counter()
    if len(todo) < len(citations):
        _log(f"Resuming: {len(citations) - len(todo)} citation(s) already verified")
    if from_library:
        _log(f"New in library/: {len(from_library)} reference(s), their citations are checked again")

    score_pool = ThreadPoolExecutor(max_workers=SCORE_WORKERS, thread_name_prefix="kev")

    def _task(idx: int) -> dict:
        c = citations[idx]
        try:
            ref_result = fetch_futures[c["ref_number"]].result()
            return verify_citation(idx, c, job_dir, refs, ref_result, model_url)
        except Exception as e:
            return {"citation_index": idx, "ref_number": c["ref_number"], "claim": c["claim"],
                    "verdict": None, "skipped": True, "skip_reason": f"error: {e}"}

    futures = [(idx, score_pool.submit(_task, idx)) for idx in todo]
    consecutive_errors = 0
    for n_done, (idx, fut) in enumerate(futures, 1):
        c = citations[idx]
        result = fut.result()
        if idx in before:
            result["before_library"] = before[idx]
        (citations_dir / f"{idx:03d}_ref{c['ref_number']:03d}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(result)
        claim_preview = c["claim"][:80].replace("\n", " ")
        _log(f"[{n_done}/{len(todo)}] ref {c['ref_number']}  {claim_preview!r}")
        _log(f"    {_result_line(result)}\n")

        consecutive_errors = consecutive_errors + 1 if _is_server_error(result, model_url) else 0
        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            _log(f"\nABORTING: {consecutive_errors} decision-model errors in a row. Last: {result['skip_reason']}\n"
                 f"The server must be llama.cpp build >= {model_server.MIN_LLAMACPP_BUILD} (/v1/systemone) with a decision model. "
                 f"Resume with: --job {job_dir}")
            score_pool.shutdown(wait=False, cancel_futures=True)
            fetch_pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(f"Aborted on decision-model errors, see {job_dir / 'run.log'}. Resume with: --job {job_dir}")
    score_pool.shutdown()
    fetch_pool.shutdown()
    if SCORER == "readout":
        claim_only_pass(results, citations_dir, model_url)

    for r in results:
        if r.get("skipped"):
            counts["skipped"] += 1
            skip_reasons[(r.get("skip_reason") or "?").split(":")[0]] += 1
        else:
            counts[r.get("verdict") or "?"] += 1

    # ---------------------------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------------------------
    t_total_run = time.time() - t_run_start
    ft_fetch = [json.loads(p.read_text(encoding="utf-8")).get("fetch_s", 0)
                for p in (job_dir / "fulltext").glob("*.json")] if (job_dir / "fulltext").exists() else []
    ab_fetch = [json.loads(p.read_text(encoding="utf-8")).get("fetch_s", 0)
                for p in (job_dir / "refs").glob("*.json")]
    timing_summary = {
        "total_wall_s": round(t_total_run, 1),
        "server_start_s": server_start_s,
        "prefill_s": fetch_papers.prefill_s,
        "check_s": round(sum(r.get("timing", {}).get("check_s", 0) for r in results), 1),
        "abstract_fetch_s": round(sum(ab_fetch), 1),
        "fulltext_fetch_s": round(sum(ft_fetch), 1),
        "avg_per_citation_s": round(t_total_run / len(results), 2) if results else 0,
        "http_backoff": http_client.backoff_stats(),
    }
    import report as _report
    config = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    summary = {
        "job_dir": str(job_dir),
        "checker_model": scorer,
        "total": len(results),
        "outcomes": {k: len(v) for k, v in _report._outcomes(results, config.get("read_cut"), config.get("read_cut_abstract")).items()},
        "verdicts": dict(counts),
        "skip_reasons": dict(skip_reasons),
        "shared_doi": shared_doi(job_dir, refs),
        "reference_list": {"paired": len(listed),   # DOIs from the citing paper's list in Crossref (listed_dois)
                           "used": sum(1 for p in (job_dir / "refs").glob("*.json")
                                       if json.loads(p.read_text(encoding="utf-8")).get("doi_from") == "reference_list")},
        "title_search": {"paired": len(matched),   # DOIs from PubMed's title search for entries without one (title_dois)
                         "used": sum(1 for p in (job_dir / "refs").glob("*.json")
                                     if json.loads(p.read_text(encoding="utf-8")).get("doi_from") == "title_search")},
        "timing": timing_summary,
    }
    (job_dir / "verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(job_dir / "fetch_trace.jsonl", "w", encoding="utf-8") as f:   # this run's; report.py --fetch-trace
        f.writelines(json.dumps(e) + "\n" for e in list(http_client.trace))

    print()
    _log("Done.")
    for k, v in counts.items():
        print(f"  {k + ':':<21}{v}")
    for k, v in skip_reasons.most_common():
        print(f"    {k + ':':<19}{v}")
    print(f"  {job_dir}/citations/")
    print(f"\nTiming  ({t_total_run/60:.1f} min wall)")
    print(f"  model (serial sum):  {timing_summary['check_s']/60:.1f} min")
    print(f"  full-text fetch:     {timing_summary['fulltext_fetch_s']/60:.1f} min (thread time, this job's refs)")
    print(f"  avg/citation:        {timing_summary['avg_per_citation_s']:.2f}s")
    for host, b in timing_summary["http_backoff"].items():
        print(f"  backoff {host}: paused {b['pauses']}x, {b['skipped']} requests skipped, answers {b['codes']}")

    import report as _report
    report_path = job_dir / "report.md"
    report_path.write_text(_report.generate(job_dir), encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("citations_json")
    add_options(parser)
    print(f"\nReport: {run(parser.parse_args())}")


if __name__ == "__main__":
    main()
