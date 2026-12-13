"""Whole-paper time on the bioRxiv sample, cold and warm, as `check_paper.py paper.pdf --quiet` runs it (ROADMAP 16).

    python experiments/biorxiv/speed.py server                  # start the model server, keep it up (background)
    python experiments/biorxiv/speed.py run RUN cold|warm [id ...]   # default ids: sample30.txt
    python experiments/biorxiv/speed.py table RUN               # RUN/speed.csv, RUN/paper_phases.json, a summary

Each paper runs check_paper.py in its own folder RUN/<phase>/<id>/ (out_citations.json, jobs/job_xxx/) with its own
HTTP cache RUN/cache/<id>.sqlite (CITECHECK_HTTP_CACHE): cold needs the file absent, warm reuses what cold left. The
main http_cache.sqlite is not touched. The model server is started once (`server`), so its start is not in any
paper's time; check_paper.py finds it on /health. Extraction is timed in the child around extract_to_json; the rest
comes from the job: verify_summary.json (wall, thread sums of fetch and scoring, http_backoff) and run.log (stamped to
the second: fetch and scoring spans, as paper/figures/pipeline.py reads them). Run from the repo root.
"""
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/Scripts/python.exe")
PAPER_TIMEOUT_S = 600   # one paper's check past this is killed and recorded as rc "timeout" (the slowest clean run: 100 s)
PDFS = ROOT / "datasets/biorxiv10k/test2000"   # the whole test split unpacked; sample30/ holds the same files for the 30
# SPEED_SAMPLE names the id list (default sample30.txt; sample100.txt is the same seeded draw at 100, the 30 first)
IDS = [l.strip() for l in open(ROOT / "experiments/biorxiv" / os.environ.get("SPEED_SAMPLE", "sample30.txt"))
       if l.strip() and not l.startswith("#")]


def child(pdf):
    """check_paper.main() with extract_to_json timed; writes extract_s.json beside out_citations.json."""
    sys.path.insert(0, str(ROOT))
    import citation_extract
    import check_paper
    inner = citation_extract.extract_to_json

    def timed(*a, **k):
        t = time.time()
        out = inner(*a, **k)
        Path("extract_s.json").write_text(json.dumps({"extract_s": round(time.time() - t, 2)}))
        return out
    citation_extract.extract_to_json = timed
    sys.argv = ["check_paper.py", pdf, "--quiet"]
    check_paper.main()


def server():
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import model_server
    import verdict
    binary, model = model_server.server_paths()
    t = time.time()
    log = ROOT / "jobs/speed_biorxiv_20261124/llama_server.log"
    model_server.llamacpp_wait(verdict.MODEL_URL, model_server.llamacpp_launch(verdict.MODEL_URL, binary, model, verdict.SERVER_ARGS, log), log)
    (log.parent / "server_start.json").write_text(json.dumps({"server_start_s": round(time.time() - t, 1),
                                                              "binary": binary, "model": model}))
    print("server up", round(time.time() - t, 1), "s", flush=True)
    while True:
        time.sleep(3600)


def run(out, phase, ids):
    for pid in ids:
        work = out / phase / pid
        cache = out / "cache" / (pid + ".sqlite")
        if (work / "done.json").exists():
            continue
        if phase == "cold" and cache.exists():
            sys.exit(f"{cache} exists: a cold run needs an empty cache")
        if phase == "warm" and not cache.exists():   # cold ended before any fetch (2026-12-01: 161687v1, no citations found)
            cold = out / "cold" / pid / "done.json"
            if not cold.exists():
                sys.exit(f"{cache} missing: run cold first")
            print(f"warm {pid}: skipped, its cold run made no cache (rc={json.loads(cold.read_text())['rc']})", flush=True)
            continue
        work.mkdir(parents=True, exist_ok=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CITECHECK_HTTP_CACHE=str(cache), PYTHONIOENCODING="utf-8")
        t = time.time()
        with open(work / "check.log", "w", encoding="utf-8") as log:
            p = subprocess.Popen([PY, str(Path(__file__).resolve()), "child", str(PDFS / pid / (pid + ".pdf"))],
                                 cwd=work, env=env, stdout=log, stderr=log)
            try:
                rc = p.wait(timeout=PAPER_TIMEOUT_S)
            except subprocess.TimeoutExpired:   # a hang (2026-12-01: 138222v1's extraction, 38 min): kill the tree, go on
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                p.wait()
                rc = "timeout"
                if phase == "cold":             # its warm rerun would hang the same way
                    (out / "warm" / pid).mkdir(parents=True, exist_ok=True)
                    (out / "warm" / pid / "done.json").write_text(json.dumps(
                        {"process_wall_s": None, "rc": "timeout", "skipped": f"cold run over {PAPER_TIMEOUT_S} s"}))
        wall = round(time.time() - t, 1)
        (work / "done.json").write_text(json.dumps({"process_wall_s": wall, "rc": rc,
                                                    "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))}))
        print(f"{phase} {pid}: {wall} s rc={rc}", flush=True)


def sec(hms):
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


def one(work):
    done = json.loads((work / "done.json").read_text())
    jobs = sorted((work / "jobs").glob("job_*"))
    if done["rc"] or not jobs:
        return dict(done, error=True)
    job = jobs[-1]
    s = json.loads((job / "verify_summary.json").read_text(encoding="utf-8"))
    t = s["timing"]
    t0 = sec(":".join([job.name[13:15], job.name[15:17], job.name[17:19]]))
    fetch, score = [], []
    for line in open(job / "run.log", encoding="utf-8"):
        for m in re.finditer(r"\[(\d\d:\d\d:\d\d)\]\s+(\[fetch\]|\[fulltext\]|\[\d+/\d+\])", line):
            (score if m.group(2)[1].isdigit() else fetch).append(sec(m.group(1)) - t0)
    refs = [json.loads(p.read_text(encoding="utf-8")) for p in (job / "refs").glob("*.json")]
    fts = [json.loads(p.read_text(encoding="utf-8")) for p in (job / "fulltext").glob("*.json")]
    cits = [json.loads(p.read_text(encoding="utf-8")) for p in (job / "citations").glob("*.json")]
    oc = json.loads((work / "out_citations.json").read_text(encoding="utf-8"))
    import fitz
    with fitz.open(oc["source_pdf"]) as d:
        pages = d.page_count
    scored = [c for c in cits if not c.get("skipped")]
    hb = t.get("http_backoff") or {}
    trace = [json.loads(l) for l in open(job / "fetch_trace.jsonl", encoding="utf-8")] if (job / "fetch_trace.jsonl").exists() else []
    return dict(done, job=str(job.relative_to(ROOT / "jobs")).replace("\\", "/"), pages=pages, refs_printed=len(oc["refs"]),
                refs_printed_doi=sum(1 for r in oc["refs"].values() if r.get("doi")),
                citations=s["total"], scored=len(scored), extract_s=json.loads((work / "extract_s.json").read_text())["extract_s"],
                total_wall_s=t["total_wall_s"], server_start_s=t["server_start_s"], abstract_fetch_s=t["abstract_fetch_s"],
                fulltext_fetch_s=t["fulltext_fetch_s"], check_s=t["check_s"],
                fetch_start=min(fetch, default=0), fetch_end=max(fetch, default=0),
                score_start=min(score, default=0), score_end=max(score, default=0),
                refs=len(refs), found=sum(r.get("status") == "found" for r in refs),
                no_abstract=sum(c.get("skip_reason") == "no_abstract" for c in cits),
                ref_status=dict(Counter(r.get("status") for r in refs)),
                full_text=sum(f.get("status") == "found" for f in fts),
                scored_full_text=sum(1 for c in scored if c.get("full_text_status") == "found"),
                skip_reasons=s.get("skip_reasons", {}), reference_list=s.get("reference_list"),
                http_backoff=hb, http_trouble=dict(Counter(f'{e["what"].split("/")[0]} {e["status"]}' for e in trace
                                                     if e["kind"] == "http" and str(e.get("status")) in ("429", "503", "timeout", "conn", "paused"))),
                http_requests=sum(e["kind"] == "http" for e in trace))


def table(out):
    res = {}
    for phase in ("cold", "warm"):
        for work in sorted((out / phase).glob("*")):
            if (work / "done.json").exists():
                res.setdefault(work.name, {})[phase] = one(work)
    (out / "speed_raw.json").write_text(json.dumps(res, indent=1))
    cols = ["pages", "refs_printed", "refs_printed_doi", "citations", "scored"]
    ph = ["extract_s", "abstract_fetch_s", "fulltext_fetch_s", "check_s", "total_wall_s", "process_wall_s"]
    with open(out / "speed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"] + cols + [f"{p}_{k}" for p in ("cold", "warm") for k in ph + ["fetch_span_s", "score_span_s", "s_per_citation"]])
        for pid, r in res.items():
            c = r.get("cold", {})
            row = [pid] + [c.get(k) for k in cols]
            for p in ("cold", "warm"):
                x = r.get(p, {})
                if not x or x.get("error"):
                    row += [None] * (len(ph) + 3)
                    continue
                row += [x[k] for k in ph] + [x["fetch_end"] - x["fetch_start"], x["score_end"] - x["score_start"],
                                             round(x["process_wall_s"] / x["citations"], 3) if x["citations"] else None]
            w.writerow(row)
    # pipeline.py's input shape (jobs/speed/paper_phases_20261113.json), cold and warm; there process_wall_s was the
    # verification process alone, extraction timed apart, so here it is the command's wall less extraction
    (out / "paper_phases.json").write_text(json.dumps({pid: {"extract_s": r["cold"]["extract_s"],
                                                             **{p: dict(r[p], process_wall_s=round(r[p]["process_wall_s"] - r[p]["extract_s"], 1)) for p in r}}
                                                       for pid, r in res.items() if "cold" in r and not r["cold"].get("error")}, indent=1))
    for p in ("cold", "warm"):
        rows = [r[p] for r in res.values() if p in r and not r[p].get("error")]
        if not rows:
            continue
        tot = [x["process_wall_s"] for x in rows]   # the command, extraction included
        cit = sum(x["citations"] for x in rows)
        print(f"\n{p}: {len(rows)} papers, {cit} citations; errors: {[k for k, r in res.items() if r.get(p, {}).get('error')]}")
        for k in ph + ["fetch_span", "score_span"]:
            v = [x[k] for x in rows] if k in rows[0] else [x[k[:-5] + "_end"] - x[k[:-5] + "_start"] for x in rows]
            print(f"  {k:18} median {statistics.median(v):7.1f}  range {min(v):6.1f}-{max(v):7.1f}  sum {sum(v):8.1f}")
        print(f"  command to report median {statistics.median(tot):.1f} range {min(tot):.1f}-{max(tot):.1f}; "
              f"pooled {sum(tot) / cit:.3f} s/citation; median per paper {statistics.median([a / x['citations'] for a, x in zip(tot, rows)]):.3f}")
        print(f"  pooled per citation: extract {sum(x['extract_s'] for x in rows) / cit:.3f}, verify wall {sum(x['total_wall_s'] for x in rows) / cit:.3f}, "
              f"scoring thread {sum(x['check_s'] for x in rows) / cit:.3f}")
        if p == "cold":
            refs = sum(x["refs"] for x in rows)
            st = Counter()
            for x in rows:
                st.update(x["ref_status"])
            sk = Counter()
            for x in rows:
                sk.update(x["skip_reasons"])
            sc = sum(x["scored"] for x in rows)
            sft = sum(x["scored_full_text"] for x in rows)
            print(f"  refs {refs}: {dict(st)}; full text {sum(x['full_text'] for x in rows)} ({sum(x['full_text'] for x in rows) / max(1, st['found']):.0%} of found)")
            print(f"  citations {cit}: scored {sc}, on full text {sft} ({sft / max(1, sc):.0%}), abstract only {sc - sft} ({(sc - sft) / max(1, sc):.0%}); skips {dict(sk)}")
            hb, tr = Counter(), Counter()
            for x in rows:
                tr.update(x["http_trouble"])
                for host, v in (x["http_backoff"] or {}).items():
                    hb[f"{host} pauses"] += v["pauses"]
                    hb[f"{host} skipped"] += v["skipped"]
            print(f"  http requests (trace) {sum(x['http_requests'] for x in rows)}; trouble {dict(tr)}")
            print(f"  http_backoff summed: {dict(hb)}")
            print(f"  papers with a Crossref 429: {sum(any('crossref' in k and '429' in k for k in x['http_trouble']) for x in rows)}; "
                  f"reference list paired/used: {sum((x['reference_list'] or {}).get('paired', 0) for x in rows)}/"
                  f"{sum((x['reference_list'] or {}).get('used', 0) for x in rows)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = ROOT / "jobs/speed_biorxiv_20261124"
    cmd = sys.argv[1]
    if cmd == "child":
        child(sys.argv[2])
    elif cmd == "server":
        server()
    elif cmd == "run":
        run(out / sys.argv[2], sys.argv[3], sys.argv[4:] or IDS)
    elif cmd == "table":
        table(out / sys.argv[2])
