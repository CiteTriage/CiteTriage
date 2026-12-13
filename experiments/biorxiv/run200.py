"""The 200-paper bioRxiv 10k sample through the normal PDF path, on the main HTTP cache (ROADMAP 16: fetch coverage
on preprints, score distribution by subject area).

    python experiments/biorxiv/run200.py sample             # writes sample200.txt; checks its first 30 = sample30.txt
    python experiments/biorxiv/run200.py run [id ...]       # default ids: sample200.txt; prints DONE at the end

Each paper runs `check_paper.py <id>.pdf --quiet` (through speed.py's child, which also times extraction) in
jobs/biorxiv200_20261125/<id>/, on the main http_cache.sqlite (no CITECHECK_HTTP_CACHE), contact address and OpenAlex
key from their files as usual. The times in done.json are on a cache other runs have filled: neither cold nor warm.
A paper whose job has verify_summary.json is skipped, so `run` resumes. The model server is started once if nothing
answers /health and stopped at exit. The run stops on 3 failed papers in a row, or a Crossref 429 storm: 5 papers in
a row with 25+ Crossref 429s each (the cold 30 had up to 10 a paper, the 5-paper pilot up to 13; a share of answers
misleads here, since cached answers never reach the counted layer). Run from the repo root.
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/Scripts/python.exe")
PDFS = ROOT / "datasets/biorxiv10k/test2000"
OUT = ROOT / "jobs/biorxiv200_20261125"
LIST = ROOT / "experiments/biorxiv/sample200.txt"
SPEED = ROOT / "experiments/biorxiv/speed.py"
SEED, N = 20261124, 200


def sample():
    ids = sorted(p.name for p in PDFS.iterdir() if p.is_dir())   # the zip's top-level folders, as sample.py reads them
    assert len(ids) == 2000, len(ids)
    s = random.Random(SEED).sample(ids, N)
    s30 = [l.strip() for l in open(ROOT / "experiments/biorxiv/sample30.txt") if l.strip() and not l.startswith("#")]
    assert s[:30] == s30, "first 30 differ from sample30.txt"
    LIST.write_text(f"# bioRxiv 10k test split: random.Random({SEED}).sample(sorted paper ids, {N}), {len(ids)} ids "
                    f"(experiments/biorxiv/run200.py); the first 30 are sample30.txt\n" + "\n".join(s) + "\n", encoding="utf-8")
    print(f"{N} of {len(ids)} -> {LIST}; first 30 = sample30.txt")


def done(work):
    return any((j / "verify_summary.json").exists() for j in (work / "jobs").glob("job_*"))


def crossref_429s(work):
    jobs = sorted(j for j in (work / "jobs").glob("job_*") if (j / "verify_summary.json").exists())
    if not jobs:
        return None
    hb = json.loads((jobs[-1] / "verify_summary.json").read_text(encoding="utf-8"))["timing"].get("http_backoff") or {}
    codes = (hb.get("api.crossref.org") or {}).get("codes") or {}
    return codes.get("429", 0)


PAPER_TIMEOUT_S = 900


def timed_out(work):
    """A paper that hit PAPER_TIMEOUT_S before: not run again on resume."""
    f = work / "done.json"
    return f.exists() and json.loads(f.read_text(encoding="utf-8")).get("rc") == "timeout"


def run(ids):
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import verdict
    import model_server
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        up = requests.get(f"{verdict.MODEL_URL}/health", timeout=3).json().get("status") == "ok"
    except requests.RequestException:
        up = False
    if up:
        print("model server already up: used as it is", flush=True)
    else:
        binary, model = model_server.server_paths()
        log = OUT / "llama_server.log"
        t = time.time()
        model_server.llamacpp_wait(verdict.MODEL_URL, model_server.llamacpp_launch(verdict.MODEL_URL, binary, model, verdict.SERVER_ARGS, log), log)
        print(f"server up {time.time() - t:.1f} s ({Path(model).name})", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("CITECHECK_HTTP_CACHE", None)
    fails, storm, n_run, t_all = 0, 0, 0, time.time()
    todo = [p for p in ids if not done(OUT / p) and not timed_out(OUT / p)]
    print(f"{len(ids)} papers, {len(ids) - len(todo)} already done, {len(todo)} to run", flush=True)
    for i, pid in enumerate(todo, 1):
        work = OUT / pid
        work.mkdir(parents=True, exist_ok=True)
        t = time.time()
        with open(work / "check.log", "w", encoding="utf-8") as log:
            try:  # 19 test PDFs take pymupdf4llm over 600 s (jobs/biorxiv_extract/md/_errors.json)
                rc = subprocess.run([PY, str(SPEED), "child", str(PDFS / pid / (pid + ".pdf"))],
                                    cwd=work, env=env, stdout=log, stderr=log, timeout=PAPER_TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        wall = round(time.time() - t, 1)
        (work / "done.json").write_text(json.dumps({"process_wall_s": wall, "rc": rc,
                                                    "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))}))
        n_run += 1
        ok = rc == 0 and done(work)
        n429 = crossref_429s(work)
        print(f"[{i}/{len(todo)}] {pid}: {wall} s rc={rc}{'' if ok else ' FAILED'} crossref 429s {'-' if n429 is None else n429}", flush=True)
        fails = 0 if ok else fails + 1
        storm = storm + 1 if (n429 or 0) >= 25 else 0
        if fails >= 3:
            print(f"STOPPED: 3 failed papers in a row (last {pid}, see its check.log)", flush=True)
            sys.exit(1)
        if storm >= 5:
            print(f"STOPPED: Crossref 429 storm (5 papers in a row with 25+ 429s, last {pid})", flush=True)
            sys.exit(1)
    print(f"DONE {n_run} papers run in {time.time() - t_all:.0f} s; "
          f"{sum(done(OUT / p) for p in ids)} of {len(ids)} have a job", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1] == "sample":
        sample()
    elif sys.argv[1] == "run":
        run(sys.argv[2:] or [l.strip() for l in open(LIST) if l.strip() and not l.startswith("#")])
