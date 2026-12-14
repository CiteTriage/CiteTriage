"""Seconds per citation for d3-mini's one read (`overstates`) on ROCm, Vulkan and CPU.

    python experiments/loop/speed_per_citation.py rocm|vulkan|cpu [n=100] [out.json]

The same fixed round-1 citations as slots_check.py (claim + abstract + retrieved passages, as the pipeline builds them),
shuffled with seed 0. Starts and stops its own server on 8083; alone on the GPU. Two settings per backend:
  latency     1 slot,  1 client thread  (one citation at a time)
  throughput  4 slots, 4 client threads (what verify_citations.py runs)
One untimed warm-up request first. Tokens are the input length the server logs per request (a decision model reads the
input once and generates nothing, so tokens/s is prefill speed). cpu = the ROCm build with --device none (so the build is the same as rocm); vulkan is
SPEED_VULKAN, else llama-server on PATH (here the WinGet build) (older: see its --version line in the output). SPEED_MODEL names another GGUF (Figure 2's other d3 sizes);
SPEED_SETTINGS=latency runs only the 1-slot setting (the 27B fits the card with one slot only); SPEED_PORT another port (8085 keeps a live site's check off
the test server); SPEED_ARGS adds server
arguments (the 27B: "--fit off -ngl all", as big_e2e.py). Prints seconds per citation and the AUC on the human labels
so a backend that changes the answers shows.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "citint"))
os.environ["CITECHECK_PARAMS"] = str(ROOT / "verdict_params_d3mini_one_question.json")
import verdict  # noqa: E402
import reads as R  # noqa: E402

ROCM = ROOT / "llms/llamacpp-rocm-b12015/app/llama-server.exe"
VULKAN = Path(os.environ.get("SPEED_VULKAN", "llama-server"))   # a Vulkan build of llama-server; on PATH by default
MODEL = Path(os.environ.get("SPEED_MODEL") or ROOT / "llms/screen/d3mini/vllm-d3-mini-Q4_K_M.gguf")
PORT = os.environ.get("SPEED_PORT", "8083")
URL = "http://127.0.0.1:" + PORT
SETTINGS = (("latency", ["--parallel", "1", "-c", "8192", "-b", "8192", "-ub", "8192"], 1),
            ("throughput", ["--parallel", "4", "-c", "32768", "-b", "8192", "-ub", "8192"], 4))


def ask(r):
    f = dict(ref=1 if "[1]" in r["claim"] else r["ref"], claim=r["claim"],
             abstract=verdict.reference_text(r["abstract"], [(0, s) for s in r["retrieved"]]))
    q = {"overstates": {"type": "noul", "instructions": verdict.QUESTIONS["overstates"].format(**f)}}
    # one request, no retry, a long timeout: the 27B on the CPU takes minutes for a long input
    r = requests.post(URL + "/v1/systemone", json={"state": verdict.STATE.format(**f), "questions": q}, timeout=1800)
    r.raise_for_status()
    return r.json()["answers"]["overstates"]["noul"]


def timed(r):
    t = time.time()
    return ask(r), time.time() - t


def run(backend, name, args, threads, rows):
    exe, extra = (VULKAN, []) if backend == "vulkan" else (ROCM, ["--device", "none"] if backend == "cpu" else [])
    env = dict(os.environ)
    if backend != "vulkan":
        env["PATH"] = r"C:\Program Files\AMD\ROCm\7.2\bin;" + env["PATH"]
    logp = ROOT / "jobs/speed" / ("server_%s_%s.log" % (backend, name))
    log = open(logp, "w")
    p = subprocess.Popen([str(exe), "-m", str(MODEL), "--port", PORT] + args + extra + os.environ.get("SPEED_ARGS", "").split(), stdout=log, stderr=log, env=env)
    try:
        for _ in range(300):
            try:
                if requests.get(URL + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        t0 = time.time(); ask(rows[0]); warm = time.time() - t0
        t = time.time()
        with ThreadPoolExecutor(threads) as ex:
            out = list(ex.map(timed, rows))
        wall = time.time() - t
        lat = [o[1] for o in out]
        res = (np.array([o[0] for o in out]), wall / len(rows), statistics.median(lat), warm, wall)
    finally:
        p.terminate(); p.wait()
        time.sleep(5)
    # the server logs each request's input length ("stop processing: n_tokens = N"); the first is the warm-up
    toks = [int(x) for x in re.findall(r"stop processing: n_tokens = (\d+)", logp.read_text(errors="replace"))][1:]
    return res + (toks,)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    backend = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    outp = sys.argv[3] if len(sys.argv) > 3 else None
    exe = VULKAN if backend == "vulkan" else ROCM
    print(backend, MODEL.name, subprocess.run([str(exe), "--version"], capture_output=True, text=True).stderr.strip().splitlines()[:1], flush=True)
    d = json.load(open(ROOT / "jobs/loop_20261101/data_r1.json", encoding="utf-8"))["rows"]
    ix = np.random.RandomState(0).permutation(len(d))[:n]
    rows = [d[i] for i in ix]
    y = np.array([float(r["y"]) for r in rows])
    res = {}
    for name, args, th in [x for x in SETTINGS if x[0] in os.environ.get("SPEED_SETTINGS", "latency,throughput")]:
        v, per, med, warm, wall, toks = run(backend, name, args, th, rows)
        res[name] = dict(s_per_citation=per, median_request_s=med, warmup_s=warm, auc=R.auc(v, y), n=n,
                         prompt_tokens_mean=float(np.mean(toks)), prompt_tokens_total=int(sum(toks)), requests_logged=len(toks),
                         tokens_per_s=sum(toks) / wall, scores=[float(x) for x in v])
        print("%-10s %-10s %.3f s/citation (wall / n) | median request %.3f s | first request %.2f s | AUC %.3f on %d | %.0f tokens/citation (%d logged), %.0f tokens/s"
              % (backend, name, per, med, warm, res[name]["auc"], n, res[name]["prompt_tokens_mean"], len(toks), res[name]["tokens_per_s"]), flush=True)
    if outp:
        json.dump(res, open(outp, "w"), indent=1)
