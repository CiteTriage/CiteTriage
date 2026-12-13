"""A llama.cpp model too big for 4 slots beside d3-mini, on one end_to_end job: end_to_end.score again (fresh), the
`overstates` calls to that model's server, into results<tag>_<split>.json, so claims, entries and passages are the
d3-mini run's and only the score's model differs. The fragment question is answered 0 (never a skip) because d3-mini
cannot share the card; glide_e2e_compare.py pairs on the citations both scored, which drops d3-mini's fragment skips.

    python experiments/loop/big_e2e.py JOB TAG GGUF [-ub 4096]
    python experiments/loop/glide_e2e_compare.py JOB TAG

The server runs on PILOT_PORT (default 8084, so an alpha-site check on 8083 never gets this model), 1 slot, all layers
on the GPU unless PILOT_NGL says otherwise (a partial offload for a model that does not fit; the free-memory check is then
skipped); PILOT_ARGS adds server arguments (the 27B IQ4_XS: "-ot output\\.weight=CPU", the output head in RAM). PILOT_URL instead: a
/v1/systemone server already running (another engine, e.g. knowline_serve.py), scored the same way. PILOT_TIMES=FILE: one
citation at a time (SCORE_WORKERS 1) and each `overstates` call's seconds appended to FILE, so the time per citation comes
from the same run as the scores (Figure 2, 2026-11-29: the d3 models timed as the Qwen runs were). BIG_SPLITS: the
splits scored, default "dev,train" (the test read: BIG_SPLITS=test on jobs/e2e_test_20261205).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "citint"))
import end_to_end as E  # noqa: E402
import model_server  # noqa: E402
import verdict  # noqa: E402

SERVER = model_server.find_llama_server()   # LLAMA_SERVER, a ROCm build in llms/, or llama-server on PATH
PORT = os.environ.get("PILOT_PORT", "8084")
URL = os.environ.get("PILOT_URL") or "http://127.0.0.1:" + PORT   # PILOT_URL: a /v1/systemone server already running (GGUF unused)

def free_vram_gb():
    """Free dedicated GPU memory on Windows (performance counter, every process), or None if it cannot be read."""
    ps = (r"$u = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum; "
          r"$t = (Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' "
          "-Name 'HardwareInformation.qwMemorySize' -ErrorAction SilentlyContinue | Measure-Object 'HardwareInformation.qwMemorySize' -Maximum); "
          "($t.Maximum - $u.Sum) / 1GB")
    try:
        return float(subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60).stdout.strip())
    except Exception:
        return None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    job, tag, gguf = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    size = Path(gguf).stat().st_size / 2 ** 30
    free = free_vram_gb() if size > 8 and not os.environ.get("PILOT_URL") else None
    if free is not None and free < size + 1.5 and not os.environ.get("PILOT_NGL"):   # a big model would spill into system RAM while other programs hold the card
        print("skipped %s: %.1f GB of GPU memory free, the model needs about %.1f" % (Path(gguf).name, free, size + 1.5), flush=True)
        sys.exit(0)
    ub = sys.argv[sys.argv.index("-ub") + 1] if "-ub" in sys.argv else "4096"
    ngl = os.environ.get("PILOT_NGL", "all")
    env = dict(os.environ)   # model_server put the HIP SDK on PATH
    log = job / ("server%s.log" % tag)
    args = ["-m", gguf, "--port", PORT, "--fit", "off", "-ngl", ngl, "--parallel", "1", "-c", os.environ.get("PILOT_CTX", "8192"), "-b", ub, "-ub", ub]
    args += os.environ.get("PILOT_ARGS", "").split()
    p = None if os.environ.get("PILOT_URL") else subprocess.Popen([str(SERVER)] + args, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(600):
            if p is not None and p.poll() is not None:
                sys.exit("server exited %s; see %s" % (p.returncode, log))
            try:
                if requests.get(URL + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        local = verdict._post
        times = open(os.environ["PILOT_TIMES"], "a") if os.environ.get("PILOT_TIMES") else None
        if times:   # one read at a time, as the Qwen runs: each `overstates` call's seconds appended (Figure 2's time axis)
            E.vc.SCORE_WORKERS = 1

        def post(url, body):
            if "fragment" in body["questions"]:
                return {"fragment": {"noul": 0.0}}
            t = time.perf_counter()
            a = local(URL, body)
            if times:
                times.write("%.4f\n" % (time.perf_counter() - t)); times.flush()
            return a
        verdict._post = post
        print("pair", verdict.PARAMS_PATH.name, "entry", bool(verdict.params().get("entry")), "model", Path(gguf).name, flush=True)
        t0 = time.time()
        for split in os.environ.get("BIG_SPLITS", "dev,train").split(","):
            E.score(job, split, URL, tag, "fresh")
        print("done in %.0f s" % (time.time() - t0), flush=True)
    finally:
        if p is not None:
            p.terminate(); p.wait(); time.sleep(3)
