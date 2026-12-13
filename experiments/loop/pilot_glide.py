r"""GLiDE 9B (Fastino, fastino/GLiDE-9B) against d3-mini on the 27B pilot's citations (pilot_big.py: the first n of the same
permutation of data_r1.json, `overstates` only, d3-mini's stored answers on the same inputs).

GLiDE has no GGUF and llama.cpp cannot run it: a band of middle layers runs twice and the two passes are blended (glide/recurrent.py),
which no llama.cpp architecture does. So it runs here in the authors' own package (glide/, shipped in the model folder) on ROCm
PyTorch, bf16 as published. Two changes, neither touching the weights or the arithmetic: the word-embedding table (2 GB) stays in
system RAM and only the looked-up rows go to the GPU, and the vision encoder is not loaded. fast_delta replaces the linear-attention
layers' triangular solve, slow on ROCm (no Triton here, so transformers' PyTorch path is used, as without flash-linear-attention).

    .venv\Scripts\python    experiments/loop/pilot_glide.py prep [n=300]     # inputs -> jobs/pilot_glide_inputs.json
    .venv-ft\Scripts\python experiments/loop/pilot_glide.py check            # the README's two examples against its printed answers
    .venv-ft\Scripts\python experiments/loop/pilot_glide.py run [--plain]    # answers -> jobs/pilot_glide[_plain].json
    .venv\Scripts\python    experiments/loop/pilot_glide.py api [models]     # the same inputs through Fastino's hosted GLiDE -> jobs/pilot_glide_api.json
    .venv\Scripts\python    experiments/loop/pilot_glide.py e2e <job>        # a d3-mini end_to_end job scored again with GLiDE's `overstates`
    .venv\Scripts\python    experiments/loop/pilot_glide.py report           # AUC, paired difference against d3-mini (cited papers resampled)

--plain runs the model without its recurrence (passes = 1), to see what the loop is worth here. Alone on the GPU.
e2e-local JOB: GLiDE 9B on an end_to_end job's inputs (results_glide9b_<split>.json).
api: POST https://api.fastino.ai/v1/systemone, model fastino/GLiDE (27B, the only GLiDE the API lists), "store": false (kept nowhere,
never trained on, per Fastino's docs). The key is the first line of llms/fastino_key.txt (git-ignored); it is never printed.
--all: the same on all 2,157 train + dev citations (prep --all, run --all, api --all, report --all). `api models` lists the base models the key can call. 4 requests at a time; 425/429/503 retried after Retry-After.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "llms" / "screen" / "glide9b"
ALL = "--all" in sys.argv        # all 2,157 train + dev citations instead of the 300 (api and report)
INPUTS = ROOT / "jobs" / ("pilot_glide_inputs%s.json" % ("_all" if ALL else ""))


def cited(row_id):
    return row_id.split("_", 1)[0]          # data_r1's "paper": the Citation-Integrity cited paper (combine_full.py's groups)


def prep(n):
    sys.path.insert(0, str(ROOT))
    os.environ["CITECHECK_PARAMS"] = str(ROOT / "verdict_params_d3mini_one_question.json")
    import verdict
    d = json.load(open(ROOT / "jobs/loop_20261101/data_r1.json", encoding="utf-8"))["rows"]
    stored = json.load(open(ROOT / "jobs/loop_20261101/ans_mini_r1.json"))["answers"]
    ix = np.random.RandomState(0).permutation(len(d))[:n]   # pilot_big.py's sample
    items = []
    for i in ix:
        r = d[i]
        f = dict(ref=1 if "[1]" in r["claim"] else r["ref"], claim=r["claim"],
                 abstract=verdict.reference_text(r["abstract"], [(0, s) for s in r["retrieved"]]))
        items.append({"row": int(i), "id": r["id"], "y": int(float(r["y"])), "d3mini": stored[i]["overstates"],
                      "state": verdict.STATE.format(**f),
                      "questions": {"overstates": {"type": "noul", "instructions": verdict.NOUL["overstates"].format(**f)}}})
    json.dump({"n": n, "items": items}, open(INPUTS, "w", encoding="utf-8"))
    print("wrote %d items, %d bad, to %s" % (len(items), sum(x["y"] for x in items), INPUTS))


def load(plain=False):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer
    sys.path.insert(0, str(MODEL))
    sys.path.insert(0, str(ROOT / "experiments" / "finetune"))
    import fast_delta
    from glide.model import (DECISION_CONFIG, LM_PREFIX, READOUT_FILE, Glide, _check_codes, _Network, _restore_rotary,
                             _WeightReader, attention_masks, position_ids)
    fast_delta.install()

    class Net(_Network):
        """glide's _Network with the embedding lookup on the CPU (same rows, same dtype)."""
        def forward(self, input_ids, padding, pixel_values=None, image_grid_thw=None):
            e = self.cpu_embed(input_ids.cpu()).to(padding.device)
            h = self.backbone(inputs_embeds=e, attention_mask=attention_masks(padding), position_ids=position_ids(padding),
                              use_cache=False).last_hidden_state
            return self.readout(h[:, -1])

    t0 = time.time()
    torch.backends.cuda.enable_cudnn_sdp(False)
    cfg = json.load(open(MODEL / DECISION_CONFIG))
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    _check_codes(tok, cfg)
    full = AutoConfig.from_pretrained(str(MODEL))
    tc = getattr(full, "text_config", full)
    tc._attn_implementation = "sdpa"
    tc.use_cache = False
    with torch.device("meta"):
        net = Net(tc, None, None if plain else cfg.get("midloop")).to(torch.bfloat16)
    net.backbone.embed_tokens = None
    net = net.to_empty(device="cuda")
    reader = _WeightReader(str(MODEL))
    with torch.no_grad():
        for n, p in net.backbone.named_parameters():
            p.copy_(reader.get(LM_PREFIX + n).to("cuda", torch.bfloat16))
        net.readout.weight.copy_(load_file(str(MODEL / READOUT_FILE))["weight"].to("cuda", torch.bfloat16))
    net.cpu_embed = torch.nn.Embedding.from_pretrained(reader.get(LM_PREFIX + "embed_tokens.weight").to(torch.bfloat16), freeze=True)
    _restore_rotary(net.backbone, "cuda")
    net.eval().requires_grad_(False)
    print("loaded in %.0f s, recurrence %s, GPU memory %.2f GB" % (time.time() - t0, net.recurrence, torch.cuda.memory_allocated() / 1e9),
          flush=True)
    return Glide(net, tok, cfg, device="cuda", name="glide-9b")


README_1 = dict(
    state={"ticket": "I was charged twice for order #4821 and the second charge is still pending.", "customer_tier": "gold"},
    questions={
        "intent": {"type": "choice", "instructions": "What does the customer want?",
                   "criteria": {"refund": "Get money back", "cancel": "Cancel the order", "track": "Track a delivery", "other": "Something else"}},
        "urgent": {"type": "noul", "instructions": "Should this ticket be escalated today?"},
        "priority": {"type": "score", "instructions": "What support priority should this ticket get?",
                     "criteria": ["low: no impact on the customer", "medium: the customer is inconvenienced",
                                  "high: the customer has lost money or cannot use the service"]}})
README_1_OUT = {"intent": [0.938, 0.012, 0.002, 0.048], "urgent": [0.775], "priority": [0.004, 0.131, 0.865], "tokens": 316}
README_2 = dict(
    state="Order #4821 was delivered to the wrong address and the customer wants it re-sent today.",
    questions={"action": {"type": "choice", "instructions": "What should support do next?",
                          "criteria": {"resend": "Re-ship the order", "refund": "Refund the order", "investigate": "Open a carrier investigation"}},
               "urgent": {"type": "noul", "instructions": "Is the request time-sensitive?"}})
README_2_OUT = {"action": [0.366, 0.011, 0.623], "urgent": [0.986], "tokens": 172}


def check():
    m = load()
    worst = 0.0
    for req, want in ((README_1, README_1_OUT), (README_2, README_2_OUT)):
        r = m.decide(**req)
        print("input tokens %d (README %d)" % (r["usage"]["input_tokens"], want["tokens"]))
        for k, a in r["answers"].items():
            got = [a["noul"]] if a["type"] == "noul" else list(a["probabilities"].values())
            worst = max(worst, max(abs(g - w) for g, w in zip(got, want[k])))
            print("  %-9s ours %s | README %s" % (k, " ".join("%.3f" % g for g in got), " ".join("%.3f" % w for w in want[k])))
    print("largest difference from the README: %.3f" % worst)


def run(plain):
    import torch
    items = json.load(open(INPUTS, encoding="utf-8"))["items"]
    m = load(plain)
    out_path = ROOT / "jobs" / ("pilot_glide%s%s.json" % ("_plain" if plain else "", "_all" if ALL else ""))
    first = ROOT / "jobs" / ("pilot_glide%s.json" % ("_plain" if plain else ""))   # --all starts from the 300 already answered
    done = json.load(open(out_path if out_path.exists() else first)) if out_path.exists() or (ALL and first.exists()) else {"answers": {}, "sec": {}, "tokens": {}}
    torch.cuda.reset_peak_memory_stats()
    t_all = time.time()
    for k, it in enumerate(items):
        key = str(it["row"])
        if key in done["answers"]:
            continue
        t = time.time()
        r = m.decide(state=it["state"], questions=it["questions"])
        done["answers"][key] = r["answers"]["overstates"]["noul"]
        done["sec"][key] = time.time() - t
        done["tokens"][key] = r["usage"]["input_tokens"]
        if k % 25 == 0:
            json.dump(done, open(out_path, "w"))
            print("%d of %d, %.0f s, peak GPU %.2f GB" % (k, len(items), time.time() - t_all, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    done["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(done, open(out_path, "w"))
    s = np.array(list(done["sec"].values()))[2:]
    print("done: %d answers, %.2f s/citation (median %.2f), peak GPU %.2f GB" % (len(done["answers"]), s.mean(), np.median(s), done["peak_gb"]))


API = "https://api.fastino.ai"


def api(list_models):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    key = open(ROOT / "llms" / "fastino_key.txt", encoding="utf-8-sig").readline().strip()
    s = requests.Session()
    s.headers["X-API-Key"] = key
    if list_models:
        r = s.get(API + "/v1/base-models", params={"supports_inference": "true"}, timeout=60)
        print(r.status_code, json.dumps(r.json(), indent=1)[:3000])
        return
    items = json.load(open(INPUTS, encoding="utf-8"))["items"]
    out_path = ROOT / "jobs" / ("pilot_glide_api%s.json" % ("_all" if ALL else ""))
    done = json.load(open(out_path)) if out_path.exists() else {"answers": {}, "sec": {}, "tokens": {}}

    def one(it):
        body = {"model": "fastino/GLiDE", "state": it["state"], "questions": it["questions"], "store": False}
        for attempt in range(8):
            t = time.time()
            r = s.post(API + "/v1/systemone", json=body, headers={"X-Fastino-Wait-For-Model": "true"}, timeout=300)
            if r.status_code in (425, 429, 503):
                time.sleep(float(r.headers.get("Retry-After") or 5 * (attempt + 1)))
                continue
            if r.status_code != 200:
                raise RuntimeError("HTTP %d: %s" % (r.status_code, r.text[:300]))
            j = r.json()
            return it, j["answers"]["overstates"]["noul"], time.time() - t, j["usage"]["input_tokens"], r.headers.get("X-Fastino-Data-Retention")
        raise RuntimeError("still refused after 8 tries")

    todo = [it for it in items if str(it["row"]) not in done["answers"]]
    first = one(todo[0])                       # one request alone first: a bad key or request fails here, once
    print("first answer %.3f, %d tokens, data retention header: %s" % (first[1], first[3], first[4]), flush=True)
    t_all = time.time()
    with ThreadPoolExecutor(4) as ex:
        for k, (it, p, sec, tok, _) in enumerate([first] + list(ex.map(one, todo[1:]))):
            done["answers"][str(it["row"])] = p; done["sec"][str(it["row"])] = sec; done["tokens"][str(it["row"])] = tok
    json.dump(done, open(out_path, "w"))
    tok = sum(done["tokens"].values())
    print("done: %d answers in %.0f s, %d input tokens (about $%.3f at $0.04 per million)" % (len(done["answers"]), time.time() - t_all, tok, tok * 0.04e-6))


def e2e(job):
    """end_to_end.score on <job> (already scored with d3-mini) again, into results_glide_<split>.json: the calls that carry
    `overstates` go to Fastino's GLiDE, everything else (the fragment question) to the local d3-mini server, so skips,
    claims, entries and passages are the d3-mini run's and only the score's model differs."""
    import requests
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "citint"))
    import end_to_end as E
    import verdict
    import model_server
    if not model_server.server_running(verdict.MODEL_URL):
        binary, model = model_server.server_paths()
        model_server.llamacpp_start(verdict.MODEL_URL, binary, model, verdict.SERVER_ARGS, Path(job) / "server_glide.log")
    key = open(ROOT / "llms" / "fastino_key.txt", encoding="utf-8-sig").readline().strip()
    s = requests.Session(); s.headers["X-API-Key"] = key
    local = verdict._post
    tokens = [0]

    def post(url, body):
        if "overstates" not in body["questions"]:
            return local(url, body)
        for attempt in range(8):
            r = s.post(API + "/v1/systemone", json={"model": "fastino/GLiDE", **body, "store": False},
                       headers={"X-Fastino-Wait-For-Model": "true"}, timeout=300)
            if r.status_code in (425, 429, 503):
                time.sleep(float(r.headers.get("Retry-After") or 5 * (attempt + 1)))
                continue
            if r.status_code != 200:
                raise RuntimeError("HTTP %d: %s" % (r.status_code, r.text[:300]))
            tokens[0] += r.json()["usage"]["input_tokens"]
            return r.json()["answers"]
        raise RuntimeError("still refused after 8 tries")
    verdict._post = post
    print("pair", verdict.PARAMS_PATH.name, "entry", bool(verdict.params().get("entry")), flush=True)
    for split in ("dev", "train"):
        E.score(Path(job), split, verdict.MODEL_URL, "_glide", "fresh")
    print("GLiDE input tokens %d (about $%.3f)" % (tokens[0], tokens[0] * 0.04e-6))


def e2e_local(job):
    """GLiDE 9B (local, this package) on <job>'s inputs, into results_glide9b_<split>.json, as big_e2e.py does for a
    llama.cpp model: the `overstates` calls go to GLiDE 9B, the fragment question is answered 0 (d3-mini cannot share
    the card), so claims, entries and passages are the d3-mini run's and only the score's model differs."""
    import threading
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "citint"))
    import end_to_end as E
    import verdict
    m = load(); lock = threading.Lock()   # one model on one GPU: end_to_end's scoring threads take turns

    def post(url, body):
        if "fragment" in body["questions"]:
            return {"fragment": {"noul": 0.0}}
        with lock:
            return m.decide(state=body["state"], questions=body["questions"])["answers"]
    verdict._post = post
    print("pair", verdict.PARAMS_PATH.name, "entry", bool(verdict.params().get("entry")), flush=True)
    t0 = time.time()
    for split in ("dev", "train"):
        E.score(Path(job), split, "local", "_glide9b", "fresh")
    print("done in %.0f s" % (time.time() - t0), flush=True)


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):          # average ranks for ties
        t = s == v
        ranks[t] = ranks[t].mean()
    npos = y.sum()
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def report():
    items = json.load(open(INPUTS, encoding="utf-8"))["items"]
    for tag in (("glide_api_all", "glide_all") if ALL else ("glide", "glide_plain", "glide_api")):
        p = ROOT / "jobs" / ("pilot_%s.json" % tag)
        if not p.exists():
            continue
        ans = json.load(open(p))
        it = [x for x in items if str(x["row"]) in ans["answers"]]
        g = np.array([ans["answers"][str(x["row"])] for x in it]); d = np.array([x["d3mini"] for x in it]); y = np.array([x["y"] for x in it])
        groups = np.array([cited(x["id"]) for x in it]); uniq = np.unique(groups)
        idx = {u: np.where(groups == u)[0] for u in uniq}
        rng = np.random.RandomState(1); diffs = []
        for _ in range(2000):
            b = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
            if 0 < y[b].sum() < len(b):
                diffs.append(auc(g[b], y[b]) - auc(d[b], y[b]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        sec = np.array([ans["sec"][str(x["row"])] for x in it])[2:]
        print("%s: n %d (%d bad, %d cited papers) | AUC %.3f, d3-mini %.3f, difference %+.3f (%+.3f to %+.3f) | Pearson r %.2f | "
              "mean P %.2f vs %.2f | %.2f s/citation, peak GPU %.1f GB"
              % (tag, len(it), y.sum(), len(uniq), auc(g, y), auc(d, y), auc(g, y) - auc(d, y), lo, hi, np.corrcoef(g, d)[0, 1],
                 g.mean(), d.mean(), sec.mean(), ans.get("peak_gb", float("nan"))))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(10 ** 6 if ALL else int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    elif cmd == "check":
        check()
    elif cmd == "run":
        run("--plain" in sys.argv)
    elif cmd == "api":
        api("models" in sys.argv[2:])
    elif cmd == "e2e-local":
        e2e_local(sys.argv[2])
    elif cmd == "e2e":
        e2e(sys.argv[2])
    elif cmd == "report":
        report()
