"""A frontier model through OpenRouter as the reader, on an end_to_end job's inputs (ROADMAP A2).

    OR_MODEL=anthropic/claude-haiku-5.5 python experiments/citint/openrouter_e2e.py jobs/e2e_20261110 50
    OR_MODEL=... OR_EFFORT=high OR_PROMPT=rubric python experiments/citint/openrouter_e2e.py JOB N [--summary]

Development runs on the Claude subscription (quotable since 2026-11-29; see VIA below), the first 300 of the same draw in
batches of 50, one batch a command:
    OR_VIA=claude-code OR_MODEL=claude-sonnet-5-5 python experiments/citint/openrouter_e2e.py JOB dev --plan
    OR_VIA=claude-code OR_MODEL=claude-sonnet-5-5 python experiments/citint/openrouter_e2e.py JOB dev 1
    OR_VIA=claude-code OR_MODEL=claude-sonnet-5-5 python experiments/citint/openrouter_e2e.py JOB dev all --summary
OR_PROMPT=question sends d3's own input and question instead of the rubric.

Arm A (this script): the same input d3-mini read (the claim as cut, the printed entry, the abstract and up to ten
retrieved passages), with its first line, d3's task line, replaced by a rubric: the Citation-Integrity annotators' own
label definitions (Sarol et al. 2024, section 2.2, quoted nearly verbatim), the reader asked for the probability that
the citation is inaccurate (0-100). The prompt is fixed before any paid call (PROMPTS below); the pilot checks only
that answers parse and what a call costs. y = 1 is every label but ACCURATE and INDIRECT, as the rubric says.

end_to_end.score reruns the scoring with verdict._post patched (as frontier_e2e.py): the `overstates` call goes to
OpenRouter, the fragment question is answered 0 (the draw holds only citations d3-mini scored). The draw: the
d3-mini-scored citations in a fixed order (seed 0), the first N, so a larger N extends the same draw.

Every answer is stored in jobs/<job>/openrouter/<arm>.jsonl under a hash of (model, effort, exact prompt text): a rerun,
or a rerun after a pipeline change, asks only for prompts not yet answered. Each line keeps the usage and OpenRouter's
reported cost. Providers that keep or train on prompts are excluded (provider.data_collection = deny). Test is never read.
The key: OPENROUTER_API_KEY, else the first line of openrouter_key.txt (git-ignored).
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "citint"))
import end_to_end as E  # noqa: E402
import reads as R  # noqa: E402
import verdict  # noqa: E402

MODEL = os.environ.get("OR_MODEL", "anthropic/claude-haiku-5.5")
EFFORT = os.environ.get("OR_EFFORT", "high")
PROMPT = os.environ.get("OR_PROMPT", "rubric")
PROVIDER = os.environ.get("OR_PROVIDER")   # an OpenRouter provider tag (e.g. alibaba): that one only, no fallbacks
URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM = "You check citations in biomedical research papers."
RUBRIC = """TASK: judge whether a citation is accurate, that is, whether the cited reference supports what the citing sentence cites it for.

The citation is ACCURATE when the citing sentence is consistent with what the reference reports. A finding the reference itself attributes to earlier work still counts as accurate.

The citation is INACCURATE when any of these holds:
- CONTRADICT: the citing sentence contradicts a statement made in the reference.
- NOT_SUBSTANTIATE: the reference fails to substantiate all statements the sentence cites it for.
- IRRELEVANT: there is no information in the reference relevant to the citation.
- OVERSIMPLIFY: the findings of the reference are oversimplified or overgeneralized.
- MISQUOTE: numbers or percentages are misquoted.
- ETIQUETTE: it is unclear what is being cited from the reference (often when several references are cited together).

The reference text below is the reference's abstract and, when its full text was found, up to ten passages from it that are closest to the sentence; the rest of the paper is not shown."""
ANSWER = ("\n\nReply with your probability, in percent, that this citation is INACCURATE: one integer from 0 to 100, "
          "and nothing else.")
ANSWER_YES = ("\n\nReply with your probability, in percent, that the answer is yes: one integer from 0 to 100, "
              "and nothing else.")
PROMPTS = {"rubric": lambda state, q: RUBRIC + "\n\n" + state.split("\n\n", 1)[1] + ANSWER,
           # d3's own input and question, unchanged: does the rubric matter?
           "question": lambda state, q: state + "\n\nQUESTION: " + q["overstates"]["instructions"] + ANSWER_YES,
           # the rubric, told not to count as unsupported what the passages leave out (the annotators saw the whole paper)
           "shown": lambda state, q: RUBRIC + " " + SHOWN + "\n\n" + state.split("\n\n", 1)[1] + ANSWER}
SHOWN = ("Something missing from this text may still be elsewhere in the paper: rate the citation inaccurate only when "
         "the text shown gives a reason to, not merely because the passages do not mention it.")

# OR_VIA=claude-code: development runs on the Claude subscription (headless `claude -p`), for choosing the model, effort
# and prompt before paid runs (Mikko, 2026-11-27). Quotable since 2026-11-29 (Mikko: Sonnet high scored the same under
# three prompts, so the preamble is very unlikely to lower it). MODEL is then a Claude Code name
# (claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5). Run from an empty folder with --system-prompt: about 700
# tokens of Claude Code's own (an identity line, the account reminder) stay in every call; only --bare drops them.
# OR_VIA=llama: a chat model on a local llama-server (OR_LLAMA_URL, default port 8084), the same prompts; OR_MODEL only
# names the arm. Reasoning is left on (the server's default), its text kept apart from the answer.
VIA = os.environ.get("OR_VIA", "openrouter")
LLAMA_URL = os.environ.get("OR_LLAMA_URL", "http://127.0.0.1:8084")
EMPTY = Path(tempfile.gettempdir()) / "frontier_empty_cwd"
DEV_N, BATCH = 300, 50   # the development set: the draw's first 300 citations, in batches of 50


def key_text():
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    return (ROOT / "openrouter_key.txt").read_text(encoding="utf-8").splitlines()[0].strip()


def arm_name():
    return "%s_%s_%s" % (MODEL.split("/")[-1].replace(".", ""), EFFORT, PROMPT)


def draw_order(job):
    """The d3-mini-scored citations in a fixed order (seed 0): a paid run's first N, and the development set's first
    DEV_N, so a paid pilot of 50 is development batch 1 (subscription and API answers on the same citations)."""
    keys = sorted(R.key(r) for r in R.load(job, ""))
    return list(np.array(keys)[np.random.RandomState(0).permutation(len(keys))])


class Store:
    """Answers by hash of (model, effort, prompt): one jsonl line each, appended as they come."""
    def __init__(self, path):
        self.path, self.lock, self.done = path, threading.Lock(), {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in open(path, encoding="utf-8"):
                a = json.loads(line)
                if a.get("p") is not None:
                    self.done[a["hash"]] = a

    def add(self, a):
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
            if a.get("p") is not None:
                self.done[a["hash"]] = a


def parse(text):
    m = re.findall(r"\b(\d{1,3})\b", text or "")
    v = int(m[-1]) if m else None
    return v / 100 if v is not None and 0 <= v <= 100 else None


def ask(prompt, key, tries=4):
    body = {"model": MODEL, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "reasoning": {"effort": EFFORT}, "max_tokens": 16000, "usage": {"include": True},
            "provider": {"data_collection": "deny"}}
    if MODEL.startswith("qwen/"):   # as the local Qwen3.8-27B run (OR_VIA=llama): Qwen's thinking sampling, 6,000 tokens
        body.update({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 6000})
    if PROVIDER:   # one provider for every call, so no answer comes from another serving of the model
        body["provider"].update({"order": [PROVIDER], "allow_fallbacks": False})
    err = None
    for i in range(tries):
        t0 = time.time()
        try:
            r = requests.post(URL, json=body, headers={"Authorization": "Bearer " + key}, timeout=300)
            if r.status_code in (429, 500, 502, 503, 504):
                err = "HTTP %d" % r.status_code; time.sleep(5 * 2 ** i); continue
            j = r.json()
            if "error" in j:
                err = str(j["error"])[:300]; time.sleep(5 * 2 ** i); continue
            msg = j["choices"][0]["message"]; u = j.get("usage") or {}
            return {"raw": (msg.get("content") or "")[-200:], "p": parse(msg.get("content")), "provider": j.get("provider"),
                    "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
                    "think": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "usd": u.get("cost"), "s": round(time.time() - t0, 2)}
        except (requests.RequestException, ValueError, KeyError, IndexError) as e:
            err = repr(e)[:300]; time.sleep(5 * 2 ** i)
    return {"p": None, "error": err}


def ask_claude_code(prompt, key=None):
    EMPTY.mkdir(exist_ok=True)
    cmd = ["claude", "-p", "--model", MODEL, "--effort", EFFORT, "--system-prompt", SYSTEM, "--tools", "",
           "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--output-format", "json"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=EMPTY)
        o = json.loads(p.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return {"p": None, "error": repr(e)[:300]}
    if o.get("is_error"):
        return {"p": None, "error": str(o.get("result"))[:300]}
    u = o.get("usage") or {}
    return {"raw": (o.get("result") or "")[-200:], "p": parse(o.get("result")),
            "in": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0),
            "cached": u.get("cache_read_input_tokens", 0), "out": u.get("output_tokens", 0),
            "think": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0),
            "usd": o.get("total_cost_usd"), "s": round(time.time() - t0, 2)}


def llama_body(prompt):
    """OR_EFFORT=nothink: thinking off through the chat template (enable_thinking false), greedy, a short answer, as
    LLM-judge papers run a quick verdict. Otherwise the model's default thinking."""
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], "max_tokens": 10000}
    if EFFORT == "nothink":
        body.update({"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 16})
    elif EFFORT in ("low", "medium", "high"):   # Qwen3.8's template: low = "keep your thinking brief", medium = no line, high = xhigh
        body.update({"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": EFFORT},
                     "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 6000})   # Qwen's thinking sampling
    return body


def ask_llama(prompt, key=None):
    body = llama_body(prompt)
    t0 = time.time()
    try:
        j = requests.post(LLAMA_URL + "/v1/chat/completions", json=body, timeout=1800).json()
        msg = j["choices"][0]["message"]; u = j.get("usage") or {}
    except (requests.RequestException, ValueError, KeyError, IndexError) as e:
        return {"p": None, "error": repr(e)[:300]}
    text = (msg.get("content") or "").split("</think>")[-1]
    return {"raw": text[-200:], "p": parse(text), "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
            "think": len(msg.get("reasoning_content") or ""), "finish": j["choices"][0].get("finish_reason"),
            "s": round(time.time() - t0, 2)}


def summary(job, tag, store):
    mine = {R.key(r): r for r in R.load(job, tag)}
    base = {R.key(r): r for r in R.load(job, "")}
    ks = sorted(set(mine) & set(base))
    y = np.array([base[k]["y"] for k in ks]); g = np.array([base[k]["paper"] for k in ks])
    s = np.array([mine[k]["v"]["kev"]["overstates"] for k in ks])
    u = np.unique(g); idx = {k: np.where(g == k)[0] for k in u}; rng = np.random.RandomState(1)
    B = [np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(2000)]
    ci = lambda f: "(%+.3f to %+.3f)" % tuple(np.percentile([f(b) for b in B], [2.5, 97.5]))
    print("\n%s: %d citations, %d bad, %d cited papers; AUC %.3f; %d distinct answers"
          % (tag[1:], len(ks), y.sum(), len(u), R.auc(s, y), len(set(s))))
    for name, t in [("d3-mini", ""), ("d3 27B Q3", "_d3_27b"), ("GLiDE 27B", "_glide")]:
        o = {R.key(r): r for r in R.load(job, t)}
        so = np.array([o[k]["v"]["kev"]["overstates"] for k in ks])
        print("  minus %-10s %+.3f %s   (%s AUC %.3f)" % (name, R.auc(s, y) - R.auc(so, y),
              ci(lambda b: R.auc(s[b], y[b]) - R.auc(so[b], y[b])), name, R.auc(so, y)))
    calls = list(store.done.values())
    if calls:
        m = lambda f: np.mean([c.get(f) or 0 for c in calls])
        print("  %d answers stored: input %.0f (cached %.0f), output %.0f (thinking %.0f) tokens a call, %.1f s, $%.4f a call, $%.2f in all%s"
              % (len(calls), m("in"), m("cached"), m("out"), m("think"), m("s"), m("usd"), sum(c.get("usd") or 0 for c in calls),
                 " (Claude Code's API-equivalent estimate; input includes its ~700-token preamble)" if VIA == "claude-code" else ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    job = Path(sys.argv[1])
    arm = arm_name()
    cc, ll = VIA == "claude-code", VIA == "llama"
    tag = ("_cc_" if cc else "_ll_" if ll else "_or_") + arm
    store = Store(job / ("claude_code" if cc else "llama" if ll else "openrouter") / (arm + ".jsonl"))
    if sys.argv[2] == "dev":
        dev = draw_order(job)[:DEV_N]
        batches = [dev[i:i + BATCH] for i in range(0, len(dev), BATCH)]
        if "--plan" in sys.argv:
            done = set()
            for split in ("dev", "train"):
                p = job / ("results%s_%s.json" % (tag, split))
                if p.exists():
                    done |= {k for k, v in json.load(open(p, encoding="utf-8")).items() if v.get("kev")}
            print("%s via %s: development set %d citations from %d cited papers, %d batches"
                  % (arm, VIA, len(dev), len({k.split("_")[0] for k in dev}), len(batches)))
            for i, b in enumerate(batches, 1):
                print("  batch %d: %d citations, %d answered" % (i, len(b), len(set(b) & done)))
            sys.exit()
        pick = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "all"
        draw = set(dev) if pick == "all" else set(batches[int(pick) - 1])
    else:
        draw = set(draw_order(job)[:int(sys.argv[2])])
    if cc:
        ask = ask_claude_code
    if ll:
        ask = ask_llama
        E.vc.SCORE_WORKERS = 1   # one request at a time: a single slot that fits the card beats four that spill (llm-stack notes)
    if "--summary" not in sys.argv:
        key = None if cc or ll else key_text()
        found = E.found_rows
        E.found_rows = lambda job, split: [r for r in found(job, split) if E.key(r) in draw]

        def post(url, body):
            q = body["questions"]
            if "overstates" not in q:
                return {k: {"noul": 0.0} for k in q}
            prompt = PROMPTS[PROMPT](body["state"], q)
            h = hashlib.sha256(json.dumps([MODEL, EFFORT, SYSTEM, prompt]).encode("utf-8")).hexdigest()
            a = store.done.get(h)
            if a is None:
                a = {"hash": h, **ask(prompt, key)}
                store.add(a)
            if a.get("p") is None:
                raise RuntimeError("no answer: %s" % (a.get("error") or a.get("raw")))
            return {k: {"noul": a["p"] if k == "overstates" else 0.0} for k in q}

        verdict._post = post
        print(arm, "via", VIA, "on", len(draw), "citations; pair", verdict.PARAMS_PATH.name,
              "entry", bool(verdict.params().get("entry")), flush=True)
        for split in ("dev", "train"):
            p = job / ("results%s_%s.json" % (tag, split))   # failed calls are redone, not kept as done
            if p.exists():
                res = json.load(open(p, encoding="utf-8"))
                json.dump({k: v for k, v in res.items() if not str(v.get("skip_reason") or "").startswith("error")},
                          open(p, "w", encoding="utf-8"), ensure_ascii=False)
            E.score(job, split, "openrouter", tag, "fresh")
    summary(job, tag, store)
