"""SciCiteVal (Liu et al. 2026, HF birdie0111/SciCiteVal, CC-BY-4.0): d3-mini's `overstates` score on made errors.

    python experiments/citint/sciciteval.py [score|report]

1,034 pairs of citation context + evidence passage: 302 Correct, 302 Incorrect (the Correct context minimally distorted,
five Twist_category types, the same evidence), 430 Unrelated (real citations paired with an unrelated paper's text). The
machine-learning and biology contexts come from QASA. The evidence is given, so retrieval is not tested; the pipeline's
question, model and server arguments are. Input: the context with its own numeric markers stripped and " [1]" appended
(the pipeline marks the cited reference [1]); the evidence is the REFERENCE TEXT. Not the shipped input: contexts are
paragraphs, not one sentence.

score: starts a ROCm server (production args), writes jobs/sciciteval_scores.json. report: AUC and the share flagged at
the pipeline's cut, overall, per Twist_category, and against RefVerifier's gold-evidence verdicts on the first 100 rows
(50 Correct, 50 Incorrect: its `verdict_gold`). Intervals: bootstrap over evidence passages.
"""
import contextlib
import csv
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "citint"))
os.environ["CITECHECK_PARAMS"] = os.environ.get("CITECHECK_PARAMS") or str(ROOT / "verdict_params_d3mini_entry.json")   # another pair: CITECHECK_PARAMS
PAIR_TAG = "" if Path(os.environ["CITECHECK_PARAMS"]).name == "verdict_params_d3mini_entry.json" else     "_" + Path(os.environ["CITECHECK_PARAMS"]).stem.replace("verdict_params_d3mini_", "")
import model_server  # noqa: E402
import verdict  # noqa: E402
import reads as R  # noqa: E402

DATA = ROOT / "datasets/sciciteval/experiment_dataset.tsv"
RV = ROOT / "datasets/refverifier-atiqser26/runs/stage4/gold/sciciteval/stage34_examples.csv"
OUT = ROOT / ("jobs/sciciteval_scores%s.json" % PAIR_TAG)
SERVER = model_server.find_llama_server()   # LLAMA_SERVER, a ROCm build in llms/, or llama-server on PATH
URL = "http://127.0.0.1:8083"
CUT = verdict.params()["read_cut"]
_MARK = re.compile(r"\[\s*\d[\d\s,;–\-]*\]|\(\s*\d[\d\s,;–\-]*\)")


def rows():
    return list(csv.DictReader(open(DATA, encoding="utf-8"), delimiter="\t"))


def claim_of(r):
    c = re.sub(r"\s+", " ", _MARK.sub("", r["Citation_context"])).strip()
    return c + " [1]"


def ask(r):
    item = dict(ref_number=1, claim=claim_of(r), abstract=re.sub(r"\s+", " ", r["Cited_content"]).strip())
    return verdict.ask_model(item, URL)["overstates"]


@contextlib.contextmanager
def serve(tag="sciciteval"):
    """The pipeline's model server (ROCm build, production arguments) on 8083 for the length of the block."""
    env = dict(os.environ)   # model_server put the HIP SDK on PATH
    log = open(ROOT / ("jobs/%s_server.log" % tag), "w")
    p = subprocess.Popen([str(SERVER), "-m", str(ROOT / verdict.params()["model"]), "--port", "8083"] + list(verdict.SERVER_ARGS),
                         stdout=log, stderr=log, env=env)
    try:
        while True:
            try:
                if requests.get(URL + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                time.sleep(2)
        yield
    finally:
        p.terminate(); p.wait()


def score():
    rs = rows()
    with serve():
        t = time.time()
        with ThreadPoolExecutor(4) as ex:
            s = list(ex.map(ask, rs))
        print("%d citations, %.0f s" % (len(rs), time.time() - t))
        json.dump({"cut": CUT, "scores": s}, open(OUT, "w"))


def boot_auc(pos, neg, groups, n=500):
    """AUC of pos against neg (arrays of scores, group ids), with a percentile interval over groups."""
    a = R.auc(np.r_[pos[0], neg[0]], np.r_[np.ones(len(pos[0])), np.zeros(len(neg[0]))])
    ids = sorted(set(pos[1]) | set(neg[1])); rng = np.random.RandomState(0); vs = []
    pi = defaultdict(list); ni = defaultdict(list)
    for i, g in enumerate(pos[1]): pi[g].append(pos[0][i])
    for i, g in enumerate(neg[1]): ni[g].append(neg[0][i])
    for _ in range(n):
        d = rng.choice(len(ids), len(ids))
        p = np.array([x for k in d for x in pi.get(ids[k], [])]); q = np.array([x for k in d for x in ni.get(ids[k], [])])
        if len(p) and len(q):
            vs.append(R.auc(np.r_[p, q], np.r_[np.ones(len(p)), np.zeros(len(q))]))
    return a, np.percentile(vs, 2.5), np.percentile(vs, 97.5)


def report():
    rs = rows(); s = np.array(json.load(open(OUT))["scores"])
    lab = np.array([r["Label"] for r in rs]); tw = np.array([r["Twist_category"].strip() for r in rs])
    grp = np.array([r["Cited_content"] if r["Label"] != "Unrelated" else "u%d" % i for i, r in enumerate(rs)])
    cor = lab == "Correct"
    print("cut %.4f (the pipeline's read_cut)" % CUT)
    for name, m in (("Incorrect (all)", lab == "Incorrect"), ("Unrelated", lab == "Unrelated")) + tuple(
            ("  " + t, tw == t) for t in sorted(set(tw) - {""})):
        a, lo, hi = boot_auc((s[m], grp[m]), (s[cor], grp[cor]), grp)
        print("%-34s n=%3d  AUC vs Correct %.3f (%.3f-%.3f)  flagged at cut %3.0f%%  median score %.2f"
              % (name, m.sum(), a, lo, hi, 100 * (s[m] >= CUT).mean(), np.median(s[m])))
    print("%-34s n=%3d  flagged at cut %3.0f%%  median score %.2f" % ("Correct", cor.sum(), 100 * (s[cor] >= CUT).mean(), np.median(s[cor])))
    # pairs: the Incorrect version against its Correct partner (same evidence, one made distortion)
    by = defaultdict(lambda: ([], []))
    for i in range(len(rs)):
        if lab[i] == "Correct": by[grp[i]][0].append(s[i])
        elif lab[i] == "Incorrect": by[grp[i]][1].append(s[i])
    w = [(b > a) + 0.5 * (b == a) for cs, bs in by.values() for b in bs for a in cs]
    print("Incorrect scores above its Correct partner (same evidence): %.1f%% of %d pairs" % (100 * np.mean(w), len(w)))
    # RefVerifier's gold-evidence verdicts on the first 100 rows: flag = anything but Supported
    ex = list(csv.DictReader(open(RV, encoding="utf-8")))
    y = np.array([e["gold_label"] == "Refuted" for e in ex])
    for name, flag in (("RefVerifier, lenient (Not Supported/NEI)", [e["verdict_gold"] in ("Not Supported", "NEI") for e in ex]),
                       ("RefVerifier, strict (not Supported)", [e["verdict_gold"] != "Supported" for e in ex])):
        f = np.array(flag)
        print("%-42s catches %2d of %d Incorrect, flags %2d of %d Correct" % (name, f[y].sum(), y.sum(), f[~y].sum(), (~y).sum()))
    s1 = s[:100]
    f = s1 >= CUT
    print("%-42s catches %2d of %d Incorrect, flags %2d of %d Correct" % ("ours at the cut", f[y].sum(), y.sum(), f[~y].sum(), (~y).sum()))
    print("first 100: our AUC %.3f (RefVerifier gives a verdict, not a ranking)" % R.auc(s1, y.astype(float)))
    # ours at RefVerifier's false-flag count: catch rate when we flag the same number of Correct items
    for name, flag in (("lenient", [e["verdict_gold"] in ("Not Supported", "NEI") for e in ex]), ("strict", [e["verdict_gold"] != "Supported" for e in ex])):
        nfp = int(np.array(flag)[~y].sum()); order = np.sort(s1[~y])[::-1]
        thr = order[nfp] if nfp < len(order) else -1
        f = s1 > thr
        print("ours with %2d false flags (RefVerifier %s): catches %d of %d" % (f[~y].sum(), name, f[y].sum(), y.sum()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"score": score, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
