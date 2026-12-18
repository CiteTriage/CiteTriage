"""All prompt variants on the 2,225 labelled train + dev citations; one variant at a time, 4 threads. `python prompt_full.py OUTDIR`

Kept as run on 2026-11-19 (copied here from jobs/session_20261119/ on 2026-12-18; only the paths changed). It was
written against the code of that day: verdict.NOUL, KEV_URL, KEV_SERVER_ARGS and kev_ask are today's
verdict.QUESTIONS, MODEL_URL, SERVER_ARGS and ask_model, and vc.llamacpp_start is model_server.llamacpp_start, so it
does not run on today's code as it is. Run as `python prompt_full.py jobs/session_20261119/prompt`; its answers are jobs/session_20261119/prompt/scores.json (paper/data/ in the
public repository); `python experiments/citint/question_rerun.py rewordings` reports them on today's code.
"""
import json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import prompt_variants as P
from prompt_variants import R, vc, verdict, JOB
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
if not vc.server_running(verdict.KEV_URL):
    b, m = vc.server_paths(); vc.llamacpp_start(verdict.KEV_URL, b, m, verdict.KEV_SERVER_ARGS, OUT / "server.log")
rows = R.load(JOB, ""); keys = [R.key(r) for r in rows]
with ThreadPoolExecutor(8) as ex:
    items = list(ex.map(P.item, rows))
    items20 = list(ex.map(lambda r: P.item(r, k=20), rows)) if any(n.startswith("R20") and n not in json.load(open(OUT / "scores.json")) for n in P.VARIANTS) else None
scores = json.load(open(OUT / "scores.json")) if (OUT / "scores.json").exists() else {}
sp = np.array([r["split"] for r in rows]); yy = np.array([r["y"] for r in rows])
def train_auc(name): return R.auc(np.array(scores[name])[sp == "train"], yy[sp == "train"])
todo = dict(P.VARIANTS)
if all(n in scores for n in P.SIBLINGS):
    best = max(P.SIBLINGS, key=train_auc)
    pass   # T1 dropped: the citing-paper line was worse on its own (T0), for a reason read in the cases
for name, (s, q) in todo.items():
    if name in scores: continue
    verdict.STATE, verdict.NOUL["overstates"] = s, q
    t = time.time()
    own = "{year}" in s or "@@CITING@@" in s
    f = (lambda it: P.ask_year(it, s, q)) if own else (lambda it: verdict.kev_ask(it, verdict.KEV_URL)["overstates"])
    if own:
        verdict.STATE = P.S0   # the year variants build their own state
    with ThreadPoolExecutor(4) as ex:
        its = list(ThreadPoolExecutor(8).map(lambda r: P.item(r, abstract_only=True), rows)) if name.startswith("A") else items20 if name.startswith("R20") else list(ThreadPoolExecutor(8).map(lambda r: P.item(r, method="bm25_bge"), rows)) if name.startswith("H ") else list(ThreadPoolExecutor(8).map(lambda r: P.item(r, method="bm25_qwen"), rows)) if name.startswith("H2 ") else list(ThreadPoolExecutor(8).map(lambda r: P.item(r, method="gold"), rows)) if name.startswith("G ") else items
        scores[name] = list(ex.map(f, its))
    json.dump(scores, open(OUT / "scores.json", "w"))
    print("%s done in %.0f s" % (name, time.time() - t), flush=True)

y = np.array([r["y"] for r in rows]); grp = np.array([r["paper"] for r in rows])
if all(n in scores for n in P.SIBLINGS):
    print("sibling choice, train AUC only:", ", ".join("%s %.4f" % (n[:2], train_auc(n)) for n in P.SIBLINGS), "-> chosen", max(P.SIBLINGS, key=train_auc)[:2])
own = re.compile(r"\b(we|our|ours|us)\b|\b(this|the present|the current) (study|work|cohort|analysis|trial|report|paper)\b|\bhere(in)?\b", re.I)
o = np.array([bool(own.search(re.sub(r"\[\d+\]", "", r["v"]["kev_claim"]))) for r in rows])
case3 = keys.index("076_PMC3139665/PMC4591579_1.json")
base = np.array(scores["V0 as now"])
stored = np.array([r["v"]["kev"]["overstates"] for r in rows])
print("V0 reproduces stored: largest difference %.4f" % np.abs(base - stored).max())


def boot(f, n=2000, seed=1):
    uniq = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in uniq}; rng = np.random.RandomState(seed)
    return np.percentile([f(np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(n)], [2.5, 97.5])


def reads(s, m=slice(None)):
    s, yy = s[m], y[m]; c = np.quantile(s[yy == 1], 0.10); return (s >= c).mean(), c


print("%-42s %7s %22s %7s %9s %8s %8s %7s" % ("variant", "AUC", "vs now (95%)", "read", "own AUC", "own FA", "case 3", "rank"))
for name, s in scores.items():
    raw = np.array(s); s = 1 - raw if "(1 - P)" in name else raw; rd, cut = reads(s)
    print("   %s: P(yes) mean %.3f, correlation with V0 %+.2f, AUC of raw P(yes) %.3f" % (name[:2], raw.mean(), np.corrcoef(raw, base)[0, 1], R.auc(raw, y)))
    lo, hi = boot(lambda b: R.auc(s[b], y[b]) - R.auc(base[b], y[b]))
    fa = (s[o & (y == 0)] >= cut).mean()
    print("%-42s %.4f %+.4f (%+.4f,%+.4f) %6.1f%% %9.3f %7.0f%% %8.3f %6.0f%%" % (
        name, R.auc(s, y), R.auc(s, y) - R.auc(base, y), lo, hi, 100 * rd, R.auc(s[o], y[o]), 100 * fa, s[case3], 100 * (s > s[case3]).mean()))
tw = re.compile(r"\b(still|currently|current|to date|remains?|now|nowadays|recent(ly)?|so far|at present|presently|"
                r"(last|past|recent) (few |\d+ |two |three |four |five |ten |several )?(years?|decades?)|this (decade|century))\b", re.I)
t = np.array([bool(tw.search(r["v"]["kev_claim"])) for r in rows])
print("claims with time words: %d" % t.sum())
for name, s in scores.items():
    raw = np.array(s); s = 1 - raw if "(1 - P)" in name else raw
    print("   %-42s time-word AUC %.3f" % (name, R.auc(s[t], y[t])))
print("read = share of citations at the variant's own cut (10%% of bad passed); own = the %d claims with own-study wording; FA = accurate ones flagged at that cut; rank = share scored above case 3" % o.sum())

base_tr = np.array(scores["V0 as now"])
print("dev and halves for the choice and the citing-paper lines (vs V0):")
for name in [n for n in scores if n.startswith(("S", "T", "V4"))]:
    s = np.array(scores[name]); dv = sp == "dev"
    papers = np.unique(grp); rng = np.random.RandomState(7); d = []
    for t in range(20):
        half = set(rng.choice(papers, len(papers) // 2, replace=False)); m = np.array([p in half for p in grp])
        d += [R.auc(s[m], y[m]) - R.auc(base_tr[m], y[m]), R.auc(s[~m], y[~m]) - R.auc(base_tr[~m], y[~m])]
    d = np.array(d)
    print("   %-40s train %+.4f  dev %+.4f  halves ahead %d of 40" % (name, train_auc(name) - train_auc("V0 as now"),
          R.auc(s[dv], y[dv]) - R.auc(base_tr[dv], y[dv]), (d > 0).sum()))
