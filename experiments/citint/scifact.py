"""SciFact (Wadden et al. 2020, AllenAI release, CC BY-NC 2.0): d3-mini's `overstates` score on claims against their cited abstract.

    python experiments/citint/scifact.py [score|report] [scifact|scitance]

Data: datasets/scifact/data/{claims_dev.jsonl,corpus.jsonl} (the release's data.tar.gz; the labelled test claims are not public).
One item per (dev claim, cited document): Supported if the document holds SUPPORT evidence for the claim, Refuted if it holds
CONTRADICT evidence, NEI if the claim cites it with no evidence (the document does not decide the claim). The claim is a
standalone sentence, not a citance. Input: the claim with " [1]" appended, the document's abstract as the reference text,
the shipped pair; for a pair with the reference entry, the document's title stands in for it (SciFact only). A claim cited to a document that does not support it is what a bad citation is here; the errors are not
found in papers, so this is a check of the score, not accuracy.

SCitance (Alvarez, Bennett, Wang, SDP 2024; github.com/larchlab/scitance, no licence file; SciFact-derived) has the same
shape with real citances as claims and LLM-written negations as the Refuted ones (datasets/scitance/{train,dev,test,corpus}.jsonl,
`doc_ids` for `cited_doc_ids`, evidence labels only). Its test split is RefVerifier's (ids `scitance-<claim>-<doc>`).

score: starts the model server, writes jobs/<set>_scores.json. report: AUC of Refuted and NEI against Supported
(bootstrap over claims), the share flagged at the abstract-only cut, and the first 100 items against RefVerifier's verdicts
(`runs/stage4/gold/scifact`: the same items, ids `scifact-<claim>-<doc>`).
"""
import csv
import os
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sciciteval as S  # noqa: E402  (server, paths, the model pair)

ROOT, R, verdict = S.ROOT, S.R, S.verdict
NAME = (sys.argv[2] if len(sys.argv) > 2 else "scifact")
DATA = ROOT / ("datasets/scifact/data" if NAME == "scifact" else "datasets/scitance")
RV = ROOT / ("datasets/refverifier-atiqser26/runs/stage4/gold/%s/stage34_examples.csv" % NAME)
PAIR_TAG = "" if Path(os.environ.get("CITECHECK_PARAMS") or "verdict_params_d3mini_entry.json").name == "verdict_params_d3mini_entry.json" else     "_" + Path(os.environ["CITECHECK_PARAMS"]).stem.replace("verdict_params_d3mini_", "")
OUT = ROOT / ("jobs/%s_scores%s.json" % (NAME, PAIR_TAG))
CUT = verdict.params()["read_cut_abstract"]   # abstract-only reference text: the pipeline's abstract-only cut
FILES = {"scifact": ("claims_dev.jsonl",), "scitance": ("train.jsonl", "dev.jsonl", "test.jsonl")}


def items():
    corpus = {}
    for l in open(DATA / "corpus.jsonl", encoding="utf-8"):
        d = json.loads(l); corpus[d["doc_id"]] = d
    out = []
    for f in FILES[NAME]:
        for l in open(DATA / f, encoding="utf-8"):
            c = json.loads(l)
            for doc in c.get("cited_doc_ids", c.get("doc_ids")):
                labs = {e["label"] for e in c["evidence"].get(str(doc), [])}
                lab = "Supported" if "SUPPORT" in labs else "Refuted" if "CONTRADICT" in labs else "NEI"
                out.append(dict(id="%s-%d-%d" % (NAME, c["id"], doc), claim_id=c["id"], label=lab, split=f.split(".")[0].split("_")[-1],
                                claim=c["claim"].strip() + " [1]",
                                abstract=" ".join(s.strip() for s in corpus[doc]["abstract"]),
                                title=corpus[doc]["title"] if NAME == "scifact" else None))   # SCitance's "title" is the abstract's first sentence
    return out


def ask(it):
    return verdict.ask_model(dict(ref_number=1, claim=it["claim"], abstract=it["abstract"], entry=verdict.entry_text(it["title"])),
                           S.URL)["overstates"]


def score():
    its = items()
    with S.serve(NAME):
        t = time.time()
        with ThreadPoolExecutor(4) as ex:
            s = list(ex.map(ask, its))
        print("%d items, %.0f s" % (len(its), time.time() - t))
        json.dump({"cut": CUT, "ids": [i["id"] for i in its], "scores": s}, open(OUT, "w"))


def report():
    its = items(); s = np.array(json.load(open(OUT))["scores"])
    lab = np.array([i["label"] for i in its]); cl = np.array([i["claim_id"] for i in its]); sup = lab == "Supported"
    print("%d items: %s; cut %.4f (the abstract-only cut)" % (len(its), {k: int((lab == k).sum()) for k in ("Supported", "Refuted", "NEI")}, CUT))
    for name, m in (("Refuted", lab == "Refuted"), ("NEI", lab == "NEI"), ("Refuted + NEI", lab != "Supported")):
        a, lo, hi = S.boot_auc((s[m], cl[m]), (s[sup], cl[sup]), cl)
        print("%-14s n=%3d  AUC vs Supported %.3f (%.3f-%.3f)  flagged at cut %3.0f%%  median score %.2f"
              % (name, m.sum(), a, lo, hi, 100 * (s[m] >= CUT).mean(), np.median(s[m])))
    print("%-14s n=%3d  flagged at cut %3.0f%%  median score %.2f" % ("Supported", sup.sum(), 100 * (s[sup] >= CUT).mean(), np.median(s[sup])))
    sp = np.array([i["split"] for i in its])
    for k in sorted(set(sp)):
        m = (sp == k) & (lab != "Supported"); c = (sp == k) & sup
        print("split %-6s Refuted+NEI n=%3d vs Supported n=%3d: AUC %.3f (%.3f-%.3f)" % ((k, m.sum(), c.sum()) + S.boot_auc((s[m], cl[m]), (s[c], cl[c]), cl)))
    # the first 100 items are RefVerifier's; flag = a verdict short of Supported (strict) or Not Supported/NEI (lenient)
    ex = list(csv.DictReader(open(RV, encoding="utf-8")))
    ids = {i["id"]: k for k, i in enumerate(its)}
    miss = [e["example_id"] for e in ex if e["example_id"] not in ids]
    assert not miss, miss[:3]
    ix = np.array([ids[e["example_id"]] for e in ex]); s1 = s[ix]
    bad = np.array([e["gold_label"] != "Supported" for e in ex])
    assert (lab[ix] == np.array([{"Supported": "Supported", "Refuted": "Refuted", "NEI": "NEI"}[e["gold_label"]] for e in ex])).all()
    print("first %d items: %d Supported, %d Refuted+NEI; our AUC %.3f; ours at the cut catches %d of %d for %d false flags"
          % (len(ex), (~bad).sum(), bad.sum(), R.auc(s1, bad.astype(float)), (s1 >= CUT)[bad].sum(), bad.sum(), (s1 >= CUT)[~bad].sum()))
    for col in ("verdict_gold", "verdict_located", "verdict_located_neighbours"):
        for name, ok in (("lenient", ("Not Supported", "NEI")), ("strict", ("Not Supported", "NEI", "Partially Supported"))):
            f = np.array([e[col] in ok for e in ex]); nfp = int(f[~bad].sum())
            thr = np.sort(s1[~bad])[::-1][nfp] if nfp < (~bad).sum() else -1
            g = s1 > thr
            print("RefVerifier %-26s %-8s catches %2d of %d, %2d false flags | ours at the same false flags: %2d of %d"
                  % (col, name, f[bad].sum(), bad.sum(), nfp, g[bad].sum(), bad.sum()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"score": score, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
