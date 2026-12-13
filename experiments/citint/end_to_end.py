"""Fetch + Kev-4B on the Citation-Integrity labelled citations, scored against the human labels.

Only the annotated citations of each citing paper are checked, through the real pipeline
(verify_citations._prefetch, verify_citation), on what Phase 1 extracted from the paper's PDF.

    python experiments/citint/score_extract.py --split dev --save <job>/extract_dev.json
    python experiments/citint/end_to_end.py select <job> dev     # <job>/selected_dev.json, per-paper dirs
    python experiments/citint/end_to_end.py fetch <job> dev      # no GPU; web search off
    python experiments/citint/end_to_end.py score <job> dev      # needs Kev-4B on 8083
    python experiments/citint/end_to_end.py replay <job> dev     # needs Kev-4B; claim side vs evidence side
    python experiments/citint/end_to_end.py score <job> dev <url> _abs abstract-only   # passages hidden
    python experiments/citint/end_to_end.py score <job> dev <url> _pas passages-only   # abstract hidden
    python experiments/citint/end_to_end.py report <job> dev[,train]
    python experiments/citint/end_to_end.py score <job> dev <url> _cut   # rerun of the changed claims
    python experiments/citint/end_to_end.py report <job> dev,train _cut
    python experiments/citint/end_to_end.py score <job> dev <url> _d3 fresh   # another model on the server

Each citing paper gets a verify_citations job dir, <job>/<PMCID>/, so refs/ and fulltext/ are
per paper; http_cache.sqlite carries repeat lookups across papers. Web search is stubbed: it is
the last abstract step, ~4% of refs reach it, and SearXNG needs Docker.
"""
import collections, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_items import LABEL_SAROL
from check_extract import overlap
from extract_citing import extract
import fit_rule as f

import http_client
import verdict
import verify_citations as vc

FIT_ITEMS = ROOT / "jobs" / "citint_step2_20261029" / "train_pp10" / "blind_top10.json"
CLEAN = ROOT / "jobs" / "citint_step2_20261029"
CHECK_FIRST = 0.25


def select(job, split):
    """Every annotated citation with the extracted citation matched to it; refs per paper."""
    saved = json.load(open(job / ("extract_%s.json" % split), encoding="utf-8"))
    rows = []
    for pmcid, r in saved.items():
        if not r["annotated"]:
            continue
        ex = extract(pmcid) if any(a["found"] for a in r["annotated"]) else None
        if ex:
            markers = collections.defaultdict(list)
            for c in ex["citations"]:
                if c.get("marker"):
                    markers[c["claim"]].append(c["marker"])
            for c in ex["citations"]:
                if c.get("marker"):
                    c["sentence_markers"] = markers[c["claim"]]
            (job / pmcid).mkdir(exist_ok=True)
            (job / pmcid / "refs.json").write_text(json.dumps(ex["refs"], ensure_ascii=False), encoding="utf-8")
        for a in r["annotated"]:
            rows.append({"pmcid": pmcid, "split": split, "style": r["style"],
                         **{k: a[k] for k in ("file", "cited", "title", "label", "paragraph", "found", "right_ref")},
                         "citation": ex["citations"][a["citation"]] if a["found"] else None})
    json.dump(rows, open(job / ("selected_%s.json" % split), "w", encoding="utf-8"), ensure_ascii=False)
    print(split, len(rows), "annotated,", sum(r["found"] for r in rows), "found,",
          sum(r["right_ref"] for r in rows), "right reference")


def load_refs(job, pmcid, cache={}):
    if pmcid not in cache:
        cache[pmcid] = json.loads((job / pmcid / "refs.json").read_text(encoding="utf-8"))
    return cache[pmcid]


def key(r):
    return r["cited"] + "/" + r["file"]


def found_rows(job, split):
    return [r for r in json.load(open(job / ("selected_%s.json" % split), encoding="utf-8")) if r["found"]]


def fetch(job, split):
    http_client.enable_http_cache()
    todo = sorted({(r["pmcid"], r["citation"]["ref_number"]) for r in found_rows(job, split)})
    t0 = time.time()

    def one(t):
        try:
            return vc._prefetch(t[1], job / t[0], load_refs(job, t[0])).get("status")
        except Exception as e:
            print("  error", t, repr(e)[:200], flush=True)
            return "error"
    with ThreadPoolExecutor(vc.PREFETCH_WORKERS) as ex:
        done = collections.Counter(ex.map(one, todo))
    print(split, len(todo), "refs in %.0f s" % (time.time() - t0), dict(done))


def score(job, split, url=verdict.MODEL_URL, tag="", fresh=""):
    """With a tag: a rerun after a claim change, into results<tag>_<split>.json. Citations whose marked claim is the
    same under verdict.cut_claim keep their earlier result, so only the changed ones go to Kev. With fresh (another
    model): every citation goes to Kev. With fresh "abstract-only": every citation is scored as if no full text had
    been found (the passages are hidden), to fit the cut of abstract-only citations."""
    if fresh == "passages-only":   # the model sees only the retrieved passages, not the abstract (ROADMAP item 1c)
        whole = verdict.reference_text
        verdict.reference_text = lambda abstract, retrieved: whole("", retrieved)
    if fresh == "abstract-only":
        vc._load_or_fetch_fulltext = lambda *a, **k: {"status": "not_found"}
    rows = found_rows(job, split)
    path = job / ("results%s_%s.json" % (tag, split))
    out = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    if tag and not fresh:
        old = json.load(open(job / ("results_%s.json" % split), encoding="utf-8"))
        same = lambda r: old[key(r)].get("skipped") or verdict.cut_claim(old[key(r)]["kev_claim"]) == old[key(r)]["kev_claim"]
        out.update({key(r): old[key(r)] for r in rows if same(r)})
    todo = [r for r in rows if key(r) not in out]
    t0 = time.time()

    def one(r):
        c, p = r["citation"], job / r["pmcid"]
        ref = json.loads((p / "refs" / ("%03d.json" % c["ref_number"])).read_text(encoding="utf-8"))
        return key(r), vc.verify_citation(0, c, p, load_refs(job, r["pmcid"]), ref, url)
    with ThreadPoolExecutor(vc.SCORE_WORKERS) as ex:
        for n, (k, v) in enumerate(ex.map(one, todo), 1):
            out[k] = v
            if n % 200 == 0:
                json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
                print(n, "of", len(todo), "%.0f s" % (time.time() - t0), flush=True)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(split, len(todo), "citations in %.0f s" % (time.time() - t0), collections.Counter(
        v["skip_reason"] or v["source"] for v in out.values()))


def fetched(job, r):
    """The abstract fetch's record, and whether its title is the cited paper's (None: no title)."""
    n = r["citation"]["ref_number"]
    rec = json.loads((job / r["pmcid"] / "refs" / ("%03d.json" % n)).read_text(encoding="utf-8"))
    title = rec.get("title") or ""
    return rec, overlap(r["title"], title) >= 0.6 if title else None


def stage(job, r, v):
    if not r["found"]:
        return "not extracted"
    if v is None:
        return "not scored"
    if v.get("skipped"):
        return v["skip_reason"].split(":")[0]
    same = fetched(job, r)[1]
    if same is False or (same is None and not r["right_ref"]):
        return "wrong paper fetched"
    return "scored, " + v["source"]


def items_by_key():
    items = json.load(open(ROOT / "datasets" / "citint_items.json", encoding="utf-8"))["items"]
    return {(int(i["ref_id"].split("_")[0]), " ".join(i["citing_paragraph"].split()), i["label"]): i for i in items}


def clean_scores():
    """Kev's score on the benchmark's clean top10 input, per item id, from step 2's outputs."""
    out = {}
    for d in ("train_pp10", "dev"):
        answers = json.load(open(CLEAN / d / "kev_top10.json", encoding="utf-8"))
        out.update({k: verdict.score(a, "top10") for k, a in answers.items()})
    return out


def line(name, s, y):
    s, y = np.array(s, float), np.array(y, bool)
    top = s >= np.quantile(s, 1 - CHECK_FIRST)
    print("  %-30s n %4d  inaccurate %.2f  AUC %.3f  top 25%%: %.2f inaccurate, holds %.2f of them" % (
        name, len(y), y.mean(), f.auc(s, y), y[top].mean(), y[top].sum() / max(1, y.sum())))


def joined(job, split):
    """Scored citations with a benchmark item holding clean-input scores, keyed by item id."""
    by_key, clean = items_by_key(), clean_scores()
    res = json.load(open(job / ("results_%s.json" % split), encoding="utf-8"))
    out = {}
    for r in found_rows(job, split):
        v = res.get(key(r))
        item = by_key.get((int(r["cited"].split("_")[0]), " ".join(r["paragraph"].split()), r["label"]))
        if v and not v.get("skipped") and stage(job, r, v).startswith("scored") and item and item["id"] in clean:
            out[item["id"]] = (r, v, item)
    return out


def replay(job, split, url=verdict.MODEL_URL):
    """Swap one side at a time, on the items that have both inputs: the real claim with the
    benchmark's evidence, and the benchmark's claim with evidence retrieved from our fetched text."""
    blind = {}
    for d in ("train_pp10", "dev"):
        blind.update({b["id"]: b for b in json.load(open(CLEAN / d / "blind_top10.json", encoding="utf-8"))})
    todo = joined(job, split)
    t0 = time.time()

    def one(t):
        i, (r, v, item) = t
        n = r["citation"]["ref_number"]
        ref = json.loads((job / r["pmcid"] / "refs" / ("%03d.json" % n)).read_text(encoding="utf-8"))
        ft = job / r["pmcid"] / "fulltext" / ("%03d.json" % n)
        text = json.loads(ft.read_text(encoding="utf-8")) if ft.exists() else {}
        text = text.get("text") if text.get("status") == "found" else None
        got = verdict.retrieve(item["claim_marked"], ref["abstract"], text)             if text and len(text) >= vc.FULLTEXT_MIN_CHARS else []
        return i, {"real_claim_clean_evidence": verdict.ask_model(
                       {"ref_number": 1, "claim": v["kev_claim"], "abstract": blind[i]["abstract"]}, url),
                   "clean_claim_real_evidence": verdict.ask_model(
                       {"ref_number": 1, "claim": item["claim_marked"],
                        "abstract": verdict.reference_text(ref["abstract"], got)}, url)}
    with ThreadPoolExecutor(vc.SCORE_WORKERS) as ex:
        out = dict(ex.map(one, todo.items()))
    json.dump(out, open(job / ("replay_%s.json" % split), "w", encoding="utf-8"), ensure_ascii=False)
    clean = clean_scores()
    ids = sorted(out)
    y = [LABEL_SAROL.get(todo[i][2]["label"]) != "ACCURATE" for i in ids]
    print(split, len(ids), "items in %.0f s" % (time.time() - t0))
    line("real claim, real evidence", [todo[i][1]["flag_score"] for i in ids], y)
    for name in ("real_claim_clean_evidence", "clean_claim_real_evidence"):
        line(name.replace("_", " "), [verdict.score(out[i][name], "top10") for i in ids], y)
    line("clean claim, clean evidence", [clean[i] for i in ids], y)


def report(job, splits, tag=""):
    fit = {r["id"] for r in json.load(open(FIT_ITEMS, encoding="utf-8"))}
    by_key, clean = items_by_key(), clean_scores()
    rows = []
    for split in splits.split(","):
        res = json.load(open(job / ("results%s_%s.json" % (tag, split)), encoding="utf-8"))
        for r in json.load(open(job / ("selected_%s.json" % split), encoding="utf-8")):
            v = res.get(key(r))
            item = by_key.get((int(r["cited"].split("_")[0]), " ".join(r["paragraph"].split()), r["label"]))
            rows.append({**r, "v": v, "stage": stage(job, r, v), "id": item and item["id"],
                         "y": LABEL_SAROL.get(r["label"]) != "ACCURATE"})
    print("%d annotated citations, %d joined to benchmark items" % (len(rows), sum(bool(r["id"]) for r in rows)))
    print("\nStage (inaccurate share)")
    for st, n in collections.Counter(r["stage"] for r in rows).most_common():
        print("  %-30s %5d (%.2f)" % (st, n, np.mean([r["y"] for r in rows if r["stage"] == st])))
    for name, keep in (("all scored, fit items excluded", lambda r: r["id"] not in fit),
                       ("dev only", lambda r: r["split"] == "dev")):
        s = [r for r in rows if r["stage"].startswith("scored") and keep(r)]
        if not s:
            continue
        print("\n" + name)
        line("real inputs", [r["v"]["flag_score"] for r in s], [r["y"] for r in s])
        ft = [r for r in s if "full_text" in r["stage"]]
        line("  with full-text passages", [r["v"]["flag_score"] for r in ft], [r["y"] for r in ft])
        both = [r for r in s if r["id"] in clean]
        line("same items, real inputs", [r["v"]["flag_score"] for r in both], [r["y"] for r in both])
        line("same items, clean inputs", [clean[r["id"]] for r in both], [r["y"] for r in both])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, job, split = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    job.mkdir(parents=True, exist_ok=True)
    {"select": select, "fetch": fetch, "score": score, "replay": replay, "report": report}[cmd](job, split, *sys.argv[4:])
