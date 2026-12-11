"""Fetch coverage, CHECK share and score distribution per paper and by subject on bioRxiv 10k runs (ROADMAP 16).

    python experiments/biorxiv/coverage.py JOBROOT [JOBROOT ...] [--out DIR]

A JOBROOT holds one folder per paper, <id>/jobs/job_*/ as check_paper.py leaves it (jobs/biorxiv200_20261125/,
jobs/speed_biorxiv_20261124/main/cold/); a paper's newest job with verify_summary.json is read, a paper in two roots
from the first. Subject: the XML's hwp-journal-coll subject (else its heading subject, title-cased). Writes
coverage_papers.csv and coverage_summary.txt to --out (default: the first JOBROOT) and prints the summary.

Per reference record: found with an abstract, found without one, found as a web page, not found; full text when its
fulltext/ record is found. Per citation: scored or its skip reason; a scored one is on the full text (source
abstract+full_text or full_text), the abstract only (source abstract) or a web page. CHECK is report.py's own tiering
(report._outcome with the job's read_cut and read_cut_abstract). Groups: every subject with 10+ papers among those
read, the rest as "other"; percentages are pooled over the group's references or citations unless said per paper.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import report  # noqa: E402

XML = ROOT / "datasets/biorxiv10k/test2000"
SKIPS = ["ref_not_found", "no_abstract", "webpage_ref", "methods_citation", "not_a_sentence", "fragment", "error", "other"]
MIN_GROUP = 10


def subject(pid):
    x = (XML / pid / f"{pid}.xml").read_text(encoding="utf-8", errors="replace")
    m = re.search(r'subj-group-type="hwp-journal-coll">\s*<subject>([^<]+)', x) or \
        re.search(r'subj-group-type="heading">\s*<subject>([^<]+)', x)
    return m.group(1).strip().title() if m and m.group(1).isupper() else (m.group(1).strip() if m else "unknown")


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def paper(work):
    jobs = sorted(j for j in (work / "jobs").glob("job_*") if (j / "verify_summary.json").exists())
    if not jobs:
        return None
    job = jobs[-1]
    config = read_json(job / "config.json")
    cut, cut_abs = config.get("read_cut"), config.get("read_cut_abstract")
    refs = [read_json(p) for p in (job / "refs").glob("*.json")]
    ft = {r["ref_number"]: r for r in map(read_json, (job / "fulltext").glob("*.json"))}
    cits = [read_json(p) for p in (job / "citations").glob("*.json")]
    oc = read_json(work / "out_citations.json")
    done = read_json(work / "done.json") if (work / "done.json").exists() else {}
    hb = read_json(job / "verify_summary.json")["timing"].get("http_backoff") or {}
    xr = (hb.get("api.crossref.org") or {}).get("codes") or {}
    row = dict(id=work.name, subject=subject(work.name), job=str(job.resolve().relative_to(ROOT)).replace("\\", "/"),
               read_cut=cut, read_cut_abstract=cut_abs, refs_printed=len(oc["refs"]), refs=len(refs),
               found_abstract=0, found_no_abstract=0, found_webpage=0, not_found=0, ref_other=0,
               full_text=sum(1 for r in ft.values() if r.get("status") == "found"),
               citations=len(cits), scored=0, scored_full_text=0, scored_abstract=0, scored_webpage=0,
               check=0, check_full_text=0, check_abstract=0, check_webpage=0,
               process_wall_s=done.get("process_wall_s"),
               crossref_429=xr.get("429", 0), crossref_answers=sum(xr.values()))
    for r in refs:
        if r.get("status") == "found":
            k = "found_webpage" if r.get("content_type") == "webpage" else \
                "found_abstract" if (r.get("abstract") or "").strip() else "found_no_abstract"
        else:
            k = "not_found" if r.get("status") == "not_found" else "ref_other"
        row[k] += 1
    skips = Counter()
    scores = {"full_text": [], "abstract": [], "webpage": []}
    for c in cits:
        tier = report._outcome(c, cut, cut_abs)
        if tier == "NOT_CHECKED":
            reason = (c.get("skip_reason") or "error").split(":")[0]
            skips[reason if reason in SKIPS else "other"] += 1
            continue
        on = "abstract" if report._abstract_only(c) else "webpage" if c.get("source") == "webpage" else "full_text"
        row["scored"] += 1
        row[f"scored_{on}"] += 1
        scores[on].append(c["flag_score"])
        if tier == "CHECK":
            row["check"] += 1
            row[f"check_{on}"] += 1
    for k in SKIPS:
        row[f"skip_{k}"] = skips[k]
    row["check_share"] = round(row["check"] / row["scored"], 4) if row["scored"] else None
    allsc = sorted(s for v in scores.values() for s in v)
    row["score_median"] = round(statistics.median(allsc), 4) if allsc else None
    return row, scores


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def quart(v):
    if len(v) < 2:
        return f"n={len(v)}" + (f" {v[0]:.3f}" if v else "")
    q1, q2, q3 = statistics.quantiles(v, n=4)
    return f"n={len(v)} median {q2:.3f} (Q1 {q1:.3f}, Q3 {q3:.3f})"


def block(name, rows, scores):
    s = lambda k: sum(r[k] for r in rows)
    refs, found = s("refs"), s("found_abstract") + s("found_no_abstract") + s("found_webpage")
    cit, sc = s("citations"), s("scored")
    shares = [r["check_share"] for r in rows if r["check_share"] is not None]
    found_pp = [(r["found_abstract"] + r["found_no_abstract"] + r["found_webpage"]) / r["refs"] for r in rows if r["refs"]]
    ftsh_pp = [r["scored_full_text"] / r["scored"] for r in rows if r["scored"]]
    iqr = lambda v: (f"median {100 * statistics.median(v):.0f}%" + (
        f" (IQR {100 * statistics.quantiles(v, n=4)[0]:.0f}-{100 * statistics.quantiles(v, n=4)[2]:.0f}%)" if len(v) > 1 else "")) if v else "-"
    lines = [f"== {name}: {len(rows)} papers ==",
             f"references {refs} ({s('refs_printed')} printed entries): found {pct(found, refs)} "
             f"(with abstract {pct(s('found_abstract'), refs)}, no abstract {pct(s('found_no_abstract'), refs)}, "
             f"web page {pct(s('found_webpage'), refs)}), not found {pct(s('not_found'), refs)}"
             + (f", other {pct(s('ref_other'), refs)}" if s("ref_other") else "") + f"; per paper found {iqr(found_pp)}",
             f"full text {s('full_text')} = {pct(s('full_text'), found)} of found, {pct(s('full_text'), refs)} of references",
             f"citations {cit}: scored {sc} ({pct(sc, cit)}); of scored: full text {pct(s('scored_full_text'), sc)}, "
             f"abstract only {pct(s('scored_abstract'), sc)}, web page {pct(s('scored_webpage'), sc)}; "
             f"per paper full-text share {iqr(ftsh_pp)}",
             "not checked (% of citations): " + ", ".join(f"{k} {pct(s('skip_' + k), cit)}" for k in SKIPS if s("skip_" + k)),
             f"CHECK at the cut: {s('check')} = {pct(s('check'), sc)} of scored (full text {pct(s('check_full_text'), s('scored_full_text'))}, "
             f"abstract only {pct(s('check_abstract'), s('scored_abstract'))}, web page {pct(s('check_webpage'), s('scored_webpage'))}); "
             f"per paper {iqr(shares)}",
             f"scores, full text: {quart(sorted(scores['full_text']))}",
             f"scores, abstract only: {quart(sorted(scores['abstract']))}",
             f"scores, all scored: {quart(sorted(x for v in scores.values() for x in v))}", ""]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows, scores, seen = [], {}, set()
    for root in map(Path, a.roots):
        for work in sorted(p for p in root.iterdir() if p.is_dir() and (p / "jobs").is_dir()):
            if work.name in seen:
                continue
            got = paper(work)
            if got:
                seen.add(work.name)
                rows.append(got[0])
                scores[work.name] = got[1]
    out = Path(a.out or a.roots[0])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "coverage_papers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_subj = Counter(r["subject"] for r in rows)
    big = sorted((k for k, v in n_subj.items() if v >= MIN_GROUP), key=lambda k: -n_subj[k])
    groups = defaultdict(list)
    for r in rows:
        groups[r["subject"] if r["subject"] in big else "other"].append(r)
    merged = lambda rs: {k: [x for r in rs for x in scores[r["id"]][k]] for k in ("full_text", "abstract", "webpage")}
    cuts = Counter((r["read_cut"], r["read_cut_abstract"]) for r in rows)
    lines = [f"bioRxiv 10k coverage: {len(rows)} papers from {', '.join(a.roots)}; cuts (read_cut, read_cut_abstract): "
             + ", ".join(f"{k} on {v}" for k, v in cuts.items()),
             "subjects in the sample: " + ", ".join(f"{k} {v}" for k, v in n_subj.most_common()), ""]
    lines += block("all", rows, merged(rows))
    for g in big + (["other"] if groups["other"] else []):
        lines += block(g, groups[g], merged(groups[g]))
    text = "\n".join(lines)
    (out / "coverage_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {out / 'coverage_papers.csv'}, {out / 'coverage_summary.txt'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
