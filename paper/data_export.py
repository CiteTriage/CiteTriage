"""Write the paper's data without the papers' text: paper/data/<job>/ from jobs/<job>/.

    .venv/Scripts/python paper/data_export.py [OUT]     (default paper/data; public/export.py writes it into the public repository)

The two labelled jobs (Citation-Integrity train + dev, and the one test read) keep the same file names and layout, so
paper_numbers.py and the figure scripts read either folder (experiments/citint/reads.py: job_dir). Removed: the citing
sentences and paragraphs, the reference entries, and the passages and evidence from the cited works. Kept: ids,
splits, labels, every model's answers and scores, full-text status and source, skip reasons, the number of passages
read, timings, and the stored answers of the generative models (a number or a short reply, no prompt text).
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "data"

TEXT_RESULT = {"claim", "evidence", "kev_claim", "kev_entry", "kev_context"}
TEXT_SELECTED = {"paragraph"}

# Result tags the paper reads: d3-mini with passages and on the abstract alone, then every other model in Figure 3 and S4.
TAGS = {"e2e_20261110": ["", "_abs", "_d3_edge", "_d3_lite", "_d3_nano", "_d3_mini_q8", "_d3_flash", "_d3_27b_iq4",
                         "_knowline4b", "_glide9b", "_glide", "_ll_qwen38-27b-iq3xxs_nothink_rubric",
                         "_ll_qwen38-27b-iq3xxs_low_rubric", "_cc_claude-sonnet-5-5_high_rubric",
                         "_or_qwen38-24t-a95b_low_rubric"],
        "e2e_test_20261205": ["", "_abs", "_d3_27b_iq4"]}
SPLITS = {"e2e_20261110": ["train", "dev"], "e2e_test_20261205": ["test"]}
# Copied as they are: no text from the papers in them.
AS_IS = {"e2e_20261110": ["split_features.json", "timing/*.txt", "llama/qwen38-27b-iq3xxs_*_rubric.jsonl",
                          "claude_code/claude-sonnet-5-5_high_rubric.jsonl", "openrouter/qwen38-24t-a95b_low_rubric.jsonl"],
         "e2e_test_20261205": ["compare_d3_27b_iq4.txt", "refverifier_test.json"],
         # Supplement S3: d3-mini's score on each item of the three benchmarks (ids and scores; the text is in the datasets)
         "": ["sciciteval_scores.json", "scifact_scores.json", "scitance_scores.json"],
         # Supplement S1: extraction on the held-out bioRxiv 10k validation split (per preprint), fetching on 195 preprints
         "biorxiv_extract_val": ["score_val_20261126.json", "score_val_20261126.txt"],
         "biorxiv200_20261125": ["coverage_papers.csv", "coverage_summary.txt"],
         # The 100 bioRxiv preprints from start to report (Figure 1): per-paper times and counts
         "speed_biorxiv_20261124/run100_20261201": ["paper_phases.json", "table.txt", "speed.csv"],
         # d3-mini and the d3 27B on the processor alone (Discussion): seconds, tokens and scores per citation
         "speed": ["per_citation_cpu.json", "per_citation_cpu_d327b_partial.json"],
         # Results, Ranking: other questions in place of the chosen one, and the 2026-11-19 rewordings (scores only)
         "question_rerun_20261217": ["answers.json", "report.json"],
         "session_20261119/prompt": ["scores.json"]}


def slim_result(v):
    v = {k: x for k, x in v.items() if k not in TEXT_RESULT}
    if isinstance(v.get("retrieved"), list):
        v["retrieved"] = len(v["retrieved"])   # how many passages the model read; reads.py needs only whether any
    return v


def slim_selected(r):
    r = {k: x for k, x in r.items() if k not in TEXT_SELECTED}
    if r.get("citation"):
        r["citation"] = {k: x for k, x in r["citation"].items() if k != "claim"}
    return r


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=0), encoding="utf-8")


def main(out=OUT):
    for job in AS_IS:
        src, dst = ROOT / "jobs" / job, Path(out) / job
        for sp in SPLITS.get(job, []):
            sel = json.load(open(src / ("selected_%s.json" % sp), encoding="utf-8"))
            dump([slim_selected(r) for r in sel], dst / ("selected_%s.json" % sp))
            for tag in TAGS[job]:
                res = json.load(open(src / ("results%s_%s.json" % (tag, sp)), encoding="utf-8"))
                dump({k: slim_result(v) for k, v in res.items()}, dst / ("results%s_%s.json" % (tag, sp)))
        for pattern in AS_IS[job]:
            hits = sorted(src.glob(pattern))
            if not hits:
                raise SystemExit("data_export: nothing matches jobs/%s/%s" % (job, pattern))
            for f in hits:
                (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / f.relative_to(src))
        n = sum(1 for _ in dst.rglob("*") if _.is_file())
        size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
        print("%s: %d files, %.1f MB" % (dst, n, size / 1e6))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
