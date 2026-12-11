"""Check Phase 1 output on Citation-Integrity citing papers against the annotated citations.

For each annotated citation (annotations/<split>/citations/<cited>/PMC…_n.json): the marker text
gives the reference number(s) as printed in the citing paper; the cited paper's title is the
first line of annotations/<split>/references/<cited>.txt. Reported per citation:
  ref_ok    our parsed reference with that number shares ≥ 50% of the cited title's words
  found     an extracted citation with that number whose sentence shares ≥ 60% of the
            annotated citation context's words (best overlap given)
Input: datasets/citint_citing/extract/PMC….json (extract_citing.py).

    python experiments/citint/check_extract.py --sample 10 [--seed 1] [--split train,dev]
"""
import argparse, functools, glob, json, os, random, re, sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets")
ANN = os.path.join(D, "ci_annotations", "annotations")
EXTRACT = os.path.join(D, "citint_citing", "extract")
WORD_RE = re.compile(r"[a-z0-9]+")
PLACEHOLDER_RE = re.compile(r"<\|(?:multi_|other_)?cit\|>")


@functools.lru_cache(maxsize=None)  # score_extract.align_refs compares every pair; callers don't mutate
def words(text):
    return set(WORD_RE.findall(text.lower())) - {"the", "of", "and", "in", "a", "to", "for", "with", "is", "on"}


def overlap(needle, hay):
    n = words(needle)
    return len(n & words(hay)) / len(n) if n else 0.0


def marker_numbers(text):
    nums = []
    for part in re.split(r"[,;]", re.sub(r"[\[\]()]", " ", text)):
        m = re.match(r"\s*(\d+)\s*[-–—]\s*(\d+)\s*$", part)
        if m and int(m.group(2)) - int(m.group(1)) < 50:
            nums += range(int(m.group(1)), int(m.group(2)) + 1)
        elif re.fullmatch(r"\s*\d+\s*", part):
            nums.append(int(part))
    return nums


def annotations(splits):
    for split in splits:
        for f in sorted(glob.glob(os.path.join(ANN, split.capitalize(), "citations", "*", "PMC*_*.json"))):
            cited = os.path.basename(os.path.dirname(f))
            ref_txt = os.path.join(ANN, split.capitalize(), "references", cited + ".txt")
            title = open(ref_txt, encoding="utf-8").readline().lstrip("# ").strip()
            yield os.path.basename(f).split("_")[0], f, cited, title, json.load(open(f, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split", default="train,dev")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    by_paper = {}
    for pmcid, f, cited, title, a in annotations(args.split.split(",")):
        by_paper.setdefault(pmcid, []).append((f, cited, title, a))
    numeric = [p for p, rows in by_paper.items()
               if all(marker_numbers(a["marker_span"]["text"]) for _, _, _, a in rows)
               and os.path.exists(os.path.join(EXTRACT, p + ".json"))]
    random.seed(args.seed)
    sample = random.sample(sorted(numeric), args.sample)
    print(f"{len(numeric)} numeric-marker papers with extraction output; sample {len(sample)} (seed {args.seed})\n")

    totals = {"citations": 0, "ref_ok": 0, "found": 0}
    for p in sample:
        ex = json.load(open(os.path.join(EXTRACT, p + ".json"), encoding="utf-8"))
        s = ex["stats"]
        print(f"=== {p}  pages {s['pages']} split {s['split_method']} refs {s['n_refs']} citations {s['n_citations']}")
        for f, cited, title, a in by_paper[p]:
            ctx = PLACEHOLDER_RE.sub(" ", " ".join(c["text"] for c in a["citation_context"]))
            nums = marker_numbers(a["marker_span"]["text"])
            ref_ov = max((overlap(title, ex["refs"].get(str(n), {}).get("ref_text") or "") for n in nums), default=0)
            cands = [c for c in ex["citations"] if c["ref_number"] in nums]
            best = max(cands, key=lambda c: overlap(ctx, c["claim"]), default=None)
            cl_ov = overlap(ctx, best["claim"]) if best else 0.0
            totals["citations"] += 1
            totals["ref_ok"] += ref_ov >= 0.5
            totals["found"] += cl_ov >= 0.6
            print(f"  {os.path.basename(f)}  marker '{a['marker_span']['text']}' → {nums}  label {a['label']}")
            print(f"    cited title : {title[:110]}")
            for n in nums[:3]:
                print(f"    our ref {n:<4}: {(ex['refs'].get(str(n), {}).get('ref_text') or '—')[:110]}")
            print(f"    ref_ok {ref_ov:.2f} | {len(cands)} extracted citations with that number | best overlap {cl_ov:.2f}")
            print(f"    annotated   : {ctx.strip()[:220]}")
            print(f"    extracted   : {(best['claim'] if best else '—')[:220]}")
        print()
    print(f"TOTAL {totals['citations']} annotated citations | reference number points to the cited paper "
          f"{totals['ref_ok']} | citing sentence found {totals['found']}")


if __name__ == "__main__":
    main()
