"""Flatten the Citation-Integrity corpus (Sarol et al. 2024) into one item per citation.

Inputs (git-ignored, under datasets/):
  Citation-Integrity/            clone of github.com/ScienceNLP-Lab/Citation-Integrity
  ci_annotations/annotations/    Data/annotations.zip unzipped (citing paragraphs, raw labels)
Output: datasets/citint_items.json

Ids are the MultiVerS-format claim ids, so test items are "citint-N" exactly as in
RefVerifier's runs/stage4/sweep/*/stage34_examples.csv.
"""
import glob, json, os, re, sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets")
MV = os.path.join(D, "Citation-Integrity", "Data", "multivers-format")
ANN = os.path.join(D, "ci_annotations", "annotations")

# RefVerifier's 3-way mapping (inferred by joining their 100 test items: ACCURATE/INDIRECT* →
# Supported, OVERSIMPLIFY/CONTRADICT/NOT_SUBSTANTIATE → Refuted, evidence-less → NEI).
# Evidence-less items are exactly the ETIQUETTE and IRRELEVANT ones.
LABEL3 = {"ACCURATE": "Supported", "INDIRECT": "Supported", "INDIRECT_NOT_REVIEW": "Supported",
          "OVERSIMPLIFY": "Refuted", "CONTRADICT": "Refuted", "NOT_SUBSTANTIATE": "Refuted",
          "MISQUOTE": "Refuted", "ETIQUETTE": "NEI", "IRRELEVANT": "NEI"}
# Sarol et al.'s own 3-way evaluation grouping (their Table 4). INDIRECT_NOT_REVIEW is not
# listed in the paper; grouped with INDIRECT here.
LABEL_SAROL = {"ACCURATE": "ACCURATE", "INDIRECT": "ACCURATE", "INDIRECT_NOT_REVIEW": "ACCURATE",
               "CONTRADICT": "NOT_ACCURATE", "NOT_SUBSTANTIATE": "NOT_ACCURATE",
               "OVERSIMPLIFY": "NOT_ACCURATE", "MISQUOTE": "NOT_ACCURATE",
               "ETIQUETTE": "NOT_ACCURATE", "IRRELEVANT": "IRRELEVANT"}
# Our verdict scheme. ETIQUETTE ("unclear what is being cited", mostly multi-citations,
# possible citation padding) has no evidence and no counterpart verdict, so it stays separate.
LABEL_OURS = {"ACCURATE": "SUPPORTED", "INDIRECT": "SUPPORTED", "INDIRECT_NOT_REVIEW": "SUPPORTED",
              "OVERSIMPLIFY": "PARTIALLY_SUPPORTED", "MISQUOTE": "PARTIALLY_SUPPORTED",
              "CONTRADICT": "UNSUPPORTED", "NOT_SUBSTANTIATE": "UNSUPPORTED",
              "IRRELEVANT": "UNSUPPORTED", "ETIQUETTE": "ETIQUETTE"}
CIT_RE = re.compile(r"\s*\(?<\|(?:multi_|other_)?cit\|>\)?")
MARKER_RE = re.compile(r"<\|(multi_|other_)?cit\|>")


def marked(claim_raw):
    """Claim as the pipeline sees it: the cited group as [1], other citations as [2], [3], ..."""
    n = iter(range(2, 1000))
    return MARKER_RE.sub(lambda m: "[%d]" % (next(n) if m.group(1) == "other_" else 1), claim_raw)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", CIT_RE.sub("", s).lower())


def fetch_abstracts(ref_ids):
    """Abstracts from Europe PMC via the pipeline's own PMC resolver, cached in datasets/.

    The markdown papers have no reliable abstract boundary (headings, structured abstracts),
    and fetching is what the pipeline would do anyway.
    """
    path = os.path.join(D, "citint_abstracts.json")
    cache = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    missing = [r for r in ref_ids if not cache.get(r)]
    if missing:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        from fetch_papers import _abstract_by_url
        for r in missing:
            rec = _abstract_by_url("https://www.ncbi.nlm.nih.gov/pmc/articles/%s/" % r.split("_")[1])
            cache[r] = rec and rec.get("abstract")
        json.dump(cache, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return cache


def main():
    corpus = {}
    for line in open(os.path.join(MV, "corpus.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        corpus[d["doc_id"]] = d["abstract"]
    # Paper and citation folders are keyed by the numeric prefix (3 digits, "0100" for the last), which is unique across splits.
    papers, raw = {}, {}
    for folder in ("Train", "Dev", "Test"):
        for line in open(os.path.join(ANN, folder, "references_paragraph.json"), encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                papers[int(r["ref_id"].split("_")[0])] = r
        for f in sorted(glob.glob(os.path.join(ANN, folder, "citations", "*", "*.json"))):
            raw.setdefault(int(os.path.basename(os.path.dirname(f)).split("_")[0]), []).append(json.load(open(f, encoding="utf-8")))
    abstracts = fetch_abstracts(sorted(r["ref_id"] for r in papers.values()))
    items, unjoined = [], 0
    for split in ("train", "dev", "test"):
        for line in open(os.path.join(MV, "claims-%s.jsonl" % split), encoding="utf-8"):
            c = json.loads(line)
            refnum = c["cited_doc_ids"][0] // 1000
            paper = papers[refnum]
            # Join to the raw annotation for the citing paragraph and the fine-grained label
            # (evidence-less ETIQUETTE / IRRELEVANT carry no label in the MultiVerS file).
            key = norm(c["claim"])
            cands = [r for r in raw[refnum] if norm(" ".join(x["text"] for x in r["citation_context"])) == key]
            if not cands:
                cands = [r for r in raw[refnum] if key and key in norm(r["citing_paragraph"])]
            labels = {e["label"] for evs in c["evidence"].values() for e in evs}
            if labels:
                cands = [r for r in cands if r["label"] in labels] or cands
            else:
                cands = [r for r in cands if not r["evidence_segments"]] or cands
            r = cands[0] if cands else None
            if r is None:
                unjoined += 1
            label = r["label"] if r else (labels.pop() if len(labels) == 1 else None)
            evidence = [corpus[int(doc)][s] for doc, evs in sorted(c["evidence"].items())
                        for e in evs for s in e["sentences"]]
            items.append({
                "id": "citint-%d" % c["id"] if split == "test" else "citint-%s-%d" % (split, c["id"]),
                "split": split,
                "ref_id": paper["ref_id"],
                "claim": CIT_RE.sub("", c["claim"]).strip(),
                "claim_raw": c["claim"],
                "claim_marked": marked(c["claim"]),
                "citing_paragraph": r["citing_paragraph"].strip() if r else None,
                "label": label,
                "label3": LABEL3.get(label),
                "label_sarol": LABEL_SAROL.get(label),
                "label_ours": LABEL_OURS.get(label),
                "evidence": evidence,
                "evidence_docs": sorted(int(d) for d in c["evidence"]),
                "title": paper["paragraphs"][0].lstrip("# ").strip(),
                "abstract": abstracts[paper["ref_id"]],
            })
    papers_out = {r["ref_id"]: r["paragraphs"] for r in papers.values()}
    json.dump({"items": items, "papers": papers_out},
              open(os.path.join(D, "citint_items.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(len(items), "items,", len(papers_out), "cited papers,", unjoined, "without a raw annotation match")


if __name__ == "__main__":
    main()
