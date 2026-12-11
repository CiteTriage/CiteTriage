---
name: cite-check
description: Check whether the citations in a research paper (PDF, Markdown, JATS XML, PMCID or DOI) support the claims they are attached to. Use when asked to verify, audit or spot-check a paper's references. Runs a local model that ranks citations by how likely they are wrong; you then read the top of the list and judge.
---

# cite-check

The tool ranks citations; it does not decide. A high score means "read this", not "wrong". The score (a percent) is
the chance the citation is inaccurate: the model's P(yes) that the claim says more than the cited text, calibrated on
human labels, for a paper with as many inaccurate citations as the labelled set (the summary gives its share; real
papers have fewer). It sets the reading order and lets you stop on a budget (see below); it is
not evidence. Your job is the second pass: for each citation you read, decide from the text whether it is actually
wrong, and quote the passage that shows it.

## Run

Three steps, in this order: run the tool; get the full texts it could not and run it again (the next section; skip
only if the output has no "Full text not read" list); then read.

```
python check_paper.py PAPER --quiet
```

(Package name and `uvx` call are step 5 of ROADMAP.md.) The output is a short summary and one line per
CHECK citation: `citation | ref | score | claim | closest passage`. Note the job directory it prints.

The lines come in two halves: citations checked on the full text first, then, after a divider ("checked on the abstract
only"), those whose full text could not be read (the passage column says "(abstract only)"). The model saw no passages
for the second half, so a flag there more often means "the abstract does not show it" than "the paper contradicts it".
Read the first half first, then go on into the second: do not stop at the divider. For each abstract-only citation,
open it (`python report.py JOB --citation N` shows the abstract) and:
- **The abstract settles it**, because it states the claim plainly or contradicts it: judge it on the abstract, and say
  "judged on the abstract" in `note`.
- **The claim needs detail the abstract lacks** (a figure, a subgroup, a method): read the full text if you have it or
  can get it; otherwise record `cannot_check` and go on to the next. An abstract that only lacks the detail is never
  `unsupported`.

If the output says none of the citations could be checked (no reference list was found, or every citation is NOT
CHECKED), stop there and tell the user: the tool did not work on this paper, and there is no ranking to read.

## Second run: get the full texts the tool could not

The output ends with "Full text not read for these references": up to 12 lines, the reference with most citations at
stake first (flagged on the abstract only, or not checked at all), each with where to open it (a free copy if one is
known, the DOI, else a search) and the file name to save it under. Before you read anything, get what you can:

1. Work down the list from the top. For each reference try its links, free copies first. Save the article as
   `library/<name>.pdf` (the `library/` folder next to `check_paper.py`, the name exactly as the line gives it). If you
   can read the article only as a web page, save its text verbatim as `library/<name>.md`, never a summary of it (a
   fetch tool that returns a digest of the page does not give you the text). Save only the article itself, with its
   methods and results: not a landing page, an abstract, or a supplement.
2. Most publishers refuse scripts, and PMC serves a block page: a plain download got 6 of 107 such PDFs in a test. A browser you can drive (the
   user's own, with their sign-ins) does much better; without one, try the first three references, and if they fail
   stop and give the user the list: they may have the PDFs already (an author does) or access through a library. Give
   up on a reference after its links fail (a paywall, a login, a block); do not search for pirate copies. Spend at most
   about 10k tokens on this step.
3. If you saved at least one, run the tool again on the same job, with the command the output's last line gives
   (`python check_paper.py PAPER --quiet --job JOB`). Only the citations of the saved references are checked again (a
   few seconds each); the summary it prints replaces the first one, and you read that one.

The references you could not get stay on the list: tell the user in the report that saving them in `library/` and
running the same command again would check those citations, and list the ones in CHECK you could not judge as
`cannot_check`, with their links. Every later run, on any paper, reads what is in `library/`.

## Where things are

Everything the tool used is in the job directory, as files you can read or search with your own tools:

| What | Where |
|---|---|
| The paper itself; its text as extracted | `JOB/input.json`: `source_pdf` (a path, URL or identifier), `body` |
| The paper's reference list, as parsed; as printed | `JOB/input.json`: `refs`; `references_raw` |
| A reference's abstract, or the web page it links to | `JOB/refs/NNN.json`: `abstract` (`content_type` says which), `title`, `doi`, `url` |
| A reference's full text | `JOB/fulltext/NNN.json`: `text` when `status` is `found`; `pmc_url` when it is free to read at PMC but has no copy the tool may fetch; `links` for free copies at other pages (publisher pages the tool does not request) |
| One citation as the model saw it | `JOB/citations/MMM_refNNN.json`: `claim`, `retrieved` (the passages), `flag_score`, `kev` (the answers) |

NNN is the reference number, MMM the citation number minus 1, both zero-padded to 3 digits.

## Read, in three steps of rising cost

Read literally. This is clinical and scientific writing, which is meant to be precise, not figurative or loose: take
each word of the claim at its plain meaning and check it against the source, including numbers, frequencies,
populations, comparators and direction. A claim that is close in spirit but differs in one of these is not supported.

1. **Scan the lines** (about 120 tokens each: the whole claim and closest passage; 10 per page, the next with
   `python report.py JOB --compact --from 11`). Mark a citation fine only when the claim and the passage plainly match
   (same finding, same figure, same direction). Do not open anything for those, but record them (see Record).
2. **Open the unclear ones**: `python report.py JOB --citation N` (about 900 tokens: the abstract, every passage
   the model saw, and the other references the same sentence cites, with their closest passages). Then:
   - **Passages lack the support.** They are 10 of the paper's hundreds of sentences: search the full text before
     flagging something they lack.
   - **Group citations.** A claim one reference does not hold may be another's in the same group: check the listed
     partners before flagging. "[7] (with 2 others)" in the ref column means the reference is cited in one marker
     with others ("[5-7]"). If it supports the claim, say so, but add that the sentence does not show which
     reference supports which part: that is a minor citation-form problem (Citation-Integrity's ETIQUETTE), less
     serious than a figure or finding that is wrong.
     A sentence is listed once: lines starting `same sentence:` under it are its other references in CHECK
     (citation | ref | score | closest passage), each still judged and recorded on its own.
   - **Garbled claim.** If the claim reads broken (two halves of different sentences, a start or end missing),
     extraction cut or joined it across a page, panel or figure: read the paper around it, judge the real sentence
     and say in `note` that the claim was garbled.
   - **Not a citation.** A footnote or table marker, "FSS[2] = Fatigue Severity Scale", gets the verdict
     `not_a_citation`.
3. **Use your own tools whenever the job's text leaves a citation unclear**: search the files above, read the paper,
   fetch the cited paper, or say that it cannot be checked. The token cap bounds the cost. Never clear a citation
   without a passage you can quote.

## When to stop: `k` and a token cap

Read in rank order. **Stop after `k` citations in a row come out fine** (default `k = 8`; the user may set it, e.g.
"k=5" for a quick pass, "k=12" for a careful one) or when the token cap is reached (default 60k). On the labelled
citations, with a perfect judge, k=5 reads about 50% of the list and finds 70% of the bad ones, k=8 reads 72% and
finds 87%, k=12 reads 90% and finds 97%. Read CHECK only; NO PROBLEM FOUND (below the cut) is opened only for
follow-ups (next section). State the `k` you used in the report.

Counting the run:
- **Fine** (+1): supported, or partial without a flag: a hedged background citation, or one member of a group
  citation whose claim another reference in the group carries.
- **Flagged** (back to 0): anything you would point a reader to, however minor.
- **Cannot check** or **not a citation** (no change): it neither clears nor accuses anything.

## What you find overrides the ranking

The score cannot know a paper's habits; you can. After you flag a citation, read next, ahead of the rank order:

1. **The same reference's other citations**: the `also cites [N]` line under the reference's first CHECK line lists
   them (in CHECK, below the cut, not checked); `python report.py JOB --lines --ref N` gives each in full.
2. **Citations of the same kind**, when you can name the kind (a figure that differs from the source, a review cited for
   a primary finding, a direction reversed, a claim stronger than the source). Scan every citation for it, NO PROBLEM
   FOUND included:
   `python report.py JOB --lines`, open the likely ones. Record the kind in `note`.

A paper where you have found problems is more likely to have more: weigh a borderline citation in it toward flagging,
and be slower to stop than the clean-paper default. This is the dynamic prior in words; its measured gain with perfect
labels was about 2-3 points of the bad found at equal reading, and it is not yet tuned.

Follow-up reads count toward the stop rule like any other, but cap them at 20 per finding so one pattern cannot use
the whole budget. If the follow-ups find nothing, go back to the rank order.

## Record and report

For each citation you read, whether you opened it or cleared it from the scan, append one line to
`JOB/agent_verdicts.jsonl` (for a scan-cleared one the `quote` is the passage on its line). The report does not list
fine citations; the file keeps them, so the share of citations with a problem can be counted from it:
`{"citation": N, "verdict": "supported|partial|unsupported|cannot_check|not_a_citation", "flag": true|false, "quote": "<verbatim passage>", "note": "<why, and the kind of problem>", "why_read": "rank|same_ref|same_kind"}`
`flag` is what the stop rule counted: true for a flagged citation (always for `unsupported`), false otherwise.
Add `"pipeline_issue"` when the tool itself went wrong on this citation, else leave it out: `wrong_document` (the
fetched text is another paper or a page), `garbled_claim` (extraction cut or joined the sentence), `not_a_citation`,
`missed_full_text` (you found text the tool did not), `bad_reference_entry` (the paper's reference list entry is
broken), or `other` with a word in `note`. These are counted across papers to decide what to fix in the tool, so
tell the paper's errors from the tool's: a reference on another topic is the paper's error when the fetched record is
the reference the paper prints (`references_raw`), and `wrong_document` only when they differ.
The `quote` must appear in the text you read: the fetched text, or a copy you fetched yourself (say where in `note`).
`note` goes into the report as it is: one or two plain sentences a reader understands without the jsonl.
Write the lines in the order you read, so the stop rule and the follow-ups can be compared with a fixed cut later.
These lines are labels for real papers, the data for tuning the ranking.

Then write the report and give the user its text:

```
python report.py JOB --agent-report "<the verdict in one or two plain sentences>" [--k K]
```

The verdict says whether the citations are in good shape and names the worst problem found. The command builds
`JOB/agent_report.md` around it from the jsonl and the job: what was read and why reading stopped, the flagged
citations with their quotes, the partly supported ones, the not-citations, what could not be checked (your
`cannot_check` lines and the tool's NOT CHECKED, by reference) and what was left unread. Pass the `k` you used.

## Do not

- Read `report.md` whole; it is the long form.
- Treat NOT CHECKED citations as fine. They had no usable text.
- Flag a citation as wrong on the score alone.
