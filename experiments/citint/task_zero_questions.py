"""ROADMAP item 0, registered before anything runs (2026-11-06; revised after an Opus 5.5 review the same day; for Mikko to edit).
20 candidate questions for d3-mini: 17 read the reference text, 3 read the claim alone.

What the earlier sweep left open (`category_baseline.py` on the pipeline's stored answers, `sweep_by_label.py` on the sweep's own
inputs `data_r1.json`; d3-mini `overstates` alone, AUC against the accurate citations):
                      pipeline inputs (2,203)   sweep inputs, train (1,898)
  CONTRADICT          0.71                      0.75
  NOT_SUBSTANTIATE    0.78                      0.79
  OVERSIMPLIFY        0.66                      0.67
  MISQUOTE            0.66                      0.63   (n=19: descriptive only)
  IRRELEVANT          0.91                      0.90
  ETIQUETTE           0.82                      0.82
Of the 81 bad citations that pass at read_cut (pipeline inputs): 17 OVERSIMPLIFY, 15 CONTRADICT, 17 NOT_SUBSTANTIATE, 22 ETIQUETTE,
5 MISQUOTE, 5 IRRELEVANT. About a third of the passed ones are label noise or garbled claims (error read, 2026-11-04). Earlier
conflict-type answers (s_sup level 0, contra, c_rel 'conflict') beat `overstates` on CONTRADICT and MISQUOTE alone; nothing swept
separates OVERSIMPLIFY (best 0.68). `q_cause` was written for the earlier sweep and never ran.

Group A is aimed at OVERSIMPLIFY, B at detail mismatch, C and D are single probes, E is claim-only. Dropped after review (and why):
a_pop (a_cond and a_extrap cover it), b_alldet (inverse of b_missing, a list-wide "every" is what a 4B model does worst),
c_topiconly (s_sup level 2 / c_rel 'topic'), c_other (the model sees no other study), d_strict (persona framing failed as q_rev;
it moves the threshold, not the ranking), d_first (ov_rev tested the order), e_number / e_compare / e_general (repeat c_spec / c_gen).
Not a question: a publication-type lookup (PubMed publication type, else Crossref type) for "is this reference a review"; it costs
no GPU read and would tell b_bg's accurate-but-background cases apart. Noted for ROADMAP, not built here.

Used from the 2026-11-04/05 error read (docs/history/error_read_20261104.md; 81 bad citations the shipped cut passes). Of the 81:
26 "model wrong, catchable" (14 direction or hedging flipped, 5 number or relation mismatch, 7 specifics absent but topic close), 21
ETIQUETTE, 13 garbled or multi-citation claim, 10 look mislabeled, 5 annotated span longer than our claim, 4 hair-splitting, 2 methods
convention. The catchable 26 are 3% of the 810 bad citations, so even a perfect question there moves the curve a few points of reads,
not AUC; the read itself says no single question reaches all three patterns. How the questions map: direction or hedging flipped ->
b_dir, a_hedge, q_cause, a_mag; number or relation mismatch -> b_num, b_name, g6_outcome; specifics absent -> b_missing, c_method,
g1_link; garbled -> g4_garbled (routing). The scorer (task_zero_score.py) therefore also reports, per question, how many of the 81
answer above the 90th percentile of the accurate citations' answers, by bucket, next to `overstates` at its own 90th percentile.
The 2026-11-05 agent-judge bench (13 labelled citations) is too small to add anything.

Sequential reads (Mikko, ROADMAP item 0): each question can also run as <question>+hint, its text starting with the stored
`overstates` probability ("An earlier read of this same sentence and reference text put the chance that the sentence overstates at
0.74."). The plain run of the same question is its control, because the model may only echo the number; `overstates+hint` shows
how much echoing there is (0.98 correlated with `overstates` on the first 200). First queue: b_dir, q_cause, a_cond, b_missing,
a_hedge, each plain and +hint. Not built: the cascade form (second read only near the cut), which can be scored offline from these
answers once a hint gain shows.

Fields: g = group, t = the label(s) aimed at, d = 'bad' if P(yes) should be high for a bad citation, 'fine' if low (a bad citation
should answer NO). input: 'full' = claim + reference text (the same STATE as `overstates`), 'claim' = claim alone.
All noul (yes/no). {ref} is filled as in verdict.NOUL. A question's text is changed only between batches, never inside one.
`use` says how a question is judged when it is not a plain score: 'route' = sends citations to NOT CHECKED, never enters the fit.

Protocol (not run yet; each point is fixed now so the result cannot choose it):
  data    jobs/loop_20261101/data_r1.json: 2,157 train + dev citations, d3-mini base answers in ans_mini_r1.json (session 1's inputs, as
          the earlier sweeps; a paired comparison, so deltas hold). Test never read.
  split   cited papers sorted by id and shuffled with seed 20261106; half 1 = first half, half 2 = second. Questions are picked on half 1
          only. Pick rule: among questions whose paired AUC gain when ADDED to `overstates` (ridge, out of fold by cited paper within
          the half) has a 95% interval above 0, or whose reads-at-10% change is below 0 with its interval, the best five. Those five,
          alone, and the final fit are confirmed on half 2, once. Everything else is reported as descriptive, not as a finding.
  control a 120-citation `ov_ctl` (`overstates` asked again) in every batch, to catch drift across sessions and the chance level.
  judge   both primary candidates, reported together (ROADMAP: primary measure still open): paired AUC and reads at 10% of bad passed
          (noise floor 0.002 AUC); the three splits `reads.py` prints (factual errors, citation form, group size). Per label is
          descriptive only; MISQUOTE and CONTRADICT are pooled into the factual-error split where a number is quoted. Among the
          citations `overstates` passes: report the accurate ones passed at the same cut alongside, and the `ov_ctl` control as the
          chance level. Rare-trigger questions (a_sig, a_extrap, a_quant, b_name, c_method) cannot move AUC: judge them by the share
          of bad citations among answers with P(yes) > 0.5, with the counts. Report full-text and abstract-only citations separately
          for b_missing and b_bg (they measure how much text there is).
  fit     last, together: ridge logistic regression on `overstates` plus the picked questions, feature choice inside the folds. The
          claim-only questions enter only as interactions: e_causal x q_cause, g3_selfhedge x `overstates` x the A questions.
          An extra question is an extra full read (doubling scoring time per question added): say so next to any gain. A question
          text that joins the pair needs its own cuts and a refit. Adoption is Mikko's call on the evidence, as in "How sessions run". A reference point, not a rule
          (Claude's suggestion, 2026-11-06): on half 2 a paired AUC gain of at least 0.01 with its interval above zero, or reads at 10%
          down by at least 2 points with its interval below zero; below that, an extra read is hard to justify.
  order   b_dir, q_cause, a_cond, b_missing first (the error read backs them), then the rest of A and B, then C, D, E.
  budget  one `full` question is about 2,157 x 0.16 s = 5.8 min on d3-mini (measured 2026-11-06, 4 slots); 17 of them is about 1 h 40 min,
          the 3 claim-only a few minutes, controls a minute each batch. One GPU job at a time, batches of 5-6.
  big     the 27B (d3 27B Q3_K_S, level with d3-mini on `overstates`, 0.99 s per citation, 36 min per question over 2,157) gets
          only a question that wins on half 2, and only if it adds on d3-mini.
"""

Q = lambda text, **kw: dict(input=kw.pop("input", "full"), q=dict(type="noul", instructions=text), **kw)

QUESTIONS = {
    # --- A. What makes a citation OVERSIMPLIFY (and NOT_SUBSTANTIATE) ---
    "a_hedge": Q("Does the sentence state as certain something that the reference text says only may, might or could be true?", g="A", t="OVERSIMPLIFY", d="bad"),
    "a_cond": Q("Does the sentence leave out a condition, subgroup or setting that the reference text says the finding is limited to?", g="A", t="OVERSIMPLIFY", d="bad"),
    "a_quant": Q("Does the sentence say all, always, never or most where the reference text reports only some cases or a smaller share?", g="A", t="OVERSIMPLIFY", d="bad"),
    "q_cause": Q("Does the sentence state as an established fact or cause something the reference text reports only as an association, a suggestion, a model or a hypothesis?", g="A", t="OVERSIMPLIFY", d="bad"),
    "a_mag": Q("Does the sentence describe an effect as larger or stronger than the reference text does?", g="A", t="OVERSIMPLIFY", d="bad"),
    "a_sig": Q("Does the sentence report an effect or difference that the reference text says was not statistically significant?", g="A", t="OVERSIMPLIFY, MISQUOTE", d="bad"),
    "a_extrap": Q("Does the sentence state for humans or patients a finding that the reference text obtained only in cells, animals or computer models?", g="A", t="OVERSIMPLIFY", d="bad"),
    "g1_link": Q("Does the sentence connect two findings, as cause, explanation or comparison, that the reference text reports without connecting them?", g="A", t="OVERSIMPLIFY, NOT_SUBSTANTIATE", d="bad"),
    "g2_limit": Q("Does the reference text name a limitation, an exception or a contrary result that bears on the point the sentence makes?", g="A", t="OVERSIMPLIFY", d="bad"),
    "g6_outcome": Q("Does the sentence report a result for a different outcome or measure than the one the reference text reports (for example incidence instead of risk, or mortality instead of length of stay)?", g="A", t="MISQUOTE, OVERSIMPLIFY", d="bad"),
    # --- B. Detail mismatch: MISQUOTE, CONTRADICT, NOT_SUBSTANTIATE ---
    "b_num": Q("Does the reference text give a different value for a number or percentage that the sentence states?", g="B", t="MISQUOTE", d="bad"),
    "b_dir": Q("Does the sentence describe the direction of an effect (increase or decrease, higher or lower, positive or negative) opposite to the reference text?", g="B", t="CONTRADICT", d="bad"),
    "b_name": Q("Does the sentence name a different gene, protein, drug, species or patient group than the reference text names for the same finding?", g="B", t="MISQUOTE", d="bad"),
    "b_bg": Q("Does the reference text present the cited finding only as earlier work by others, not as its own result?", g="B", t="NOT_SUBSTANTIATE", d="bad"),
    "b_missing": Q("Is there a specific detail in the sentence (a number, name, group, time or place) that the reference text does not mention at all?", g="B", t="NOT_SUBSTANTIATE, MISQUOTE", d="bad"),
    # --- C, D. Single probes ---
    "c_method": Q("Does the sentence report a result while the reference text describes only a method, a protocol or a dataset?", g="C", t="NOT_SUBSTANTIATE", d="bad"),
    "d_lenient": Q("Allowing for paraphrase, rounding and summary, does the reference text support what the sentence cites it for?", g="D", t="false flags on accurate", d="fine"),
    # --- E. Claim-only (cheap) ---
    "e_causal": Q("Does the sentence make a causal claim (something causes, leads to or results in something else)?", g="E", t="gate for q_cause", d="bad", input="claim"),
    "g3_selfhedge": Q("Does the sentence itself hedge its point (may, might, suggests, has been proposed)?", g="E", t="false OVERSIMPLIFY flags", d="fine", input="claim"),
    "g4_garbled": Q("Is this sentence cut off, garbled or joined from pieces of different sentences?", g="E", t="garbled claims (13 of the 81 passed)", d="bad", input="claim", use="route"),
}

assert len(QUESTIONS) == 20 and all(v["d"] in ("bad", "fine") for v in QUESTIONS.values())

if __name__ == "__main__":
    full = [k for k, v in QUESTIONS.items() if v["input"] != "claim"]
    print(len(QUESTIONS), "questions;", len(full), "read the reference text (~5.8 min each on d3-mini),", len(QUESTIONS) - len(full), "claim-only")
    for k, v in QUESTIONS.items():
        print("%-13s %s %-30s %-5s %s" % (k, v["g"], v["t"][:30], v["d"], v["q"]["instructions"][:80]))
