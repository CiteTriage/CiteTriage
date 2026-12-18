"""The questions swept. name: spec. input: full (claim + reference text, one read), claim (claim alone, cheap).
state: None = verdict.STATE as used by the weights, or a key of STATES."""
STATES = {
 "rev": ('TASK: check whether a cited reference supports the sentence that cites it.\n\n'
         'REFERENCE TEXT (abstract or retrieved page for reference {ref}):\n{abstract}\n\n'
         'CITING SENTENCE (the reference under review is number {ref}; ignore the other citation markers):\n"{claim}"'),
}
OV = "Does the sentence claim something stronger, broader or more specific than what the reference text shows?"
B1 = {
 "ov_ctl": dict(input="full", q=dict(type="noul", instructions=OV), limit=120),
 "os_crit": dict(input="full", q=dict(type="noul", instructions=OV, criteria={
     "false": "No: the sentence says no more than the reference text shows",
     "true": "Yes: the sentence goes beyond what the reference text shows"})),
 "c_rel": dict(input="full", q=dict(type="choice", instructions="How does the reference text relate to what the sentence cites reference {ref} for?", criteria={
     "states": "The text states it, in the same or other words",
     "implies": "The text does not say it outright but it follows from what the text reports",
     "part": "The text supports only part of it, or a weaker version; the sentence is stronger, broader or leaves out a condition",
     "topic": "The text is on the same topic but does not contain it",
     "conflict": "The text says something different: another direction, number, population or conclusion",
     "unrelated": "The text is about something else"})),
 "c_lab": dict(input="full", q=dict(type="choice", instructions="A reviewer compares the sentence with the reference text. Which finding fits best for what the sentence cites reference {ref} for?", criteria={
     "accurate": "Accurate: the reference supports it, with at most small differences of wording",
     "contradict": "Contradicts: the reference says the opposite or something incompatible",
     "not_substantiate": "Not substantiated: the reference has related content but does not back this",
     "irrelevant": "Irrelevant: the reference has nothing to do with this",
     "oversimplify": "Oversimplified: the sentence drops conditions or nuance, or generalises too far",
     "misquote": "Misquoted: the sentence gets a figure, name or detail of the reference wrong",
     "indirect": "Indirect: the reference only repeats this from another source"})),
 "s_sup": dict(input="full", q=dict(type="score", instructions="How well does the reference text support what the sentence cites reference {ref} for?", criteria=[
     "It conflicts with the sentence", "It is about something else", "Same topic, but it does not contain what is cited",
     "It supports part of what is cited", "It supports all of what is cited"])),
 "ov_near": dict(input="full", q=dict(type="noul", instructions='Sentence under review: "{claim}"\n' + OV)),
 "ov_rev": dict(input="full", state="rev", q=dict(type="noul", instructions=OV)),
 "q_rev": dict(input="full", q=dict(type="noul", instructions="A careful reviewer checks this citation against the reference text. Would the reviewer mark the citation as inaccurate?")),
 "q_conf": dict(input="full", q=dict(type="noul", instructions="Does the reference text report something that differs from the sentence: another direction of effect, another number, another population, or another conclusion?")),
 "q_part": dict(input="full", q=dict(type="noul", instructions="Is any part of what the sentence cites reference {ref} for missing from the reference text?")),
 "q_cause": dict(input="full", q=dict(type="noul", instructions="Does the sentence state as an established fact or cause something the reference text reports only as an association, a suggestion, a model or a hypothesis?")),
 "c_vague": dict(input="claim", q=dict(type="noul", instructions="Does the sentence only say that something agrees with reference {ref}, without saying what the reference found?")),
 "c_spec": dict(input="claim", q=dict(type="noul", instructions="Does the sentence state a specific result attributed to reference {ref}, such as a number, a direction of effect or a named mechanism?")),
 "c_gen": dict(input="claim", q=dict(type="noul", instructions="Is the sentence common background knowledge in its field, which would not need a specific reference?")),
 "c_own": dict(input="claim", q=dict(type="noul", instructions="Is the sentence about the citing authors' own work rather than about what reference {ref} reports?")),
}
ORDER1 = ["ov_ctl", "c_vague", "c_spec", "c_gen", "c_own", "c_rel", "c_lab", "s_sup", "os_crit", "ov_rev", "ov_near", "q_rev", "q_part", "q_conf"]
B2 = {
 "ov_title": dict(input="full", text="title", q=dict(type="noul", instructions=OV)),
 "ov_json": dict(input="full", state="json", q=dict(type="noul", instructions=OV)),
 "ov_abs": dict(input="full", text="abstract", q=dict(type="noul", instructions=OV)),
 "ov_ret": dict(input="full", text="retrieved", q=dict(type="noul", instructions=OV)),
 "contra": dict(input="full", q=dict(type="noul", instructions="Does the reference text state the opposite of what the sentence cites it for, or findings that conflict with it?")),
 "part_s": dict(input="full", q=dict(type="noul", instructions="Does the reference text support at least one part of what the sentence cites it for?")),
 "q_cause": B1["q_cause"],
}
B3 = {k: B1[k] for k in ("ov_ctl", "s_sup", "ov_rev", "c_rel", "os_crit")} | {k: B2[k] for k in ("contra", "part_s")}
B4 = {k: B1[k] for k in ("ov_near", "q_rev", "q_part", "q_conf")}
BATCHES = {"b1": {k: B1[k] for k in ORDER1}, "b2": B2, "b3": B3, "b4": B4}
