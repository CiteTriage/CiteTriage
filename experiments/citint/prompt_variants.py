"""Prompt variants for the authors' own result in the claim, on d3-mini (shipped pair). `python prompt_variants.py LOG [KEY ...]`

Kept as run on 2026-11-19 (copied here from jobs/session_20261119/ on 2026-12-18; only the paths changed). It was
written against the code of that day: verdict.NOUL, KEV_URL, KEV_SERVER_ARGS and kev_ask are today's
verdict.QUESTIONS, MODEL_URL, SERVER_ARGS and ask_model, and vc.llamacpp_start is model_server.llamacpp_start, so it
does not run on today's code as it is. Its answers are jobs/session_20261119/prompt/scores.json (paper/data/ in the
public repository); `python experiments/citint/question_rerun.py rewordings` reports them on today's code.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/citint"))
import verify_citations as vc, verdict, reads as R
DATA = ROOT / "jobs/session_20261119"   # citing_meta.json, citing_years.json, dense/: inputs of that session
sys.stdout.reconfigure(encoding="utf-8")
JOB = ROOT / "jobs/e2e_20261110"
Q0, S0 = verdict.NOUL["overstates"], verdict.STATE
VARIANTS = {
    "V0 as now": (S0, Q0),
    "V1 task: what it cites it for": (S0.replace("supports the sentence that cites it.", "supports what the sentence cites it for."), Q0),
    "V2 header: ignore own work": (S0.replace("ignore the other citation markers)", "ignore the other citation markers and any part that reports the citing authors' own work)"), Q0),
    "V3 question: attribute to ref": (S0, Q0.replace("Does the sentence claim something", "Does the sentence attribute to reference {ref} something")),
    "V4 question: own results need no support": (S0, Q0 + " Parts that report the citing authors' own results need no support."),
    "V5 inverted (1 - P)": (S0, "Does the sentence claim only what the reference text shows, nothing stronger, broader or more specific?"),
    "V6 plain support (1 - P)": (S0, "Does the reference text support the sentence?"),
    "V7 task: sentence may be shared": (S0.replace("supports the sentence that cites it.",
        "supports what the sentence cites it for. The sentence may also cite other works or report the citing authors' own "
        "results; those parts need no support from this reference."), Q0),
    "V8 year in sentence header": (S0.replace("CITING SENTENCE (the reference", "CITING SENTENCE (from a paper published in {year}; the reference"), Q0),
    "V9 year in task line": (S0.replace("supports the sentence that cites it.",
        "supports the sentence that cites it. The citing paper was published in {year}; judge the sentence as of then."), Q0),
    "R20 top 20 passages": (S0, Q0),
    "S1 own work, short": (S0, Q0 + " Parts about the citing authors' own work need no support."),
    "S2 own results": (S0, Q0 + " The citing authors' own results need no support."),
    "S3 ignore own work": (S0, Q0 + " Ignore what the citing authors report about their own work."),
    "T0 citing paper line": (S0.replace("CITING SENTENCE (", "@@CITING@@CITING SENTENCE ("), Q0),
    "H bm25+bge passages": (S0, Q0),
    "G gold evidence in passages": (S0, Q0),
    "H2 bm25+qwen passages": (S0, Q0),
    "A0 abstract only, as now": (S0, Q0),
    "A4 abstract only, V4": (S0, Q0 + " Parts that report the citing authors' own results need no support."),
    "A3 abstract only, S3": (S0, Q0 + " Ignore what the citing authors report about their own work."),
    "C1 V4 + year in task line": (S0.replace("supports the sentence that cites it.",
        "supports the sentence that cites it. The citing paper was published in {year}; judge the sentence as of then."),
        Q0 + " Parts that report the citing authors' own results need no support."),
}
SIBLINGS = ("V4 question: own results need no support", "S1 own work, short", "S2 own results", "S3 ignore own work")
META = json.load(open(DATA / "citing_meta.json", encoding="utf-8"))
YEARS = json.load(open(DATA / "citing_years.json"))
for name, (s, q) in VARIANTS.items():
    assert name.startswith(("V0", "R", "H", "A0", "G")) or (s, q) != (S0, Q0), name


PASSAGES = {}   # method -> {key: [sentences]}, from dense/passages_<method>.json


def item(r, k=verdict.K, method=None, abstract_only=False):
    v = r["v"]; n = v["ref_number"]
    ref = json.loads((JOB / r["pmcid"] / "refs" / ("%03d.json" % n)).read_text(encoding="utf-8"))
    ftp = JOB / r["pmcid"] / "fulltext" / ("%03d.json" % n)
    ft = json.loads(ftp.read_text(encoding="utf-8")) if ftp.exists() else {}
    abstract = vc._unescape(ref.get("abstract")) or ""
    text = vc._unescape(ft.get("text") if ft.get("status") == "found" else None)
    text = text if text and len(text) >= vc.FULLTEXT_MIN_CHARS else None
    got = verdict.retrieve(v["kev_claim"], abstract, text, k=k) if text else []
    if abstract_only:
        got = []
    if method and text and R.key(r) in PASSAGES.setdefault(method, json.load(open(DATA / "dense" / ("passages_%s.json" % method), encoding="utf-8"))):
        got = list(enumerate(PASSAGES[method][R.key(r)]))
    return {"ref_number": 1, "claim": v["kev_claim"], "entry": v.get("kev_entry"), "abstract": verdict.reference_text(abstract, got),
            "year": YEARS[r["pmcid"]], "ctitle": META[r["pmcid"]]["title"]}


def ask_year(it, state_tpl, q):
    """kev_ask's one call for the shipped pair (claim_only false), with {year} filled in the state."""
    f = dict(ref=it["ref_number"], claim=it["claim"], abstract=it["abstract"], year=it["year"])
    state = state_tpl.format(**f).replace("@@CITING@@", "CITING PAPER: %s (%d)" % (it["ctitle"], it["year"]) + chr(10) + chr(10))
    if it.get("entry"):
        head, tail = state.split("REFERENCE TEXT", 1)
        state = head + verdict.ENTRY.format(ref=f["ref"], entry=it["entry"]) + "REFERENCE TEXT" + tail
    a = verdict._post(verdict.KEV_URL, {"state": state, "questions": {"overstates": {"type": "noul", "instructions": q.format(**f)}}})
    return a["overstates"]["noul"]


def ask(it, variant):
    s, q = VARIANTS[variant]
    verdict.STATE, verdict.NOUL["overstates"] = s, q   # one variant at a time per process
    return verdict.kev_ask(it, verdict.KEV_URL)["overstates"]


if __name__ == "__main__":
    if not vc.server_running(verdict.KEV_URL):
        b, m = vc.server_paths(); vc.llamacpp_start(verdict.KEV_URL, b, m, verdict.KEV_SERVER_ARGS, Path(sys.argv[1]))
    rows = {R.key(x): x for x in R.load(JOB, "")}
    for key in sys.argv[2:]:
        r = rows[key]; it = item(r)
        print(key, r["label"], "stored %.3f" % r["v"]["flag_score"])
        for name in VARIANTS:
            print("   %-42s %.3f" % (name, ask(it, name)))
