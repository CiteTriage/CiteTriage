"""Other questions in place of `overstates`, on today's inputs (Mikko, 2026-12-17: the paper's Results needs the
question comparison on the pipeline its other numbers come from). The 2,225 labelled train + dev citations of
jobs/e2e_20261110, d3-mini, the shipped prompt with only the question text changed (`ov_rev` also swaps the input's
order). The questions are the yes/no ones of the two earlier sweeps: experiments/loop/session2/questions.py (run in
place on session 1's inputs, train only) and experiments/citint/task_zero_questions.py (run beside `overstates` on
the same old inputs). The 11 rewordings already ran on these inputs (jobs/session_20261119/prompt/scores.json).

    python experiments/citint/question_rerun.py run      # answers to jobs/question_rerun_20261217/answers.json
    python experiments/citint/question_rerun.py report   # AUC in place of `overstates`, paired, by cited paper
    python experiments/citint/question_rerun.py rewordings   # the 2026-11-19 prompt changes, from their stored answers

`run` first asks `overstates` again (control: must reproduce the stored answers), saves after every question and
resumes. A question meant to be answered no for a bad citation (d = "fine") is scored as 1 - P(yes).
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/citint"), str(ROOT / "experiments/loop/session2")]
import model_server as ms   # noqa: E402
import reads as R   # noqa: E402
import verdict   # noqa: E402
import verify_citations as vc   # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
JOB = R.job_dir("e2e_20261110")
OUT = R.job_dir("question_rerun_20261217")
TIMEOUT_S = 15 * 60   # one question over 2,225 citations takes about 6 min; past this the run stops


def questions():
    """name -> (instructions, state key or None, direction); session 2's in-place set first."""
    import questions as s2
    import task_zero_questions as tz
    out = {"overstates": (verdict.QUESTIONS["overstates"], None, "bad")}
    for name in ("os_crit", "ov_rev", "ov_near", "q_rev", "q_part", "q_conf", "contra", "part_s"):
        spec = {**s2.B1, **s2.B2}[name]
        out[name] = (spec["q"]["instructions"], spec.get("state"), "fine" if name == "part_s" else "bad")
    for name, spec in tz.QUESTIONS.items():
        if spec["input"] == "full" and name not in out and "hint" not in name:
            out[name] = (spec["q"]["instructions"], None, spec.get("d", "bad"))
    return out


def item(r):
    """The model input exactly as the job's scoring built it (same as jobs/session_20261119/prompt_variants.item)."""
    v = r["v"]; n = v["ref_number"]
    ref = json.loads((JOB / r["pmcid"] / "refs" / ("%03d.json" % n)).read_text(encoding="utf-8"))
    ftp = JOB / r["pmcid"] / "fulltext" / ("%03d.json" % n)
    ft = json.loads(ftp.read_text(encoding="utf-8")) if ftp.exists() else {}
    abstract = vc._unescape(ref.get("abstract")) or ""
    text = vc._unescape(ft.get("text") if ft.get("status") == "found" else None)
    text = text if text and len(text) >= vc.FULLTEXT_MIN_CHARS else None
    got = verdict.retrieve(v["kev_claim"], abstract, text) if text else []
    return {"ref_number": 1, "claim": v["kev_claim"], "entry": v.get("kev_entry"),
            "abstract": verdict.reference_text(abstract, got)}


def ask(it, instructions, state):
    """verdict.ask_model's one call, with another question (and, for `rev`, the reference text before the sentence)."""
    import questions as s2
    f = dict(ref=it["ref_number"], claim=it["claim"], abstract=it["abstract"])
    template = s2.STATES[state] if state else verdict.STATE
    if it.get("entry"):
        head, tail = template.split("REFERENCE TEXT", 1)
        template = head + verdict.ENTRY + "REFERENCE TEXT" + tail
        f["entry"] = it["entry"]
    body = {"state": template.format(**f), "questions": {"q": {"type": "noul", "instructions": instructions.format(**f)}}}
    return verdict._post(verdict.MODEL_URL, body)["q"]["noul"]


def rows():
    return R.load(JOB, "")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "answers.json"
    answers = json.load(open(path)) if path.exists() else {}
    rs = rows()
    print("%d citations" % len(rs), flush=True)
    if not ms.server_running(verdict.MODEL_URL):
        b, m = ms.server_paths()
        ms.llamacpp_start(verdict.MODEL_URL, b, m, verdict.SERVER_ARGS, OUT / "server.log")
    with ThreadPoolExecutor(8) as ex:
        items = list(ex.map(item, rs))
    for name, (instructions, state, _) in questions().items():
        if name in answers:
            continue
        t = time.time()
        ex = ThreadPoolExecutor(4)
        futures = [ex.submit(ask, it, instructions, state) for it in items]
        try:
            got = [f.result(timeout=max(1, TIMEOUT_S - (time.time() - t))) for f in futures]
        except Exception:
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit("%s: stopped after %.0f s (timeout or server error)" % (name, time.time() - t))
        ex.shutdown()
        answers[name] = got
        json.dump(answers, open(path, "w"))
        print("%-12s %4.0f s" % (name, time.time() - t), flush=True)
        if name == "overstates":
            stored = np.array([r["v"]["kev"]["overstates"] for r in rs]); y = np.array([r["y"] for r in rs])
            moved = (np.abs(np.array(got) - stored) > 0.001).sum()
            change = R.auc(np.array(got), y) - R.auc(stored, y)
            print("control: %d of %d answers moved over 0.001, AUC change %+.4f" % (moved, len(rs), change), flush=True)
            if moved > 0.01 * len(rs) or abs(change) > 0.001:   # 2026-12-17: 2 moved (0.017), AUC +0.0000
                sys.exit("control failed: inputs or server differ from the job's")
    print("done", flush=True)


def boot_ci(f, grp, n=2000, seed=1):
    uniq = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in uniq}; rng = np.random.RandomState(seed)
    return np.percentile([f(np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(n)], [2.5, 97.5])


def report():
    answers = json.load(open(OUT / "answers.json"))
    rs = rows(); y = np.array([r["y"] for r in rs]); grp = np.array([r["paper"] for r in rs])
    qs = questions()
    base = np.array(answers["overstates"])
    print("%d citations, %d cited papers, %d inaccurate" % (len(y), len(np.unique(grp)), y.sum()))
    print("%-12s %-5s %7s %26s %6s  %s" % ("question", "dir", "AUC", "in place of overstates", "r", "text"))
    out = {}
    for name, raw in answers.items():
        raw = np.array(raw)
        s = 1 - raw if qs[name][2] == "fine" else raw
        a = R.auc(s, y)
        lo, hi = boot_ci(lambda b: R.auc(s[b], y[b]) - R.auc(base[b], y[b]), grp)
        out[name] = dict(auc=a, diff=a - R.auc(base, y), lo=lo, hi=hi, r=float(np.corrcoef(raw, base)[0, 1]))
        print("%-12s %-5s %.4f %+.4f (%+.4f to %+.4f) %+.2f  %s" % (name, qs[name][2], a, a - R.auc(base, y), lo, hi,
                                                                    out[name]["r"], qs[name][0][:70]))
    json.dump(out, open(OUT / "report.json", "w"), indent=1)


def rewordings():
    """The prompt changes of 2026-11-19 (prompt_variants.py, run by prompt_full.py) on the same 2,225 citations, from
    their stored answers: AUC against the chosen prompt (V0), paired, by cited paper. Rewordings of the prompt are V, S, T
    and C; R, H, H2 and G change the passages, A hides them. The paper's "at most 0.003" is the best rewording."""
    scores = json.load(open(R.job_dir("session_20261119") / "prompt" / "scores.json"))
    rs = rows(); y = np.array([r["y"] for r in rs]); grp = np.array([r["paper"] for r in rs])
    base = np.array(scores["V0 as now"])
    stored = np.array([r["v"]["kev"]["overstates"] for r in rs])
    print("V0 against the job's stored answers: largest difference %.4f" % np.abs(base - stored).max())
    best = None
    for name, raw in scores.items():
        raw = np.array(raw)
        s = 1 - raw if "(1 - P)" in name else raw
        lo, hi = boot_ci(lambda b: R.auc(s[b], y[b]) - R.auc(base[b], y[b]), grp)
        diff = R.auc(s, y) - R.auc(base, y)
        print("%-45s %.4f %+.4f (%+.4f to %+.4f)" % (name, R.auc(s, y), diff, lo, hi))
        if name[0] in "VSTC" and name != "V0 as now" and (best is None or diff > best[1]):
            best = (name, diff)
    print("best rewording: %s, %+.4f" % best)


if __name__ == "__main__":
    {"run": run, "report": report, "rewordings": rewordings}[sys.argv[1]]()
