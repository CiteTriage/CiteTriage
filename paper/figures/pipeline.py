"""Figure 1: the pipeline and how long each stage takes. Run: python paper/figures/pipeline.py

Top: the four stages, each with what it measured on the 10 papers of the speed run (experiments/loop/speed_paper.py,
2026-11-13, cold HTTP cache). Bottom: those 10 cold runs on one time axis, from the command to the report.
Over 40 runs (the 100-preprint run: PIPELINE_RUN=biorxiv PIPELINE_PHASES=jobs/speed_biorxiv_20261124/run100_20261201/paper_phases.json)
the bottom shows five runs at percentiles of the cold time and every run's cold total as a cumulative curve (no warm runs).

Times come from each job's run.log, whose lines are stamped to the second: fetching spans the first reference started
(run.log) to the last one done (fetch_trace.jsonl's stage events, when the job has one; else the last started), scoring the first to the last citation reported (reported in citation
order, so a slow early reference holds the later ones back). Extraction is timed in process before the run starts;
model-server start is from verify_summary.json. The rows are written to pipeline_data.csv, which the figure is drawn
from when jobs/ is not there.

PIPELINE_RUN=biorxiv draws it from the bioRxiv sample's run instead (experiments/biorxiv/speed.py, 2026-11-26:
jobs/speed_biorxiv_20261124/final1_20261126/paper_phases.json) and writes pipeline_biorxiv.{svg,png} and pipeline_biorxiv_data.csv
beside the others. That run kept one model server up for all papers (started once, server_start.json), so the grey
bars hold no server start; a note under the axis says what it adds. The scoring span (first to last citation
reported, as before) is split: solid where the model was busy, a thin line where it waited for fetches. Busy is the
union of [report time - check_s, report time] over the scored citations (check_s from citations/*.json; the 4 slots
may overlap). run.log stamps whole seconds and reports
many citations in one second (in order, after a slow reference), so the citations reported in one second are spread
evenly across it before the union; ending them all on the same whole second would count one check_s for a burst. Each
row also marks the paper's warm rerun (same command, HTTP cache filled). The axis is cut at XMAX: longer runs are drawn
to the cut with a break mark and their total printed.
"""
import os
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
plt.rcParams["svg.hashsalt"] = "citetriage"   # SVG ids and no date: the same file every run
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
RUN = os.environ.get("PIPELINE_RUN")
PHASES = ROOT / (os.environ.get("PIPELINE_PHASES") or   # PIPELINE_PHASES: another run's paper_phases.json (the 100, 2026-12-01)
                  ("jobs/speed_biorxiv_20261124/final1_20261126/paper_phases.json" if RUN else "jobs/speed/paper_phases_20261113.json"))
NAME = "pipeline_" + RUN if RUN else "pipeline"
CSV = OUT / (NAME + "_data.csv")

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
FETCH, SCORE, SETUP = "#2a78d6", "#eb6834", "#a3a29b"   # palette slots 1 and 2; neutral for setup
REFVERIFIER_S = 634      # RefVerifier's reported median per manuscript (its own manuscripts)
PER_CITATION_S = 0.18    # d3-mini, ROCm, one read at a time, the mean over the 2,225 labelled citations (jobs/e2e_20261110/timing/mini.txt, 2026-11-29; Figure 2)


def sec(hms):
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


def busy_segments(job, t0):
    """Union of [report - check_s, report] over the scored citations, seconds from t0; and the sum of check_s."""
    reported = {}
    for line in open(job / "run.log", encoding="utf-8"):
        for m in re.finditer(r"\[(\d\d:\d\d:\d\d)\] \[(\d+)/\d+\]", line):
            reported[int(m.group(2)) - 1] = sec(m.group(1)) - t0
    check = {}
    for p in glob.glob(str(job / "citations/*.json")):
        c = json.load(open(p, encoding="utf-8"))
        if c.get("timing", {}).get("check_s") is not None:
            check[c["citation_index"]] = c["timing"]["check_s"]
    by_sec = {}
    for i in sorted(reported):
        by_sec.setdefault(reported[i], []).append(i)
    iv = []
    for t, idx in by_sec.items():
        for k, i in enumerate(idx):
            if i in check:
                at = t + (k + 0.5) / len(idx)
                iv.append((at - check[i], at))
    segs = []
    for a, b in sorted(iv):
        if segs and a <= segs[-1][1]:
            segs[-1][1] = max(segs[-1][1], b)
        else:
            segs.append([a, b])
    return segs, sum(check.values())


def rows_from_jobs():
    rows = []
    for r in json.load(open(PHASES)).values():
        c = r["cold"]
        job = ROOT / "jobs" / c["job"]
        jn = Path(c["job"]).name
        t0 = sec(":".join([jn[13:15], jn[15:17], jn[17:19]]))
        fetch, score = [], []
        for line in open(job / "run.log", encoding="utf-8"):
            for m in re.finditer(r"\[(\d\d:\d\d:\d\d)\]\s+(\[fetch\]|\[fulltext\]|\[\d+/\d+\])", line):
                (score if m.group(2)[1].isdigit() else fetch).append(sec(m.group(1)) - t0)
        status = [json.load(open(p, encoding="utf-8")).get("status") for p in glob.glob(str(job / "refs/*.json"))]
        fetch_done = max(fetch)             # run.log stamps a reference when it starts; the trace says when it ended
        if (job / "fetch_trace.jsonl").exists():
            st = [e for e in map(json.loads, open(job / "fetch_trace.jsonl", encoding="utf-8")) if e["kind"] == "stage"]
            if st:
                fetch_done = max(fetch_done, min(fetch) + max(e["t"] + e["s"] for e in st) - min(e["t"] for e in st))
        rows.append(dict(citations=c["citations"], refs=len(status), found=status.count("found"), full_text=c["full_text"],
                         extract_s=r["extract_s"], server_s=c["server_start_s"], fetch_start=min(fetch),
                         fetch_end=round(fetch_done, 2), score_start=min(score), score_end=max(score), wall_s=c["total_wall_s"],
                         process_s=c["process_wall_s"]))
        if RUN:
            segs, check_sum = busy_segments(job, t0)
            span = max(segs[-1][1], max(score)) - min(segs[0][0], min(score))
            rows[-1].update(busy_s=round(sum(b - a for a, b in segs), 2), span_s=round(span, 2),
                            check_sum_s=round(check_sum, 1),
                            warm_s=round(r["warm"]["extract_s"] + r["warm"]["process_wall_s"], 1),
                            busy=";".join(f"{a:.2f}-{b:.2f}" for a, b in segs))
    rows.sort(key=lambda x: x["citations"])
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def rows_from_csv():
    with open(CSV) as f:
        return [{k: v if k == "busy" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]


rows = rows_from_jobs() if PHASES.exists() else rows_from_csv()
for r in rows:
    if "busy" in r:
        r["busy"] = [tuple(map(float, x.split("-"))) for x in r["busy"].split(";")]
n = len(rows)
med = lambda xs: sorted(xs)[len(xs) // 2] if len(xs) % 2 else sum(sorted(xs)[len(xs) // 2 - 1:len(xs) // 2 + 1]) / 2
total = [r["extract_s"] + r["process_s"] for r in rows]
refs, found, ft = (sum(r[k] for r in rows) for k in ("refs", "found", "full_text"))
cits = sum(r["citations"] for r in rows)

AGG = n > 40                                # many papers: five example runs, then every run's total as a curve
rows_all, total_all = rows, total
if AGG:                                     # examples at these quantiles of the cold time, fastest at the bottom
    QS = (0.1, 0.25, 0.5, 0.75, 0.9)
    order = sorted(range(n), key=lambda i: total[i])
    pick = [order[round(q * (n - 1))] for q in QS]
    rows = [rows_all[i] for i in pick]
    labels = [f"{('10th', '25th', 'median', '75th', '90th')[k]}: {r['citations']:.0f} citations, {r['refs']:.0f} refs"
              for k, r in enumerate(rows)]
    H_IN = 7.9
else:
    labels = [f"{r['citations']:.0f} citations, {r['refs']:.0f} refs" for r in rows]
    H_IN = 7.0 + max(0, n - 10) * 0.17   # the top panel keeps its size
XMAX = 105 if RUN else 88
SERVER_START_S = 3.3     # the server the final runs reused, started 2026-11-26 (jobs/speed_biorxiv_20261124/server_start.json)
fig = plt.figure(figsize=(11, H_IN))
top = fig.add_axes([0.02, 1 - 0.31 * 7 / H_IN, 0.96, 0.29 * 7 / H_IN])
if AGG:
    bot = fig.add_axes([0.21, 3.05 / H_IN, 0.74, 1.95 / H_IN])
    cdf = fig.add_axes([0.21, 0.55 / H_IN, 0.74, 2.0 / H_IN])
else:
    bot = fig.add_axes([0.21, 0.08 * 7 / H_IN, 0.74, (H_IN - 7 + 3.5) / H_IN])

# Top: the stages.
top.set_xlim(0, 110)
top.set_ylim(0, 30)
top.axis("off")


def box(x, w, title, lines, edge):
    top.add_patch(FancyBboxPatch((x, 9), w, 17, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=edge, lw=1.6))
    top.text(x + w / 2, 24, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
    top.text(x + w / 2, 19.6, "\n".join(lines), ha="center", va="top", fontsize=8.5, color=MUTED, linespacing=1.4)


box(1, 15, "Paper", ["PDF, Word, Markdown,", "JATS XML, PMCID", "or DOI"], INK)
box(20, 19, "1  Extract", ["citing sentences and", "references (regex)",
                           f"median {med([r['extract_s'] for r in rows_all]):.1f} s a paper"], INK)
box(43, 21, "2  Fetch", ["abstracts and open full text,", "keyless public services;", f"{found / refs:.0%} of references found,",
                         f"{ft / found:.0%} of those with full text"], FETCH)
box(68, 21, "3  Score", ["claim + entry + abstract +", "10 closest passages; d3-mini,", "one question, P(yes);",
                         f"{PER_CITATION_S:.2f} s a citation on the GPU"], SCORE)
box(93, 16, "4  Rank", ["citations by score,", "highest first;", f"report in {med(total_all):.0f} s", "(median)"] if not RUN or AGG else
    ["citations by score,", "highest first; report",
     f"{med(total_all):.0f} s cold, {med([r['warm_s'] for r in rows_all]):.0f} s warm", "(median)"], INK)
for x0, x1 in [(16.6, 19.4), (39.6, 42.4), (64.6, 67.4), (89.6, 92.4)]:
    top.add_patch(FancyArrowPatch((x0, 17.5), (x1, 17.5), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=INK))
top.text(55, 3.5, "Stages 2 and 3 run together: fetching runs ahead on 8 threads, scoring follows on the model's 4 slots.",
         ha="center", fontsize=9, color=MUTED)

# Bottom: the runs. Run-log times count from the job's start; Python's start-up before it (process wall minus
# the job's own wall) and extraction come first.
H = 0.28
LW_TICK = 1.5
for i, r in enumerate(rows):
    e = r["extract_s"] + r["process_s"] - r["wall_s"]
    end = r["extract_s"] + r["process_s"]
    bot.barh(i + H / 2 + 0.02, r["fetch_end"] - r["fetch_start"], left=e + r["fetch_start"], height=H, color=FETCH, lw=0)
    bot.barh(i - H / 2 - 0.02, e + r["server_s"], left=0, height=H, color=SETUP, lw=0)
    if not RUN:
        bot.barh(i - H / 2 - 0.02, min(e + r["score_end"], end) - e - r["score_start"], left=e + r["score_start"],
                 height=H, color=SCORE, lw=0)
        bot.plot([end, end], [i - 0.40, i + 0.40], color=INK, lw=1.5)
        bot.text(end + 0.8, i, f"{end:.0f} s", va="center", fontsize=8.5, color=INK)
        continue
    y = i - H / 2 - 0.02
    wait = [e + min(r["busy"][0][0], r["score_start"]), min(e + max(r["busy"][-1][1], r["score_end"]), end, XMAX)]
    bot.plot(wait, [y, y], color=SCORE, alpha=0.45, lw=1.2, solid_capstyle="butt")
    for a, b in r["busy"]:                 # whole-second stamps can put the last one past the report: cut there
        if e + a < min(end, XMAX):
            bot.barh(y, min(e + b, end, XMAX) - e - a, left=e + a, height=H, color=SCORE, lw=0)
    if not AGG:
        bot.plot([r["warm_s"]] * 2, [i - 0.30, i + 0.30], color=INK, lw=LW_TICK, ls=(0, (1.2, 0.8)))
    if end <= XMAX:
        bot.plot([end, end], [i - 0.40, i + 0.40], color=INK, lw=LW_TICK)
        bot.text(end + 0.8, i, f"{end:.0f} s", va="center", fontsize=8.5, color=INK)
    else:                                   # cut: a break mark at the axis end, the total beside it
        for dx in (-1.8, -0.6):
            bot.plot([XMAX + dx - 0.5, XMAX + dx + 0.5], [i - 0.42, i + 0.42], color=INK, lw=1.2, clip_on=False)
        bot.text(XMAX + 0.8, i, f"{end:.0f} s", va="center", fontsize=8.5, color=INK, fontweight="bold", clip_on=False)
bot.set_yticks(range(len(rows)))
bot.set_yticklabels(labels, fontsize=9, color=INK)
bot.set_xlim(0, XMAX)
bot.set_ylim(-0.6, len(rows) - 0.4)
bot.tick_params(axis="x", labelsize=9, colors=MUTED)
bot.tick_params(axis="y", length=0)
bot.grid(axis="x", color=GRID, lw=0.6)
bot.set_axisbelow(True)
for s_ in ("top", "right", "left"):
    bot.spines[s_].set_visible(False)
bot.spines["bottom"].set_color(GRID)
if not AGG:
    bot.set_xlabel(f"Seconds from start to report, cold cache ({n} papers)", fontsize=9.5, color=INK)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SETUP, FETCH, SCORE)]
if not RUN:
    handles.append(plt.Line2D([0], [0], color=INK, lw=1.5))
    bot.legend(handles, ["start-up, extraction, model server", "fetching (references started)",
                         "scoring (citations reported, in order)", "report written"],
               loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=4, frameon=False, fontsize=8.5, handlelength=1.4,
               columnspacing=1.4)
else:
    handles += [plt.Line2D([0], [0], color=SCORE, alpha=0.45, lw=1.2), plt.Line2D([0], [0], color=INK, lw=1.5)]
    names = ["start-up, extraction", "fetching", "model scoring", "model waiting for fetches", "report written"]
    if not AGG:
        handles.append(plt.Line2D([0], [0], color=INK, lw=1.4, ls=(0, (1.2, 0.8))))
        names.append("warm rerun (cache)")
    bot.legend(handles, names,
               loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, fontsize=8.5, handlelength=1.4,
               columnspacing=1.4)
if AGG:                                     # every run's total: the share of preprints done by each second
    v = sorted(total_all)
    cdf.step([0] + v, [0] + [(k + 1) / n for k in range(n)], where="post", color=INK, lw=1.4)
    m = med(v)
    cdf.plot([m], [0.5], "o", ms=4, color=INK)
    cdf.text(m + 1.5, 0.5, f"median {m:.0f} s", va="top", fontsize=8.5, color=INK)
    long_runs = sorted(t for t in total_all if t > XMAX)
    cdf.text(XMAX - 1, 0.06, f"{len(long_runs)} runs over {XMAX} s: " + ", ".join(f"{t:.0f}" for t in long_runs) + " s",
             ha="right", fontsize=8.5, color=MUTED)
    cdf.set_xlim(0, XMAX)
    cdf.set_ylim(0, 1.02)
    cdf.set_yticks([0, 0.25, 0.5, 0.75, 1])
    cdf.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    cdf.set_ylabel(f"Share of the {n} preprints\nwith the report written", fontsize=9, color=INK)
    cdf.set_xlabel("Seconds from start to report", fontsize=9.5, color=INK)
    cdf.tick_params(labelsize=9, colors=MUTED)
    cdf.grid(color=GRID, lw=0.6)
    cdf.set_axisbelow(True)
    for s_ in ("top", "right"):
        cdf.spines[s_].set_visible(False)
    for s_ in ("bottom", "left"):
        cdf.spines[s_].set_color(GRID)
    cdf.annotate(f"RefVerifier, reported median: {REFVERIFIER_S} s a manuscript", xy=(XMAX, 0.22), xytext=(XMAX * 52 / 88, 0.22),
                 fontsize=9, color=INK, va="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    cdf.annotate(f"Model server already running; starting it adds {SERVER_START_S:.0f} s.", xy=(0, 0),
                 xycoords="axes fraction", xytext=(0, -34), textcoords="offset points", fontsize=8.5, color=MUTED, va="top")
else:
    if RUN:
        bot.annotate(f"Model server already running; starting it adds {SERVER_START_S:.0f} s.", xy=(0, 0),
                     xycoords="axes fraction", xytext=(0, -34), textcoords="offset points", fontsize=8.5, color=MUTED,
                     va="top")
    bot.annotate(f"RefVerifier, reported median: {REFVERIFIER_S} s a manuscript", xy=(XMAX, 1.0), xytext=(XMAX * 52 / 88, 1.0),
                 fontsize=9, color=INK, va="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))

fig.savefig(OUT / (NAME + ".svg"), bbox_inches="tight", metadata={"Date": None})
fig.savefig(OUT / (NAME + ".png"), dpi=220, bbox_inches="tight")
print("wrote", OUT / (NAME + ".svg"), OUT / (NAME + ".png"), CSV)
