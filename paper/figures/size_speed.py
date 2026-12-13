"""Figure 3: what each reader buys against what it costs. Run:
    python paper/figures/size_speed.py    -> size_speed.png, size_speed.svg, size_speed_data.csv

Accuracy: each reader's own AUC on the 2,225 labelled train + dev citations of jobs/e2e_20261110 (identical inputs and
skips; Sonnet answered 2,224), 95% intervals from 2,000 resamples of the 80 cited papers (seed 1). The paired changes
against d3-mini, which have much narrower intervals, are in scaling_data.csv (scaling.py) and the text.

Left panel, local runs: mean seconds per citation for one read on the author's card (RX 9070 XT), over the same 2,225
citations, one slot, one citation at a time. The d3 family: the `overstates` read timed call by call
(experiments/loop/big_e2e.py with PILOT_TIMES, jobs/e2e_20261110/timing/, 2026-11-29, llama.cpp b12015 ROCm, other
programs holding 0.9 GB of the card; the d3 27B at 4 bits (IQ4_XS) with 5 of 64 layers and the output head on the CPU).
Qwen3.8-27B: the mean of its runs' calls (one slot, llama.cpp ROCm 7.2 build of llm-stack). KnowLine 4B and GLiDE 9B ran
in their makers' PyTorch code (hollow), timed on 100 round-1 citations (speed_per_citation.py, 2026-11-13).
Right panel, hosted runs: dollars per citation at list price from the stored token counts. GLiDE 27B: Fastino $0.04 per
1M input tokens, output free (docs.fastino.ai/pricing.md, 2026-11-29), 1,091 input tokens a call. Sonnet 5.5 + the
rubric: $2 / $10 per 1M input / output tokens, 3,096 input (Claude Code's ~700-token preamble included) and 234 output
tokens a call. Qwen3.8-2.4T-A95B + the rubric, thinking low, through OpenRouter on Alibaba (2026-11-30): $2 / $6 per 1M,
1,427 input and 547 output tokens a call ($0.0061, as OpenRouter billed).
Left out: d3-mini at 8 bits (the same model, level), the d3 27B at 3 bits (Q3_K_S, level with 4 bits), basal-omni mini (0.719) and JAD-S1 (answers inverted on
llama-server), Haiku and Opus (300 citations only).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["svg.hashsalt"] = "citetriage"   # SVG ids and no date: the same file every run
import numpy as np

OUT = Path(__file__).parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "citint"))
import reads as R  # noqa: E402

JOB = R.job_dir("e2e_20261110")
Y_MIN = 0.72   # models below it are drawn as arrows on the bottom edge (d3-nano and smaller)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
D3, OTHER, CHAT = "#257de0", "#f47230", "#00b894"   # categorical slots 1, 2, 3

# label, result tag, group, x (seconds or dollars), hollow, label side: r(ight), l(eft), a(bove the interval), b(elow it)
LOCAL = [("d3-edge 0.6B", "_d3_edge", D3, "edge", False, "r"),
         ("d3-lite 0.8B", "_d3_lite", D3, "lite", False, "r"),
         ("d3-nano 2.2B", "_d3_nano", D3, "nano", False, "r"),
         ("d3-mini 4.5B\n(shipped)", "", D3, "mini", False, "l"),
         ("d3-flash\n8.4B", "_d3_flash", D3, "flash", False, "r"),
         ("KnowLine 4B", "_knowline4b", OTHER, 0.8, True, "b"),
         ("GLiDE 9B", "_glide9b", OTHER, 2.1, True, "b"),
         ("d3 27B", "_d3_27b_iq4", D3, "27b_iq4", False, "a"),
         ("Qwen3.8-27B,\nthinking off", "_ll_qwen38-27b-iq3xxs_nothink_rubric", CHAT, "llama/qwen38-27b-iq3xxs_nothink_rubric.jsonl", False, "r"),
         ("Qwen3.8-27B,\nthinking low", "_ll_qwen38-27b-iq3xxs_low_rubric", CHAT, "llama/qwen38-27b-iq3xxs_low_rubric.jsonl", False, "l")]
HOSTED = [("GLiDE 27B", "_glide", OTHER, 1091 * 0.04e-6, False, "b"),
          ("Sonnet 5.5 + rubric\n(subscription runs)", "_cc_claude-sonnet-5-5_high_rubric", CHAT, (3096 * 2 + 234 * 10) / 1e6, False, "b"),
          ("Qwen3.8-2.4T,\nthinking low", "_or_qwen38-24t-a95b_low_rubric", CHAT, (1427 * 2 + 547 * 6) / 1e6, False, "l")]


def seconds(x):
    """A time per citation: a number as given (KnowLine 4B and GLiDE 9B, timed on the 100 round-1 citations in their
    makers' code); a name, the mean of timing/<name>.txt; a .jsonl, the mean of its calls' "s" (the Qwen runs)."""
    if not isinstance(x, str):
        return x
    if x.endswith(".jsonl"):
        return float(np.mean([json.loads(line)["s"] for line in open(JOB / x, encoding="utf-8")]))
    return float(np.mean([float(line) for line in open(JOB / "timing" / (x + ".txt"))]))


def auc_ci(tag, n=2000, seed=1):
    rows = R.load(JOB, tag)
    y = np.array([r["y"] for r in rows]); s = np.array([r["v"]["kev"]["overstates"] for r in rows])
    g = np.array([r["paper"] for r in rows]); u = np.unique(g); idx = {k: np.where(g == k)[0] for k in u}
    rng = np.random.RandomState(seed)
    boot = [R.auc(s[b], y[b]) for b in (np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(n))]
    return R.auc(s, y), *np.percentile(boot, [2.5, 97.5]), len(rows)


points = []
for panel, models in (("local", LOCAL), ("hosted", HOSTED)):
    for name, tag, colour, x, hollow, place in models:
        x = seconds(x) if panel == "local" else x
        a, lo, hi, n = auc_ci(tag)
        points.append(dict(panel=panel, name=name, colour=colour, x=x, hollow=hollow, place=place, auc=a, lo=lo, hi=hi, n=n))
        print("%-7s %-42s n %4d  AUC %.3f (%.3f to %.3f)  x %.3g" % (panel, name.replace("\n", " "), n, a, lo, hi, x))

with open(OUT / "size_speed_data.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")   # "\r\n" by default: a Linux run showed every CSV changed
    w.writerow(["panel", "model", "n", "auc", "lo", "hi", "seconds_or_usd_per_citation"])
    for p in points:
        w.writerow([p["panel"], p["name"].replace("\n", " "), p["n"], round(p["auc"], 4), round(p["lo"], 4), round(p["hi"], 4), p["x"]])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, gridspec_kw={"width_ratios": [3, 1.6], "wspace": 0.08})
for ax, panel in zip(axes, ("local", "hosted")):
    below = []
    for p in (q for q in points if q["panel"] == panel):
        c = p["colour"]
        if p["auc"] < Y_MIN:   # far below the others: an arrow on the bottom edge with its AUC, so the axis stays on the cluster
            ax.plot(p["x"], Y_MIN + 0.004, "v", ms=9, mfc=c, mec=c, zorder=4, clip_on=False)
            ax.text(p["x"], Y_MIN + 0.011, "%s\n%.2f" % (p["name"].split()[0].replace("d3-", ""), p["auc"]), ha="center",
                    va="bottom", fontsize=8, color=INK, zorder=5, linespacing=1.1)
            below.append(p["x"])
            continue
        ax.plot([p["x"]] * 2, [p["lo"], p["hi"]], color=c, lw=1.5, alpha=0.35, solid_capstyle="round")
        ax.plot(p["x"], p["auc"], "o", ms=8, mfc="white" if p["hollow"] else c, mec="white" if not p["hollow"] else c,
                mew=2 if p["hollow"] else 1.5, zorder=3)
        if not p["hollow"]:
            ax.plot(p["x"], p["auc"], "o", ms=8, mfc=c, mec=c, mew=0, zorder=4)
        x, y, ha, va = {"r": (p["x"] * 1.22, p["auc"], "left", "center"), "l": (p["x"] / 1.22, p["auc"], "right", "center"),
                        "a": (p["x"], p["hi"] + 0.003, "center", "bottom"), "b": (p["x"], p["lo"] - 0.003, "center", "top")}[p["place"]]
        ax.text(x, y, p["name"], ha=ha, va=va, fontsize=8.5, color=INK, zorder=5)
    if below:   # one note for the arrows: d3-edge, d3-lite and d3-nano are far below the others
        ax.text(max(below) * 1.35, Y_MIN + 0.006, "d3 models below the axis,\nwith their AUC", ha="left", va="bottom",
                fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.tick_params(labelsize=9, colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

ax = axes[0]
ax.set_xlim(0.02, 40)
ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10", "30"])
ax.set_xlabel("Seconds per citation, one read on a consumer GPU", fontsize=9.5, color=INK)
ax.set_ylabel("AUC (2,225 labelled citations)", fontsize=9.5, color=INK)
ax.set_title("Run locally", fontsize=10, color=INK, loc="left")
ax.set_ylim(Y_MIN, 0.86)

ax = axes[1]
ax.set_xlim(1.5e-5, 0.05)
ax.set_xticks([1e-4, 1e-3, 1e-2])
ax.set_xticklabels(["$0.0001", "$0.001", "$0.01"])
ax.set_xlabel("Dollars per citation, list price", fontsize=9.5, color=INK)
ax.set_title("Hosted", fontsize=10, color=INK, loc="left")
ax.tick_params(axis="y", left=False)

handles = [plt.Line2D([0], [0], marker="o", ls="", ms=8, mfc=D3, mec=D3),
           plt.Line2D([0], [0], marker="o", ls="", ms=8, mfc=OTHER, mec=OTHER),
           plt.Line2D([0], [0], marker="o", ls="", ms=8, mfc="white", mec=OTHER, mew=2),
           plt.Line2D([0], [0], marker="o", ls="", ms=8, mfc=CHAT, mec=CHAT)]
fig.legend(handles, ["d3 decision models (llama.cpp)", "other decision models", "other decision models, in their makers' code (times not like for like)",
                     "generative models with the rubric"],
           loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.06))
fig.savefig(OUT / "size_speed.svg", bbox_inches="tight", metadata={"Date": None})
fig.savefig(OUT / "size_speed.png", dpi=220, bbox_inches="tight")
print("wrote", OUT / "size_speed.png")
