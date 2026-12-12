"""Figure 3: what a bigger or different decision model buys. Paired change against d3-mini, `overstates` alone, one read, on
today's pipeline.

    python paper/figures/scaling.py        -> paper/figures/scaling_data.csv, scaling.png, scaling.svg

Every row ran on the same 2,225 labelled train + dev citations of jobs/e2e_20261110 (an end_to_end job on the 2026-11-10
pipeline: layout join, full-text guard, reference entry in the input). d3-mini's answers are results_<split>.json; each other
model's are results_<tag>_<split>.json with identical inputs and skips (big_e2e.py, pilot_glide.py e2e / e2e-local,
knowline_serve.py). Two measures, paired on the same citations:
  AUC     rank quality
  reads   share of citations at or above the score that lets 10% of the bad ones through (each model at its own cut)
Intervals: 2.5th to 97.5th percentile of 2,000 resamples of the 80 cited papers (the unit the project folds and resamples by),
seed 1, as experiments/loop/glide_e2e_compare.py. d3-mini Q8 is the same model at a larger quant (should be about 0).
Opus 5.5 is out: it ran on 300 old-input citations only, a draw that turned out unrepresentative (ROADMAP item 12).
The CSV has everything the figure draws, for redoing it in R.
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "citint"))
import reads as R  # noqa: E402

JOB = R.job_dir("e2e_20261110")
TAG = os.environ.get("SCALING_TAG", "")   # e.g. _v4: every row on results_v4*_<split>.json, files scaling_v4.*; rows without results are left out
# name, parameters (billions), result tag, engine
MODELS = [("d3-nano", 2.21, "_d3_nano", "llama.cpp Q4_K_M"),
          ("KnowLine 4B Gen5.5", 4.0, "_knowline4b", "makers' code, transformers"),
          ("d3-mini at Q8", 4.54, "_d3_mini_q8", "llama.cpp Q8_0"),
          ("d3-flash", 8.39, "_d3_flash", "llama.cpp Q4_K_M"),
          ("GLiDE 9B", 9.0, "_glide9b", "makers' code, PyTorch"),
          ("d3 27B", 26.09, "_d3_27b_iq4", "llama.cpp IQ4_XS"),
          ("GLiDE 27B", 27.0, "_glide", "makers' hosted API")]


def reads(s, y):
    return (s >= np.quantile(s[y == 1], 0.10)).mean()


def paired(sb, so, y, grp, n=2000, seed=1):
    uniq = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in uniq}; rng = np.random.RandomState(seed); da, dr = [], []
    for _ in range(n):
        b = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        da.append(R.auc(so[b], y[b]) - R.auc(sb[b], y[b])); dr.append(reads(so[b], y[b]) - reads(sb[b], y[b]))
    return np.percentile(da, [2.5, 97.5]), np.percentile(dr, [2.5, 97.5])


if __name__ == "__main__":
    base = {R.key(r): r for r in R.load(JOB, TAG)}
    out = []
    for name, size, tag, engine in MODELS:
        if not (JOB / ("results%s%s_dev.json" % (TAG, tag))).exists():
            print("no results%s%s: %s left out" % (TAG, tag, name)); continue
        o = {R.key(r): r for r in R.load(JOB, TAG + tag)}
        keys = sorted(set(base) & set(o))
        y = np.array([base[k]["y"] for k in keys]); grp = np.array([base[k]["paper"] for k in keys])
        sb = np.array([base[k]["v"]["kev"]["overstates"] for k in keys]); so = np.array([o[k]["v"]["kev"]["overstates"] for k in keys])
        (alo, ahi), (rlo, rhi) = paired(sb, so, y, grp)
        out.append({"model": name, "params_b": size, "engine": engine, "n": len(keys), "bad": int(y.sum()), "groups": len(set(grp)),
                    "auc": R.auc(so, y), "auc_d3mini": R.auc(sb, y), "delta": R.auc(so, y) - R.auc(sb, y), "lo": alo, "hi": ahi,
                    "reads": reads(so, y), "reads_d3mini": reads(sb, y), "reads_delta": reads(so, y) - reads(sb, y), "reads_lo": rlo, "reads_hi": rhi})
    with open(ROOT / ("paper/figures/scaling%s_data.csv" % TAG.replace("_", "_", 1)), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    r0 = out[0]
    print("d3-mini: AUC %.3f, reads %.1f%% on %d citations (%d bad, %d cited papers)" % (r0["auc_d3mini"], 100 * r0["reads_d3mini"], r0["n"], r0["bad"], r0["groups"]))
    for r in out:
        print("%-24s n %4d  AUC %.3f  %+.3f (%+.3f, %+.3f)   reads %.1f%%  %+.1f (%+.1f, %+.1f)" % (
            r["model"], r["n"], r["auc"], r["delta"], r["lo"], r["hi"], 100 * r["reads"], 100 * r["reads_delta"], 100 * r["reads_lo"], 100 * r["reads_hi"]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "citetriage"   # SVG ids and no date: the same file every run
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    labels = ["%s (%sB)" % (r["model"], ("%.1f" % r["params_b"]).rstrip("0").rstrip(".")) for r in out]
    for ax, (d, lo, hi, scale, xl) in zip(axes, [("delta", "lo", "hi", 1, "Change in AUC"),
                                                  ("reads_delta", "reads_lo", "reads_hi", 100, "Change in citations read (points)\nto let 10% of the bad ones through")]):
        for k, r in enumerate(out):
            col = "#9aa5b1" if r["model"].startswith("d3-mini") else "#1f2933"
            ax.errorbar(scale * r[d], k, xerr=[[scale * (r[d] - r[lo])], [scale * (r[hi] - r[d])]], fmt="o", color=col, ecolor=col, capsize=3, ms=5)
        ax.axvline(0, color="#999", lw=1, ls="--")
        ax.set_xlabel(xl, fontsize=8); ax.tick_params(labelsize=8); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(out))); axes[0].set_yticklabels(labels, fontsize=8); axes[0].set_ylim(len(out) - 0.4, -0.6)
    fig.suptitle("Against d3-mini (4.5B), paired, 2,225 labelled citations; bars: 95% interval over cited papers", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ROOT / ("paper/figures/scaling%s.%s" % (TAG, ext)), dpi=200, metadata={"Date": None} if ext == "svg" else None)
    print("saved paper/figures/scaling%s.png, .svg, _data.csv" % TAG)
