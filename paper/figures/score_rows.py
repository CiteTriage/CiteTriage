"""Figure 2: where each group of labelled citations lands in the ranked list. Run (after
experiments/citint/split_features.py):
    python paper/figures/score_rows.py

Place in the list: each citation's place when its list is read highest score first, as a share of the list (0% = read
first). The score's values are the model's output; its order is what the tool uses, so the place keeps what matters and
drops the model's own scale. (Supplementary Figures S1 and S2, score_dist.py, show the raw scores.)
One row per group: the box is the middle half of the group's places (25th to 75th percentile), the tick the median, the
line the 10th to 90th percentile (not the 1.5 x box whiskers of a standard box plot).
Left: the kinds of error, on all 2,225 labelled citations read with the full text, each against the 1,404 labelled
accurate (indirect citations, which Citation-Integrity counts as accurate, against the other 1,344). Right: accurate
against inaccurate by where the annotators marked the evidence, on the 2,205 citations scored both with the passages
hidden and with the full text, each version ranked in its own list. AUCs are on the same ranks, so they equal the AUCs of
the raw scores. Writes score_rows.png/.svg and score_rows_data.csv.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
plt.rcParams["svg.hashsalt"] = "citetriage"   # SVG ids and no date: the same file every run
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "experiments" / "citint"))
import reads as R  # noqa: E402

JOB = R.job_dir("e2e_20261110")

P = json.load(open(ROOT / "verdict_params_d3mini_entry.json", encoding="utf-8"))
CUT, CUT_ABS = P["read_cut"], P["read_cut_abstract"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
REF_LINE, SERIES = "#898781", "#2a78d6"
FEAT = json.load(open(JOB / "split_features.json", encoding="utf-8"))


def position(sc):
    """Share of the list read before each citation, highest score first (0 = read first)."""
    order = np.argsort(-sc, kind="stable"); pos = np.empty(len(sc)); pos[order] = (np.arange(len(sc)) + 0.5) / len(sc)
    return pos


def auc(p, pos_mask, neg_mask):   # on place: lower is read first
    return R.auc(-np.r_[p[pos_mask], p[neg_mask]], np.r_[np.ones(pos_mask.sum()), np.zeros(neg_mask.sum())])


def row(ax, yv, vals, colour):
    q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
    ax.plot([q10, q90], [yv, yv], color=colour, lw=1.4, solid_capstyle="butt")
    ax.add_patch(plt.Rectangle((q25, yv - 0.3), q75 - q25, 0.6, fc=colour, ec=colour, alpha=0.3))
    ax.plot([q50, q50], [yv - 0.3, yv + 0.3], color=colour, lw=2.4)
    return q25, q50, q75


def side_text(ax, yv, text, right=False, **kw):
    ax.text(1.02 if right else -0.02, yv, text, ha="left" if right else "right", va="center", fontsize=8.5 if not right else 8,
            color=MUTED if right else INK, transform=ax.get_yaxis_transform(), **kw)


out = []
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"wspace": 0.95})

# Left: all 2,225, full text
full = {R.key(r): r for r in R.load(JOB, "")}
k1 = sorted(full)
y1 = np.array([full[k]["y"] for k in k1]); lab = np.array([full[k]["label"] for k in k1])
p1 = position(np.array([full[k]["v"]["kev"]["overstates"] for k in k1]))
cut1 = float((np.array([full[k]["v"]["kev"]["overstates"] for k in k1]) >= CUT).mean())
acc1, bad1 = y1 == 0, y1 == 1
indirect = np.isin(lab, ["INDIRECT", "INDIRECT_NOT_REVIEW"])
rows = [("Labelled accurate", acc1, REF_LINE, None), ("All inaccurate", bad1, SERIES, acc1)]
rows += [(n, lab == L, SERIES, acc1) for n, L in [("Irrelevant", "IRRELEVANT"), ("Citation form", "ETIQUETTE"),
         ("Not substantiated", "NOT_SUBSTANTIATE"), ("Contradicts", "CONTRADICT"), ("Misquote", "MISQUOTE"),
         ("Oversimplifies", "OVERSIMPLIFY")]]
rows += [("Indirect (counted accurate)", indirect, REF_LINE, acc1 & ~indirect)]
for i, (name, m, colour, ref) in enumerate(rows):
    yv = i + 1
    q25, q50, q75 = row(a1, yv, p1[m], colour)
    side_text(a1, yv, f"{name} ({m.sum():,})")
    a = auc(p1, m, ref) if ref is not None else None
    if a is not None:
        side_text(a1, yv, f"AUC {a:.2f}", right=True)
    out.append(dict(panel="left", group=name, n=int(m.sum()), median_place=round(q50, 3), q25=round(q25, 3), q75=round(q75, 3),
                    auc=round(a, 3) if a is not None else ""))
a1.set_ylim(len(rows) + 0.8, 0.3)
a1.set_title("Kinds of error, read on the full text", fontsize=10, color=INK, loc="left")

# Right: the 2,205 scored both ways, by where the evidence is
ab = {R.key(r): r for r in R.load(JOB, "_abs")}
k2 = sorted(set(full) & set(ab))
y2 = np.array([full[k]["y"] for k in k2])
sf = np.array([full[k]["v"]["kev"]["overstates"] for k in k2]); sa = np.array([ab[k]["v"]["kev"]["overstates"] for k in k2])
pf, pa = position(sf), position(sa)
cut_f, cut_a = float((sf >= CUT).mean()), float((sa >= CUT_ABS).mean())
ev = np.array([FEAT[f"{full[k]['cited']}/{full[k]['file']}"]["evidence"] for k in k2])
acc2, bad2 = y2 == 0, y2 == 1
yv = 0
for gname, m in (("Evidence in title or abstract", ev == "title or abstract"), ("Evidence only in body", ev == "body only")):
    for vname, p, cut in (("abstract only", pa, cut_a), ("full text", pf, cut_f)):
        yv += 1
        qa = row(a2, yv - 0.36, p[m & acc2], REF_LINE); qb = row(a2, yv + 0.36, p[m & bad2], SERIES)
        side_text(a2, yv, f"{gname} ({m.sum():,}),\n{vname}", linespacing=1.2)
        a = auc(p, m & bad2, m & acc2)
        side_text(a2, yv, f"AUC {a:.2f}", right=True)
        for cls, q in (("accurate", qa), ("inaccurate", qb)):
            out.append(dict(panel="right", group=f"{gname}, {vname}, {cls}", n=int((m & (acc2 if cls == 'accurate' else bad2)).sum()),
                            median_place=round(q[1], 3), q25=round(q[0], 3), q75=round(q[2], 3), auc=round(a, 3)))
        yv += 1.3
a2.set_ylim(yv, 0.0)
a2.set_title("What the full text adds", fontsize=10, color=INK, loc="left")

for ax in (a1, a2):
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.tick_params(labelsize=8, colors=MUTED)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.set_xlabel("Place in the ranked list (0% = read first)", fontsize=8.5, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
h = [plt.Rectangle((0, 0), 1, 1, fc=REF_LINE, alpha=0.3), plt.Rectangle((0, 0), 1, 1, fc=SERIES, alpha=0.3)]
fig.legend(h, ["Labelled accurate", "Labelled inaccurate"], loc="upper center", ncol=2, frameon=False,
           fontsize=8.5, bbox_to_anchor=(0.5, 1.03))
fig.text(0.5, -0.04, "Box: the middle half of a group's places in the list; tick: the median; line: 10th to 90th percentile.",
         ha="center", fontsize=8, color=MUTED)
fig.savefig(OUT / "score_rows.png", dpi=220, bbox_inches="tight"); fig.savefig(OUT / "score_rows.svg", bbox_inches="tight", metadata={"Date": None})
with open(OUT / "score_rows_data.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
print("cut places: full text (2,225)", round(cut1, 3), "| full text (2,205)", round(cut_f, 3), "| abstract only", round(cut_a, 3))
for r in out:
    print(r)
