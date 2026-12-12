"""The paper's numbers on the labelled citations, from one end_to_end job, so each names its source (ROADMAP item 13).

    .venv/Scripts/python paper/paper_numbers.py [jobs/e2e_20261110]     -> prints, and writes paper/numbers_<job>.json
    PAPER_TAG=_v4 PAPER_PAIR=verdict_params_d3mini_v4.json ...         -> results_v4_* and results_abs_v4_*, that pair's cuts,
                                                                          paper/numbers_<job>_v4.json
    PAPER_SPLITS=test .venv/Scripts/python paper/paper_numbers.py jobs/e2e_test_20261205   -> the one read of test

The job: results_<split>.json (d3-mini, the shipped pair, full text as fetched) and results_abs_<split>.json (the same
citations with the passages hidden: abstract only). Train + dev by default; PAPER_SPLITS=test for the test split's one
read (2026-12-05, jobs/e2e_test_20261205). Cuts are the shipped pair's
(verdict_params_d3mini_entry.json) unless named "own" (the 10th percentile of this job's bad citations' scores).
Intervals: 2.5th to 97.5th percentile of 2,000 resamples of the cited papers, seed 1.
Definitions for "Within a paper" (the cited paper is the stand-in for a paper, as no set labels whole papers):
  stratified AUC  bad-against-accurate pairs taken only within one cited paper
  centred AUC     pooled AUC after subtracting each cited paper's median score
  corr            Pearson, over cited papers with 5+ citations, of the median score against the bad rate
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "citint"))
import reads as R  # noqa: E402

JOB = ROOT / sys.argv[1] if len(sys.argv) > 1 else R.job_dir("e2e_20261110")
TAG, PAIR = os.environ.get("PAPER_TAG", ""), os.environ.get("PAPER_PAIR", "verdict_params_d3mini_entry.json")
SPLITS = tuple(os.environ.get("PAPER_SPLITS", "dev,train").split(","))
P = json.load(open(ROOT / PAIR, encoding="utf-8"))
CUT, CUT_ABS = P["read_cut"], P["read_cut_abstract"]
out = {"job": JOB.name,   # the run, wherever it is read from (jobs/ or paper/data/)
       "splits": list(SPLITS), "pair": PAIR, "tag": TAG, "cut": CUT, "cut_abstract": CUT_ABS}


def own_cut(s, y):
    return float(np.quantile(s[y == 1], 0.10))


def boot(f, grp, n=2000, seed=1):
    uniq = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in uniq}; rng = np.random.RandomState(seed)
    return [float(x) for x in np.percentile([f(np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(n)], [2.5, 97.5])]


def show(k, v):
    out[k] = v
    print("%-34s %s" % (k, v if not isinstance(v, float) else "%.3f" % v))


full = {R.key(r): r for r in R.load(JOB, TAG, SPLITS)}
keys = sorted(full)
y = np.array([full[k]["y"] for k in keys]); grp = np.array([full[k]["paper"] for k in keys])
lab = np.array([full[k]["label"] for k in keys]); s = np.array([full[k]["v"]["kev"]["overstates"] for k in keys])
cw = np.array([full[k]["v"].get("cited_with") or 0 for k in keys])
etq = lab == "ETIQUETTE"; fact = (y == 1) & ~etq

print("== Main result")
show("n", len(y)); show("bad", int(y.sum())); show("bad_share", float(y.mean())); show("cited_papers", len(set(grp)))
show("auc", R.auc(s, y)); show("auc_ci", boot(lambda b: R.auc(s[b], y[b]), grp))
oc = own_cut(s, y); show("own_cut", oc); show("reads_own_cut", float((s >= oc).mean()))
chk = s >= CUT
show("check_share", float(chk.mean())); show("bad_caught", float(chk[y == 1].mean()))
show("factual_caught", float(chk[fact].mean())); show("etiquette_caught", float(chk[etq].mean()))
show("bad_passed_n", int((~chk & (y == 1)).sum()))
bands = [b[:2] for b in P["score_bands"]]
show("bands", [[lo, hi, int(((s >= lo) & (s < hi if hi < 1 else s <= hi)).sum()),
                round(float(y[(s >= lo) & (s < hi if hi < 1 else s <= hi)].mean()), 2)] for lo, hi in bands])

print("== Abstract only (passages hidden)")
ab = {R.key(r): r for r in R.load(JOB, "_abs" + TAG, SPLITS)}
kk = [k for k in keys if k in ab]; ix = np.array([keys.index(k) for k in kk])
ya, ga, sf = y[ix], grp[ix], s[ix]; sa = np.array([ab[k]["v"]["kev"]["overstates"] for k in kk])
show("abs_n", len(kk)); show("abs_auc", R.auc(sa, ya)); show("abs_auc_full_same", R.auc(sf, ya))
show("abs_minus_full", R.auc(sa, ya) - R.auc(sf, ya)); show("abs_minus_full_ci", boot(lambda b: R.auc(sa[b], ya[b]) - R.auc(sf[b], ya[b]), ga))
show("abs_own_cut", own_cut(sa, ya))
ca, cf = sa >= CUT_ABS, sf >= CUT
show("second_run_check_abs", float(ca.mean())); show("second_run_check_full", float(cf.mean()))
show("second_run_bad_caught_abs", float(ca[ya == 1].mean())); show("second_run_bad_caught_full", float(cf[ya == 1].mean()))
cleared = ca & ~cf
show("second_run_cleared_of_abs_check", float(cleared.sum() / ca.sum())); show("second_run_bad_among_cleared", float(ya[cleared].mean()))

print("== Within a paper (cited paper as the unit)")
pairs_ok = pairs = 0
for g in np.unique(grp):
    m = grp == g; b, a = s[m & (y == 1)], s[m & (y == 0)]
    if len(b) and len(a):
        d = b[:, None] - a[None, :]; pairs_ok += (d > 0).sum() + 0.5 * (d == 0).sum(); pairs += d.size
show("stratified_auc", float(pairs_ok / pairs))
med = {g: np.median(s[grp == g]) for g in np.unique(grp)}
show("centred_auc", R.auc(s - np.array([med[g] for g in grp]), y))
big = [g for g in np.unique(grp) if (grp == g).sum() >= 5]
show("corr_groups", len(big))
show("corr_median_score_bad_rate", float(np.corrcoef([med[g] for g in big], [y[grp == g].mean() for g in big])[0, 1]))

print("== Group citations ([1-3]: cited with others)")
show("in_group_share", float((cw > 0).mean()))
show("auc_alone", R.auc(s[cw == 0], y[cw == 0])); show("auc_in_group", R.auc(s[cw > 0], y[cw > 0]))
for lo, hi in ((1, 2), (3, 5), (6, 999)):
    m = (cw >= lo) & (cw <= hi)
    show("auc_with_%d_%s_others" % (lo, hi if hi < 999 else "plus"), [int(m.sum()), R.auc(s[m], y[m])])

json.dump(out, open(ROOT / "paper" / ("numbers_%s%s.json" % (JOB.name, TAG)), "w"), indent=1)
print("saved paper/numbers_%s%s.json" % (JOB.name, TAG))
