"""GLiDE against d3-mini on one end_to_end job: results_<split>.json (d3-mini) and results_glide_<split>.json (pilot_glide.py e2e),
the same citations and inputs. Paired AUC difference with cited papers resampled, reads to pass 10% of bad citations, and
GLiDE's own cut at that point. COMPARE_SPLITS: the splits, default "dev,train" ("test" for the test read's job).

    python experiments/loop/glide_e2e_compare.py jobs/e2e_20261110 [tag=_glide]   (big_e2e.py writes other tags)
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "citint"))
import reads as R

job = Path(sys.argv[1])
SPLITS = tuple(os.environ.get("COMPARE_SPLITS", "dev,train").split(","))
d = {R.key(r): r for r in R.load(job, "", SPLITS)}
g = {R.key(r): r for r in R.load(job, sys.argv[2] if len(sys.argv) > 2 else "_glide", SPLITS)}
keys = sorted(set(d) & set(g))
y = np.array([d[k]["y"] for k in keys]); grp = np.array([d[k]["paper"] for k in keys])
sd = np.array([d[k]["v"]["kev"]["overstates"] for k in keys]); sg = np.array([g[k]["v"]["kev"]["overstates"] for k in keys])
split = np.array([d[k]["split"] for k in keys])
print("%d citations in both (%d d3-mini only, %d GLiDE only), %d bad, %d cited papers" % (len(keys), len(set(d) - set(g)), len(set(g) - set(d)), y.sum(), len(set(grp))))


def reads(s, y):   # share of citations read (CHECK) when 10% of the bad ones are let through
    return (s >= np.quantile(s[y == 1], 0.10)).mean()


uniq = np.unique(grp); idx = {u: np.where(grp == u)[0] for u in uniq}; rng = np.random.RandomState(1); dauc, dread = [], []
for _ in range(2000):
    b = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
    dauc.append(R.auc(sg[b], y[b]) - R.auc(sd[b], y[b])); dread.append(reads(sg[b], y[b]) - reads(sd[b], y[b]))
ci = lambda v: "(%+.3f to %+.3f)" % tuple(np.percentile(v, [2.5, 97.5]))
print("AUC: GLiDE %.3f, d3-mini %.3f, difference %+.3f %s" % (R.auc(sg, y), R.auc(sd, y), R.auc(sg, y) - R.auc(sd, y), ci(dauc)))
print("read at 10%% bad passed: GLiDE %.0f%%, d3-mini %.0f%%, difference %+.1f points %s"
      % (100 * reads(sg, y), 100 * reads(sd, y), 100 * (reads(sg, y) - reads(sd, y)), ci(100 * np.array(dread)).replace("+", "+").replace(".000", "")))
print("cuts at 10%% bad passed: GLiDE %.3f, d3-mini %.3f; Pearson r %.2f" % (np.quantile(sg[y == 1], 0.1), np.quantile(sd[y == 1], 0.1), np.corrcoef(sg, sd)[0, 1]))
rk = lambda v: (np.argsort(np.argsort(v)) + 0.5) / len(v)   # the two averaged by rank (scales differ); same resamples as above
sb = (rk(sg) + rk(sd)) / 2; rng = np.random.RandomState(1)
dbl = [R.auc(sb[b], y[b]) - R.auc(sd[b], y[b]) for b in (np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(2000))]
print("rank average with d3-mini: AUC %.3f, difference %+.3f %s; read %.0f%%" % (R.auc(sb, y), R.auc(sb, y) - R.auc(sd, y), ci(dbl), 100 * reads(sb, y)))
for sp in SPLITS:
    m = split == sp
    print("  %-5s n %4d: GLiDE %.3f, d3-mini %.3f, %+.3f" % (sp, m.sum(), R.auc(sg[m], y[m]), R.auc(sd[m], y[m]), R.auc(sg[m], y[m]) - R.auc(sd[m], y[m])))
w = [R.auc(sg[grp == p], y[grp == p]) - R.auc(sd[grp == p], y[grp == p]) for p in uniq if 0 < y[grp == p].sum() < (grp == p).sum()]
print("cited papers with both labels: %d, GLiDE better on %d, worse on %d" % (len(w), sum(x > 0 for x in w), sum(x < 0 for x in w)))
