"""The one-question score: flag_score is the model's P(yes) to `overstates`, no weights. Fits only the cuts.

    python experiments/citint/fit_one_question.py <job> <tag> --abstract-tag _abs --save verdict_params_d3mini_one_question.json
    python experiments/citint/fit_one_question.py <job> <tag> --abstract-tag _abs --calibrate verdict_params_d3mini_entry.json

read_cut: the score that lets through 10% of the human-labelled bad citations; above it CHECK, below NO PROBLEM FOUND.
read_cut_abstract: the same on the abstract-only scores of the citations whose full text was really used (scored again
with the passages hidden). score_bands: the bad rate per score band, for the report's note on what a score means.
There is nothing to fit out of fold: the score has no weights. Test split not used.

--calibrate PAIR writes only calibration, calibration_abstract, calibration_bad and calibration_fit into PAIR (its cuts
and bands stay): what the report shows a reader instead of the score, the chance the citation is inaccurate, from a
logistic (Platt) fit of the labels on logit(score), on the full-text reads and on the abstract-only reads apart (the
real abstract-only citations plus the full-text ones scored again with the passages hidden). It prints the check out
of fold: 5 folds of cited papers, 20 random groupings, calibration error over tenths of the list, raw against calibrated.
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reads as R

FEATURE = "overstates"
LET_THROUGH = 0.10
EDGES = (0.0, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)   # read_cut is added


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(x, y):
    """[a, b] of p = 1 / (1 + exp(-(a + b x))), the logistic fit of y on x (Newton steps)."""
    X, w = np.c_[np.ones_like(x), x], np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2), X.T @ (p - y))
    return w


def calibrated(w, x):
    return 1 / (1 + np.exp(-(w[0] + w[1] * x)))


def out_of_fold(x, y, g, groupings=20):
    """Each citation's calibrated score from fits on other cited papers: 5 folds of papers, mean of 20 random groupings."""
    papers, out = sorted(set(g)), np.zeros(len(y))
    for seed in range(groupings):
        perm = np.random.default_rng(seed).permutation(len(papers))
        fold = {papers[i]: k % 5 for k, i in enumerate(perm)}
        f = np.array([fold[p] for p in g])
        for k in range(5):
            out[f == k] += calibrated(platt(x[f != k], y[f != k]), x[f == k])
    return out / groupings


def calibration_error(p, y):
    """|mean shown - share inaccurate| over tenths of the list by shown score, weighted by their size."""
    idx = np.clip(np.searchsorted(np.quantile(p, np.linspace(0, 1, 11)), p, side="right") - 1, 0, 9)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(10) if (idx == b).any())


def calibrate(name, s, y, g):
    x = logit(s)
    oof = out_of_fold(x, y, g)
    print("%s: %d citations, inaccurate %.2f; calibration error raw %.3f, calibrated out of fold %.3f; AUC %.3f, out of "
          "fold %.3f" % (name, len(y), y.mean(), calibration_error(s, y), calibration_error(oof, y), R.auc(s, y), R.auc(oof, y)))
    return [round(float(v), 4) for v in platt(x, y)]


def caught(s, y, cut, m=None):
    m = np.ones(len(y), bool) if m is None else m
    return round(100 * y[m & (s >= cut)].sum() / y[m].sum())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    job, tag = Path(sys.argv[1]), sys.argv[2]
    rows = R.load(job, tag)
    y = np.array([r["y"] for r in rows]); lab = np.array([r["label"] for r in rows])
    s = np.array([r["v"]["kev"][FEATURE] for r in rows])
    print(len(rows), "citations, bad %.2f" % y.mean())
    R.show("one question (%s), no fitting" % FEATURE, s, y)
    cut = float(np.quantile(s[y == 1], LET_THROUGH))
    factual, form = lab != "ETIQUETTE", (lab == "ETIQUETTE") | (y == 0)
    print("CHECK %.2f of citations; caught: all bad %d%%, factual %d%%, citation form %d%%"
          % ((s >= cut).mean(), caught(s, y, cut), caught(s, y, cut, factual), caught(s, y, cut, form)))
    edges = sorted(set(EDGES) | {round(cut, 2)})
    bands = []
    for lo, hi in zip(edges, edges[1:]):
        m = (s >= lo) & ((s < hi) if hi < 1 else (s <= hi))
        bands.append([lo, hi, int(m.sum()), round(float(y[m].mean()), 2) if m.any() else None])
        print("  %.2f-%.2f  n %4d  bad %s" % (lo, hi, m.sum(), bands[-1][3]))
    cut_abs = None
    if "--abstract-tag" in sys.argv:
        abs_tag = sys.argv[sys.argv.index("--abstract-tag") + 1]
        ab = {R.key(r): r for r in R.load(job, abs_tag)}
        keep = [i for i, r in enumerate(rows) if R.key(r) in ab and r["top10"]]
        sa, ya = np.array([ab[R.key(rows[i])]["v"]["kev"][FEATURE] for i in keep]), y[keep]
        cut_abs = float(np.quantile(sa[ya == 1], LET_THROUGH))
        print("abstract-only mode on %d citations: AUC %.3f (full text %.3f); read_cut_abstract %.3f, CHECK %.2f of them "
              "(at the shared cut %.2f)" % (len(keep), R.auc(sa, ya), R.auc(s[keep], ya), cut_abs, (sa >= cut_abs).mean(), (sa >= cut).mean()))
    if "--save" in sys.argv:
        path = Path(sys.argv[sys.argv.index("--save") + 1])
        p = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for k in ("first_cut", "first_cut_abstract"):
            p.pop(k, None)
        p.update(features=[FEATURE], ask=[FEATURE], claim_only=False, fit_dir="%s results%s_*.json" % (job.as_posix(), tag),
                 read_cut=round(cut, 4), **({"read_cut_abstract": round(cut_abs, 4)} if cut_abs is not None else {}),
                 score_bands=bands, score_bands_bad=round(float(y.mean()), 2),
                 read_cut_note=("On %d human-labelled citations, CHECK held %d%% of them and %d%% of the bad ones (factual "
                                "errors %d%%, citation form %d%%). " + R.NOISY)
                               % (len(y), round(100 * (s >= cut).mean()), caught(s, y, cut), caught(s, y, cut, factual),
                                  caught(s, y, cut, form)))
        path.write_text(json.dumps(p, indent=1), encoding="utf-8")
        print("saved to", path)
    if "--calibrate" in sys.argv:
        full, g = np.array([bool(r["top10"]) for r in rows]), np.array([r["paper"] for r in rows])
        cal = calibrate("full text", s[full], y[full], g[full])
        cal_abs = calibrate("abstract only (real, and full text with the passages hidden)",
                            np.r_[s[~full], sa], np.r_[y[~full], ya], np.r_[g[~full], g[keep]])
        print("calibration", cal, "calibration_abstract", cal_abs)
        path = Path(sys.argv[sys.argv.index("--calibrate") + 1])
        p = json.loads(path.read_text(encoding="utf-8"))
        p.update(calibration=cal, calibration_abstract=cal_abs, calibration_bad=round(float(y.mean()), 2),
                 calibration_fit="%s results%s_*.json; abstract only also results%s_*.json" % (job.as_posix(), tag, abs_tag))
        path.write_text(json.dumps(p, indent=1), encoding="utf-8")
        print("calibration saved to", path)
