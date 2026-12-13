"""Reads-to-catch on the labelled citations through the real pipeline: how much must a human read to let through at
most a given share of the bad citations (ROADMAP "The goal measure"). Regression fitted on the real citations.

    python experiments/citint/reads.py <job> <tag>             # e.g. _d3, _cut
    python experiments/citint/reads.py <job> <tag> --save verdict_params.json [--abstract-tag _abs]

--abstract-tag: the same citations scored with the passages hidden (end_to_end.py score ... _abs abstract-only). The shared
weights, out of fold, score both; first_cut_abstract is the 70th percentile of the abstract-mode scores, so abstract-only
citations put 30% of themselves into CHECK FIRST as full-text ones do. read_cut stays shared.

Scores are out of fold: 5 folds grouped by cited paper, 20 random groupings averaged. Test split not used.
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_items import LABEL_SAROL

BASE = ["states", "same_topic", "overstates", "wrong_doc", "methods_claimonly", "category_claimonly", "category", "fits_category"]
ASKED = ["states", "same_topic", "overstates", "methods_claimonly", "category_claimonly"]
LET = (0.5, 0.3, 0.2, 0.1, 0.05)
NOISY = "Those labels are noisy. "


def job_dir(name):
    """jobs/<name> when it is here (the full job, with the papers' text), else paper/data/<name> (the same files without
    the text, paper/data_export.py: what the public repository holds)."""
    root = Path(__file__).resolve().parents[2]
    return root / "jobs" / name if (root / "jobs" / name).exists() else root / "paper" / "data" / name


def key(r):
    return r["cited"] + "/" + r["file"]


def load(job, tag, splits=("dev", "train")):
    rows = []
    for sp in splits:
        res = json.load(open(job / ("results%s_%s.json" % (tag, sp)), encoding="utf-8"))
        for r in json.load(open(job / ("selected_%s.json" % sp), encoding="utf-8")):
            v = res.get(key(r))
            if v and not v.get("skipped") and v.get("kev"):
                rows.append({**r, "v": v, "y": float(LABEL_SAROL.get(r["label"]) != "ACCURATE"), "paper": r["cited"].split("_")[0],
                             "top10": bool(v.get("retrieved"))})
    return rows


def lr(X, y, l2=1.0, it=2000, w8=None):
    w = np.zeros(X.shape[1] + 1); A = np.c_[X, np.ones(len(X))]
    s = np.ones(len(y)) if w8 is None else w8
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        w -= 0.5 * (A.T @ (s * (p - y)) / s.sum() + l2 * np.r_[w[:-1], 0] / len(y))
    return w


def fit_predict(X, y, tr, te, **kw):
    m, s = X[tr].mean(0), X[tr].std(0) + 1e-9
    w = lr((X[tr] - m) / s, y[tr], **kw)
    return np.c_[(X[te] - m) / s, np.ones(te.sum())] @ w


def oof(X, y, groups, seeds=20, **kw):
    """Out-of-fold logit, averaged over random groupings of the cited papers into 5 folds."""
    papers = sorted(set(groups)); out = np.zeros(len(y))
    for seed in range(seeds):
        fold = dict(zip(papers, np.random.RandomState(seed).permutation(len(papers)) % 5))
        f = np.array([fold[g] for g in groups]); s = np.zeros(len(y))
        for k in range(5):
            s[f == k] = fit_predict(X, y, f != k, f == k, **kw)
        out += s
    return out / seeds


def oof_both(X, Xa, y, groups, seeds=20, **kw):
    """Out-of-fold logit of X and of Xa (the same citations, other inputs) under one set of weights fitted on X."""
    papers = sorted(set(groups)); out, outa = np.zeros(len(y)), np.zeros(len(y))
    for seed in range(seeds):
        fold = dict(zip(papers, np.random.RandomState(seed).permutation(len(papers)) % 5))
        f = np.array([fold[p] for p in groups])
        for k in range(5):
            tr, te = f != k, f == k
            m, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            w = lr((X[tr] - m) / sd, y[tr], **kw)
            for o, Z in ((out, X), (outa, Xa)):
                o[te] += np.c_[(Z[te] - m) / sd, np.ones(te.sum())] @ w / seeds
    return out, outa


def reads(s, y, let=LET):
    """Share of citations read when the cut lets through `let` of the bad ones."""
    return {l: float((s >= np.quantile(s[y == 1], l)).mean()) for l in let}


def auc(s, y):
    """Mann-Whitney AUC with tied scores given their average rank (each tied bad/good pair counts a half). Until 2026-11-29
    ties were ranked by row order, which moved readers with coarse answers (Qwen's 17-34 distinct values) by up to 0.006
    with the order; continuous scores (the d3 family, GLiDE 27B) are unchanged."""
    s = np.asarray(s); y = np.asarray(y)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum())


def show(name, s, y):
    print("%-44s AUC %.3f  reads %s" % (name, auc(s, y), " ".join("%d%%:%.0f" % (l * 100, 100 * v) for l, v in reads(s, y).items())), flush=True)


def breakdown(rows, s, y):
    """The headline number split three ways (ROADMAP item 5): factual errors (ETIQUETTE rows left out), citation form (ETIQUETTE
    against accurate), and by how many other references share the marker. ETIQUETTE is 39% of the bad class and 311 of its 316
    citations are in multi-reference markers, so the single number mixes them."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import verdict
    lab = np.array([r["label"] for r in rows])
    n = np.array([verdict.cited_with(r["v"]["claim"], r["v"]["ref_number"], (r.get("citation") or {}).get("marker")) for r in rows])
    top = s >= np.quantile(s, 0.70)
    keep, form = lab != "ETIQUETTE", (lab == "ETIQUETTE") | (y == 0)
    show("factual errors (ETIQUETTE rows left out)", s[keep], y[keep])
    show("citation form (ETIQUETTE vs accurate)", s[form], (lab[form] == "ETIQUETTE").astype(float))
    for name, m in (("alone", n == 0), ("1 other in the marker", n == 1), ("2 others", n == 2), ("3+ others", n >= 3)):
        print("%-44s n %4d  bad %.2f  AUC %.3f  accurate ones in the top 30%% %.2f" % (
            name, m.sum(), y[m].mean(), auc(s[m], y[m]), top[m & (y == 0)].mean()), flush=True)


def matrix(rows, feats):
    return np.array([[r["v"]["kev"][f] for f in feats] for r in rows])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    job, tag = Path(sys.argv[1]), sys.argv[2]
    rows = load(job, tag)
    y = np.array([r["y"] for r in rows]); g = np.array([r["paper"] for r in rows])
    print(len(rows), "citations,", len(set(g)), "cited papers, bad %.2f" % y.mean())
    show("flag_score as stored", np.array([r["v"]["flag_score"] for r in rows]), y)
    answers = rows[0]["v"]["kev"]
    feats = BASE if "fits_category" in answers else [f for f in ASKED if f in answers]   # a one-read pair asks fewer
    X = matrix(rows, feats)
    t = np.array([r["top10"] for r in rows])
    print("top10", t.sum(), "abstract", (~t).sum())
    s_oof = oof(X, y, g)
    show("refit on real, one set of weights", s_oof, y)
    breakdown(rows, s_oof, y)
    show("refit, + input-type flag", oof(np.c_[X, t], y, g), y)
    if "--save" in sys.argv:
        path = Path(sys.argv[sys.argv.index("--save") + 1])
        s = oof(X, y, g); cut = float(np.quantile(s[y == 1], 0.10)); first = float(np.quantile(s, 0.70))
        for name, tier in (("first", s >= first), ("if time", (s >= cut) & (s < first)), ("pass", s < cut)):
            print("%-8s share %.2f  bad in tier %.2f  share of bad %.2f" % (name, tier.mean(), y[tier].mean(), y[tier].sum() / y.sum()))
        if "--abstract-tag" in sys.argv:
            ab = {key(r): r for r in load(job, sys.argv[sys.argv.index("--abstract-tag") + 1])}
            keep = [i for i, r in enumerate(rows) if key(r) in ab and r["top10"]]   # full text really used, scored both ways
            Xa = matrix([ab[key(rows[i])] for i in keep], feats)
            so, sa = oof_both(X[keep], Xa, y[keep], g[keep])
            first_abs = float(np.quantile(sa, 0.70))
            F = sa >= first_abs
            print("abstract-only mode on %d citations: AUC %.3f (full text %.3f); first_cut_abstract %.3f; CHECK FIRST %.2f of them, %.2f of the bad ones (shared first_cut: %.2f, %.2f)"
                  % (len(keep), auc(sa, y[keep]), auc(so, y[keep]), first_abs, F.mean(), y[keep][F].sum() / y[keep].sum(),
                     (sa >= first).mean(), y[keep][sa >= first].sum() / y[keep].sum()))
        m, sd = X.mean(0), X.std(0) + 1e-9
        p = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        e = {"mean": m.tolist(), "sd": sd.tolist(), "w": lr((X - m) / sd, y).tolist()}
        # A real-paper sentence belongs to the pair it was measured on (ROADMAP "Real-paper check"): a refit keeps it, never adds it
        real = p.get("read_cut_note", "").partition(NOISY)[2]
        p.update(features=feats, inputs={"abstract": e, "top10": e}, fit_dir="%s results%s_*.json" % (job.as_posix(), tag), read_cut=round(cut, 3), first_cut=round(first, 3),
                 **({"first_cut_abstract": round(first_abs, 3)} if "--abstract-tag" in sys.argv else {}),
                 read_cut_note=("On %d human-labelled citations, cross-validated, CHECK FIRST held %d%% of the citations and %d%% of the "
                                "bad ones; with CHECK IF TIME, %d%% and %d%%. " + NOISY)
                               % (len(y), round(100 * (s >= first).mean()), round(100 * y[s >= first].sum() / y.sum()),
                                  round(100 * (s >= cut).mean()), round(100 * y[s >= cut].sum() / y.sum())) + real)
        path.write_text(json.dumps(p, indent=1), encoding="utf-8")
        print("saved to", path, "cut %.3f" % cut)
