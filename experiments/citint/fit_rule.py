"""Fit Kev-4B rule thresholds on human labels (one split) and score them on another.

    python experiments/citint/fit_rule.py <fit_dir> <eval_dir> [cond ...]   # default: all kev_*.json in fit_dir

Each dir holds tune.py outputs kev_<cond>.json (from inputs.py's blind_<cond>.json). Rule, in
Sarol's 3 classes:
  methods_claimonly >= tm  → ACCURATE (set aside as a methods citation, hidden like SKIP)
  same_topic < tt          → IRRELEVANT
  states >= ts             → ACCURATE
  otherwise                → NOT_ACCURATE
A citation is flagged when the verdict is not ACCURATE; positive class = Sarol label not ACCURATE
(the same split as baseline.py's binary()). Thresholds are searched over score quantiles of the
fit split, with "off" settings for tm and tt, under two objectives:
  ffr10   most inaccurate citations flagged with false-flag rate <= 0.10 (ROADMAP goal 1)
  macro3  Sarol 3-way macro-F1 (their MultiVerS: 0.52)
"train CV" = 5 folds grouped by cited paper, each fold scored with thresholds fitted on the rest.
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ITEMS = {i["id"]: i for i in json.load(open(os.path.join(ROOT, "datasets", "citint_items.json"), encoding="utf-8"))["items"]}
CLS = ["ACCURATE", "NOT_ACCURATE", "IRRELEVANT"]
QS = ["methods_claimonly", "same_topic", "states", "overstates", "wrong_doc"]


def load(path):
    K = json.load(open(path, encoding="utf-8"))
    ids = sorted(K)
    return {"ref": np.array([ITEMS[i]["ref_id"] for i in ids]),
            "gold": np.array([CLS.index(ITEMS[i]["label_sarol"]) for i in ids]),
            **{q: np.array([K[i][q] for i in ids]) for q in QS}}


def take(d, mask):
    return {k: v[mask] for k, v in d.items()}


def grid(d):
    qs = lambda x: np.unique(np.quantile(x, np.linspace(0.02, 0.98, 25)))
    return np.append(qs(d["methods_claimonly"]), np.inf), np.append(0.0, qs(d["same_topic"])), qs(d["states"])


def predict(d, tm, tt, ts):
    """Verdicts for every ts at once: (len(ts), n) array of CLS indices."""
    skip = d["methods_claimonly"] >= tm
    irr = ~skip & (d["same_topic"] < tt)
    acc = skip | (~irr & (d["states"][None, :] >= np.asarray(ts)[:, None]))
    return np.where(acc, 0, np.where(irr, 2, 1))


def counts(pred, gold):
    """Per row of pred: tp fp fn tn for the flag, and the 3x3 confusion (gold, pred)."""
    flag, pos = pred != 0, gold != 0
    b = np.stack([(flag & pos).sum(-1), (flag & ~pos).sum(-1), (~flag & pos).sum(-1), (~flag & ~pos).sum(-1)], -1)
    conf = np.stack([np.stack([((gold == g) & (pred == p)).sum(-1) for p in range(3)], -1) for g in range(3)], -2)
    return b, conf


def macro3(conf):
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    f1 = 2 * tp / np.maximum(1, conf.sum(-1) + conf.sum(-2))
    return f1[..., [c for c in range(3) if conf[..., c, :].sum() > 0]].mean(-1)


def objective(b, conf, name):
    if name == "macro3":
        return macro3(conf)
    rec, ffr = b[..., 0] / np.maximum(1, b[..., 0] + b[..., 2]), b[..., 1] / np.maximum(1, b[..., 1] + b[..., 3])
    return np.where(ffr <= 0.10, rec - 1e-3 * ffr, -1.0)


def fit(d, name):
    best = (-np.inf, None)
    G_tm, G_tt, G_ts = grid(d)
    for tm in G_tm:
        for tt in G_tt:
            b, conf = counts(predict(d, tm, tt, G_ts), d["gold"])
            s = objective(b, conf, name)
            j = int(s.argmax())
            if s[j] > best[0]:
                best = (s[j], (tm, tt, G_ts[j]))
    return best[1]


def line(b, conf):
    tp, fp, fn, tn = b
    f1 = lambda a, x, y: 2 * a / (2 * a + x + y) if a else 0.0
    return "flag recall %3d/%3d (%.2f)  precision %.2f  false-flag %3d/%3d (%.2f)  binary-F1 %.2f  3-way macro-F1 %.2f" % (
        tp, tp + fn, tp / max(1, tp + fn), tp / max(1, tp + fp), fp, fp + tn, fp / max(1, fp + tn),
        (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2, macro3(conf))


def auc(x, pos):
    P, N = x[pos], x[~pos]
    if not len(P) or not len(N):
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([P, N]))) + 1.0  # ties are rare in continuous scores
    return (r[:len(P)].sum() - len(P) * (len(P) + 1) / 2) / (len(P) * len(N))


def main(fit_dir, eval_dir, conds):
    for cond in conds:
        tr, ev = load(os.path.join(fit_dir, "kev_%s.json" % cond)), load(os.path.join(eval_dir, "kev_%s.json" % cond))
        print("\n== %s   fit n=%d (%d papers)   eval n=%d" % (cond, len(tr["gold"]), len(set(tr["ref"])), len(ev["gold"])))
        print("  AUC for ACCURATE (fit split): " + "  ".join("%s %.2f" % (q, auc(tr[q], tr["gold"] == 0)) for q in QS))
        refs = sorted(set(tr["ref"]))
        fold = np.array([refs.index(r) % 5 for r in tr["ref"]])
        for name in ("ffr10", "macro3"):
            cv_b, cv_c = np.zeros(4, int), np.zeros((3, 3), int)
            for f in range(5):
                p = fit(take(tr, fold != f), name)
                held = take(tr, fold == f)
                b, c = counts(predict(held, p[0], p[1], [p[2]]), held["gold"])
                cv_b, cv_c = cv_b + b[0], cv_c + c[0]
            p = fit(tr, name)
            print("  objective %-6s thresholds tm %.3f  tt %.3f  ts %.3f" % (name, *p))
            print("    fit CV  " + line(cv_b, cv_c))
            b, c = counts(predict(ev, p[0], p[1], [p[2]]), ev["gold"])
            print("    eval    " + line(b[0], c[0]))
            print("    eval confusion (rows gold, cols verdict; %s): %s" % ("/".join(x[:6] for x in CLS), c[0].tolist()))


if __name__ == "__main__":
    fit_dir, eval_dir = sys.argv[1], sys.argv[2]
    conds = sys.argv[3:] or sorted(os.path.basename(p)[4:-5] for p in glob.glob(os.path.join(fit_dir, "kev_*.json")))
    main(fit_dir, eval_dir, conds)
