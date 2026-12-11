"""d3-mini against RefVerifier on its Citation-Integrity test items, from the test split's one read (2026-12-05).

    .venv/Scripts/python experiments/citint/refverifier_test.py [jobs/e2e_test_20261205]

RefVerifier's 100 test items (`runs/stage4/sweep/<setup>/stage34_examples.csv`) are matched to the end_to_end job's
scored citations. For each RefVerifier setup, its flags are counted (lenient: NEI or Not Supported; strict: anything
but Supported), and our scores flag the same number of the same citations, highest first; bad = not ACCURATE in
Sarol's labels. The October 2026 table (Kev-4B, `docs/history/roadmap_log_to_20261102.md` "RefVerifier on our
measure") counted the same way.
"""
import csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import end_to_end as E  # noqa: E402
import reads as R  # noqa: E402

JOB = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "jobs/e2e_test_20261205")
SWEEP = ROOT / "datasets/refverifier-atiqser26/runs/stage4/sweep"
SETUPS = [("terra_medium", "verdict_located", "lenient", "gpt-5.6-terra medium, retrieved"),
          ("nano_low", "verdict_located", "lenient", "gpt-5.4-nano low, retrieved"),
          ("terra_medium", "verdict_located", "strict", "gpt-5.6-terra medium, retrieved"),
          ("mini", "verdict_full", "strict", "gpt-5.4-mini, whole paper"),
          ("nemotron", "verdict_full", "strict", "Nemotron, whole paper")]


def flags(v, mode):
    return v in ("NEI", "Not Supported") if mode == "lenient" else v != "Supported"


by_key = E.items_by_key()
ours = {}
for r in R.load(JOB, "", ("test",)):
    item = by_key.get((int(r["cited"].split("_")[0]), " ".join(r["paragraph"].split()), r["label"]))
    if item:
        ours[item["id"]] = (r["v"]["kev"]["overstates"], r["y"])
out = {"job": str(JOB.relative_to(ROOT)), "setups": []}
for setup, col, mode, name in SETUPS:
    rv = {x["example_id"]: x[col] for x in csv.DictReader(open(SWEEP / setup / "stage34_examples.csv", encoding="utf-8"))
          if x["dataset"] == "citationintegrity"}
    ids = sorted(i for i in rv if i in ours)
    s = np.array([ours[i][0] for i in ids]); y = np.array([ours[i][1] for i in ids])
    f = np.array([flags(rv[i], mode) for i in ids])
    k = int(f.sum()); top = np.argsort(-s, kind="stable")[:k]
    row = {"setup": name, "mode": mode, "items": len(ids), "bad": int(y.sum()), "read": k,
           "refverifier_caught": int(y[f].sum()), "ours_caught": int(y[top].sum())}
    out["setups"].append(row)
    print("%-34s %-8s read %2d of %d (%d bad)  RefVerifier %2d  ours %2d" % (
        name, mode, k, len(ids), y.sum(), row["refverifier_caught"], row["ours_caught"]))
out["auc_on_items"] = R.auc(s, y)
print("our AUC on these items %.3f" % out["auc_on_items"])
json.dump(out, open(JOB / "refverifier_test.json", "w"), indent=1)
