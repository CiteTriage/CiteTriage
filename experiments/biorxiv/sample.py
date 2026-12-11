"""Draw the seeded 30-paper sample of bioRxiv 10k's test split (ROADMAP 16) and extract its PDFs and XMLs.

    python experiments/biorxiv/sample.py

Paper ids are the zip's top-level folders, sorted; random.Random(SEED).sample(ids, N). Writes
experiments/biorxiv/sample30.txt and datasets/biorxiv10k/sample30/<id>/<id>.{pdf,xml}. Standard library only.
"""
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "datasets/biorxiv10k/biorxiv-10k-test-2000.zip"
OUT = ROOT / "datasets/biorxiv10k/sample30"
LIST = ROOT / "experiments/biorxiv/sample30.txt"
SEED, N = 20261124, 30

with zipfile.ZipFile(ZIP) as z:
    names = z.namelist()
    ids = sorted({n.split("/")[0] for n in names if "/" in n and n.split("/")[1]})
    sample = random.Random(SEED).sample(ids, N)
    LIST.write_text(f"# bioRxiv 10k test split: random.Random({SEED}).sample(sorted paper ids, {N}), "
                    f"{len(ids)} ids (experiments/biorxiv/sample.py)\n" + "\n".join(sample) + "\n", encoding="utf-8")
    for pid in sample:
        for n in names:
            if n.startswith(pid + "/") and not n.endswith("/"):
                z.extract(n, OUT)
print(f"{N} of {len(ids)} papers -> {OUT}")
