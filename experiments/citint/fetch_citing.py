"""Download the Citation-Integrity citing papers (PDF, JATS XML, metadata) from PMC's open data.

Every annotated citing paper is in the PMC Open Access subset; its PMCID is in the annotation
file name (annotations/<split>/citations/<cited>/PMC…_n.json). Files come from the public S3
bucket pmc-oa-opendata (plain HTTPS, no key). Version 1 is taken: the annotations were made on
the text current in 2022–23, and later versions can differ.

Output (git-ignored): datasets/citint_citing/PMC….{pdf,xml,json} and manifest.json
(pmcid → split, version, files). Re-running skips files already on disk.

    python experiments/citint/fetch_citing.py [--workers 4] [--limit N]
"""
import argparse, glob, hashlib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets")
ANN = os.path.join(D, "ci_annotations", "annotations")
OUT = os.path.join(D, "citint_citing")
S3 = "https://pmc-oa-opendata.s3.amazonaws.com"
MAX_CONSECUTIVE_FAILS = 10

session = requests.Session()
lock = threading.Lock()
consecutive_fails = 0


def citing_ids():
    ids = {}
    for f in glob.glob(os.path.join(ANN, "*", "citations", "*", "PMC*_*.json")):
        split = os.path.relpath(f, ANN).split(os.sep)[0].lower()
        ids[os.path.basename(f).split("_")[0]] = split
    return ids


def get(url, **kw):
    for attempt in range(2):
        try:
            r = session.get(url, timeout=120, **kw)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError(f"failed twice: {url}")


def fetch(pmcid):
    r = get(S3, params={"list-type": "2", "prefix": pmcid + ".", "max-keys": "200"})
    keys = re.findall(r"<Key>([^<]+)</Key>", r.text) if r else []
    versions = sorted({k.split("/")[0] for k in keys}, key=lambda v: int(v.split(".")[1]))
    if not versions:
        return {"status": "not_in_bucket"}
    v = next((v for v in versions if f"{v}/{v}.pdf" in keys), versions[0])
    files = {}
    meta = get(f"{S3}/{v}/{v}.json")
    meta = meta.json() if meta else {}
    for ext in ("pdf", "xml", "json"):
        if f"{v}/{v}.{ext}" not in keys:
            continue
        path = os.path.join(OUT, f"{pmcid}.{ext}")
        if not os.path.exists(path):
            body = json.dumps(meta).encode() if ext == "json" else get(f"{S3}/{v}/{v}.{ext}").content
            md5 = re.search(r"md5=([0-9a-f]{32})", meta.get(f"{ext}_url") or "")
            if md5 and hashlib.md5(body).hexdigest() != md5.group(1):
                raise RuntimeError(f"{pmcid}.{ext}: md5 mismatch")
            if ext == "pdf" and not body.startswith(b"%PDF"):
                raise RuntimeError(f"{pmcid}.pdf: not a PDF")
            with open(path + ".part", "wb") as f:
                f.write(body)
            os.replace(path + ".part", path)
        files[ext] = os.path.getsize(path)
    return {"status": "ok" if "pdf" in files else "no_pdf", "version": v, "versions": len(versions),
            "files": files, "license": meta.get("license_code"), "is_manuscript": meta.get("is_manuscript")}


def main():
    global consecutive_fails
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ids = citing_ids()
    todo = sorted(ids)[: args.limit]
    mpath = os.path.join(OUT, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    print(f"{len(todo)} citing papers, {sum(1 for p in todo if manifest.get(p, {}).get('status') == 'ok')} "
          f"already ok", flush=True)

    t0, done, mb, counts = time.time(), 0, 0.0, {}
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fetch, p): p for p in todo}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                rec = fut.result()
                consecutive_fails = 0
            except Exception as e:
                rec = {"status": "error", "error": str(e)}
                consecutive_fails += 1
                print(f"ERROR {p}: {e}", flush=True)
            rec["split"] = ids[p]
            manifest[p] = rec
            done += 1
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            mb += sum(rec.get("files", {}).values()) / 1e6
            if done % 100 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"PROGRESS {done}/{len(todo)} {counts} {mb:.0f} MB {el/60:.1f} min, "
                      f"eta {el / done * (len(todo) - done) / 60:.1f} min", flush=True)
                json.dump(manifest, open(mpath, "w"), indent=1)
            if consecutive_fails >= MAX_CONSECUTIVE_FAILS:
                print(f"ABORT: {consecutive_fails} failures in a row", flush=True)
                json.dump(manifest, open(mpath, "w"), indent=1)
                pool.shutdown(cancel_futures=True)
                sys.exit(1)
    json.dump(manifest, open(mpath, "w"), indent=1)
    print(f"DONE {counts} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
