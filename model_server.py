"""
model_server.py — The llama.cpp server for the decision model: which binary and model to start, starting it (stopped
again at exit), waiting for it, and what a running one has loaded. verify_citations.run starts one only if nothing
answers at --model-url.
"""

import atexit
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import requests

import verdict

# ROCm is about 40% faster than Vulkan here with the same answers (ROADMAP "ROCm"), so a ROCm build in llms/ goes
# before llama-server on PATH. It needs AMD's HIP SDK on PATH: without it llama-server silently sees no GPU.
LOCAL_ROCM_BUILDS = Path(__file__).parent / "llms"
LOCAL_ROCM_GLOB = "llamacpp-rocm-*/app/llama-server.exe"

MIN_LLAMACPP_BUILD = 11361  # first with /v1/systemone


def _rocm_sdk() -> Optional[str]:
    """AMD's HIP SDK bin dir: $ROCM_SDK, else the newest install under Program Files."""
    if os.environ.get("ROCM_SDK"):
        return os.environ["ROCM_SDK"]
    if "ProgramFiles" not in os.environ:
        return None
    found = sorted(Path(os.environ["ProgramFiles"]).glob("AMD/ROCm/*/bin"))
    return str(found[-1]) if found else None


ROCM_SDK = _rocm_sdk()
if ROCM_SDK:
    os.environ["PATH"] = ROCM_SDK + os.pathsep + os.environ["PATH"]


def find_llama_server(given: str = None) -> Optional[str]:
    """The llama-server to start: --llama-server, $LLAMA_SERVER, a ROCm build in llms/ (only with its
    SDK), llama-server on PATH. None if there is none."""
    given = given or os.environ.get("LLAMA_SERVER")
    if given:
        return shutil.which(given)
    rocm = sorted(LOCAL_ROCM_BUILDS.glob(LOCAL_ROCM_GLOB))
    if rocm and ROCM_SDK:
        return str(rocm[-1])
    return shutil.which("llama-server")


def find_model(given: str = None, scorer: str = "stock") -> str:
    """The GGUF to load: --model, $CITECHECK_MODEL, the model the scores are fitted on, the default path in llms/."""
    paired = verdict.READOUT_MODEL if scorer == "readout" else verdict.params().get("model")
    return given or os.environ.get("CITECHECK_MODEL") or (str(Path(__file__).parent / paired) if paired else verdict.DEFAULT_MODEL)


def server_paths(llama_server: str = None, model: str = None, scorer: str = "stock") -> tuple:
    """(binary, model) to start the server with, or exit saying what to do."""
    binary = find_llama_server(llama_server)
    if not binary:
        wanted = llama_server or os.environ.get("LLAMA_SERVER")
        sys.exit((f"llama-server not found at {wanted} (--llama-server / LLAMA_SERVER).\n" if wanted else
                  "llama-server not found.\n") +
                 f"Install llama.cpp (build >= {MIN_LLAMACPP_BUILD}, for /v1/systemone) and put llama-server on PATH, "
                 "set LLAMA_SERVER to its full path, or pass --model-url for a server that is already running.")
    model = find_model(model, scorer)
    if not os.path.isfile(model):
        size, url, _ = verdict.DOWNLOADS.get(Path(model).name, verdict.DOWNLOADS[Path(verdict.DEFAULT_MODEL).name])
        sys.exit(f"Model not found: {model}\n"
                 f"Download it ({size}): curl -L --create-dirs -o \"{model}\" {url}\n"
                 "or set CITECHECK_MODEL to the file's path.")
    check_model_hash(model)
    return binary, model


def check_model_hash(model: str) -> None:
    """Exit unless a model file named in verdict.DOWNLOADS has the SHA-256 the cuts were fitted on. A file that
    passed is not hashed again while its size and time stay (MODEL.sha256 beside it records them)."""
    if Path(model).name not in verdict.DOWNLOADS:
        return
    import hashlib
    size, url, want = verdict.DOWNLOADS[Path(model).name]
    st = os.stat(model)
    stamp = Path(model + ".sha256")
    passed = f"{want} {st.st_size} {st.st_mtime_ns}"
    if stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == passed:
        return
    print(f"  → checking the model file's SHA-256 (once, {st.st_size / 1e9:.1f} GB)", flush=True)
    digest = hashlib.sha256()
    with open(model, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != want:
        sys.exit(f"The model file {model} is not the one CiteTriage was fitted on.\n"
                 f"SHA-256 {digest.hexdigest()}, expected {want}.\n"
                 f"A partial download, or a newer upload with another hash. Download the pinned file again:\n"
                 f"curl -L --create-dirs -o \"{model}\" {url}")
    stamp.write_text(passed + "\n", encoding="utf-8")


def server_running(url: str) -> bool:
    try:   # a local server accepts at once; Windows retries a refused connect for 2 s
        return requests.get(f"{url}/health", timeout=(0.5, 5)).json().get("status") == "ok"
    except Exception:
        return False


def llamacpp_start(url: str, binary: str, model: str, args: tuple, log_path: Path) -> None:
    """Start llama.cpp server, stopped again at exit, and wait up to 120s for it to be ready."""
    llamacpp_wait(url, llamacpp_launch(url, binary, model, args, log_path), log_path)


def llamacpp_launch(url: str, binary: str, model: str, args: tuple, log_path: Path):
    """Start llama.cpp server, stopped again at exit; llamacpp_wait waits for it (run() fetches meanwhile)."""
    import subprocess
    port = url.rstrip("/").rsplit(":", 1)[-1]
    print(f"  → starting llama.cpp on port {port}", flush=True)
    with open(log_path, "ab") as log:
        proc = subprocess.Popen([binary, "-m", model, "--port", port, "-ngl", "99", *args], stdout=log, stderr=log)
    atexit.register(llamacpp_stop, proc)
    return proc


def llamacpp_wait(url: str, proc, log_path: Path) -> None:
    """Wait up to 120 s for the started server to answer /health; exit, with its log's last lines, if it does not."""
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"  → llama.cpp FAILED (exit code {proc.returncode})")
            tail = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
            sys.exit(f"llama-server stopped while starting. Last lines of {log_path}:\n" + "\n".join(tail))
        try:
            r = requests.get(f"{url}/health", timeout=(0.5, 2))
            if r.json().get("status") == "ok":
                print("  → llama.cpp ready", flush=True)
                return
        except Exception:
            pass
        time.sleep(0.25)
    print("  → llama.cpp FAILED (timed out after 120s)")
    sys.exit(f"llama-server was not ready after 120 s: see {log_path}")


def llamacpp_stop(proc) -> None:
    proc.terminate()


def served_model(url: str) -> str:
    """Name of the model the server has loaded."""
    try:
        return Path(requests.get(f"{url}/v1/models", timeout=5).json()["data"][0]["id"]).stem
    except Exception:
        return "decision model"


def check_server(args, scorer: str) -> None:
    """Exit now, saying what to do, if the run could not get a server (args: verify_citations.add_options; scorer and
    pair as verify_citations.set_pair set them)."""
    if not server_running(args.model_url):
        server_paths(args.llama_server, args.model, scorer)
