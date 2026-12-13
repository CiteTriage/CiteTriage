"""llama-server resolution and lifetime in model_server.py, and the pair verify_citations.py runs with (no server is
started)."""

import argparse
import atexit
import json
import os
import stat

import pytest

import model_server as ms
import verify_citations as vc


def _exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """No configuration and nothing on PATH; a ROCm build dir that tests can fill."""
    monkeypatch.delenv("LLAMA_SERVER", raising=False)
    monkeypatch.delenv("CITECHECK_MODEL", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(ms, "ROCM_SDK", None)
    monkeypatch.setattr(ms, "LOCAL_ROCM_BUILDS", tmp_path / "llms")
    return tmp_path


def _on_path(machine):
    return _exe(machine / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))


def _rocm(machine, monkeypatch, sdk=True):
    if sdk:
        monkeypatch.setattr(ms, "ROCM_SDK", str(machine / "sdk"))
    return _exe(machine / "llms" / "llamacpp-rocm-b1" / "app" / "llama-server.exe")


def test_nothing_found(machine):
    assert ms.find_llama_server() is None


def test_path(machine):
    binary = _on_path(machine)
    assert ms.find_llama_server().lower() == str(binary).lower()


def test_env_beats_rocm_and_path(machine, monkeypatch):
    _on_path(machine)
    _rocm(machine, monkeypatch)
    env = _exe(machine / "other" / "llama-server.exe")
    monkeypatch.setenv("LLAMA_SERVER", str(env))
    assert ms.find_llama_server().lower() == str(env).lower()


def test_flag_beats_env(machine, monkeypatch):
    flag = _exe(machine / "flag" / "llama-server.exe")
    monkeypatch.setenv("LLAMA_SERVER", str(_exe(machine / "other" / "llama-server.exe")))
    assert ms.find_llama_server(str(flag)).lower() == str(flag).lower()


def test_rocm_beats_path(machine, monkeypatch):
    _on_path(machine)
    rocm = _rocm(machine, monkeypatch)
    assert ms.find_llama_server().lower() == str(rocm).lower()


def test_rocm_build_without_sdk_is_skipped(machine, monkeypatch):
    path = _on_path(machine)
    _rocm(machine, monkeypatch, sdk=False)
    assert ms.find_llama_server().lower() == str(path).lower()


def test_rocm_sdk_env_then_program_files(tmp_path, monkeypatch):
    monkeypatch.setenv("ROCM_SDK", "D:/sdk")
    assert ms._rocm_sdk() == "D:/sdk"
    monkeypatch.delenv("ROCM_SDK")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    assert ms._rocm_sdk() is None
    for version in ("7.1", "7.2"):
        (tmp_path / "AMD" / "ROCm" / version / "bin").mkdir(parents=True)
    assert ms._rocm_sdk() == str(tmp_path / "AMD" / "ROCm" / "7.2" / "bin")


def test_model_order(machine, monkeypatch):
    assert ms.find_model() == vc.verdict.DEFAULT_MODEL
    monkeypatch.setenv("CITECHECK_MODEL", "env.gguf")
    assert ms.find_model() == "env.gguf"
    assert ms.find_model("flag.gguf") == "flag.gguf"


def test_missing_binary_says_what_to_do(machine):
    with pytest.raises(SystemExit) as e:
        ms.server_paths()
    assert "LLAMA_SERVER" in str(e.value) and "--model-url" in str(e.value)


def test_missing_binary_names_the_given_path(machine, monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER", str(machine / "nope"))
    with pytest.raises(SystemExit) as e:
        ms.server_paths()
    assert str(machine / "nope") in str(e.value)


def test_missing_model_says_what_to_do(machine, monkeypatch):
    _on_path(machine)
    monkeypatch.setenv("CITECHECK_MODEL", str(machine / "nope.gguf"))
    with pytest.raises(SystemExit) as e:
        ms.server_paths()
    assert "nope.gguf" in str(e.value) and "huggingface.co/ggml-org/vllm-d3-mini-GGUF" in str(e.value)


def test_missing_d3_nano_names_its_own_download(machine, monkeypatch):
    _on_path(machine)
    monkeypatch.setenv("CITECHECK_MODEL", str(machine / "vllm-d3-nano-Q8_0.gguf"))
    with pytest.raises(SystemExit) as e:
        ms.server_paths()
    assert "(2.6 GB)" in str(e.value) and "vllm-d3-nano-GGUF" in str(e.value)


def test_default_pair_is_d3_mini():
    assert vc.verdict.PARAMS_PATH.name == "verdict_params_d3mini_entry.json"
    assert ms.find_model() == vc.verdict.DEFAULT_MODEL


def test_both_pair_files_name_their_model():
    root = vc.verdict.PARAMS_PATH.parent
    model = {f: json.loads((root / f).read_text(encoding="utf-8"))["model"] for f in ("verdict_params.json", "verdict_params_d3mini.json", "verdict_params_d3mini_one_question.json",
                                                                               "verdict_params_d3mini_entry.json")}
    assert "nano" in model["verdict_params.json"] and "mini" in model["verdict_params_d3mini.json"]
    assert model["verdict_params_d3mini.json"] == model["verdict_params_d3mini_one_question.json"] == model["verdict_params_d3mini_entry.json"]


def test_readout_loads_the_model_it_was_fitted_on(machine):
    assert ms.find_model(scorer="readout") == vc.verdict.READOUT_MODEL


def _resume(tmp_path, **config):
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return argparse.Namespace(job=str(tmp_path), scorer="stock")


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setattr(vc, "SCORER", "stock")
    monkeypatch.setattr(vc.verdict, "PARAMS_PATH", vc.verdict.PARAMS_PATH)
    monkeypatch.setattr(vc.verdict, "_params", None)


def test_resumed_job_keeps_its_pair(machine, tmp_path, pair):
    vc.set_pair(_resume(tmp_path, scorer="stock", params="verdict_params.json"))
    assert vc.verdict.PARAMS_PATH.name == "verdict_params.json"
    assert "nano" in ms.find_model()


def test_job_older_than_the_pair_file_is_d3_nano(machine, tmp_path, pair):
    vc.set_pair(_resume(tmp_path, scorer="readout"))
    assert vc.SCORER == "readout" and vc.verdict.PARAMS_PATH.name == "verdict_params.json"


def test_new_job_takes_the_flag(machine, pair):
    vc.set_pair(argparse.Namespace(job=None, scorer="readout"))
    assert vc.SCORER == "readout" and vc.verdict.PARAMS_PATH.name == "verdict_params_d3mini_entry.json"


def test_paths_found(machine, monkeypatch):
    binary = _on_path(machine)
    model = machine / "m.gguf"
    model.write_text("")
    monkeypatch.setenv("CITECHECK_MODEL", str(model))
    found = ms.server_paths()
    assert found[0].lower() == str(binary).lower() and found[1] == str(model)


def test_model_hash_checked_once(tmp_path, monkeypatch):
    import hashlib
    model = tmp_path / "vllm-d3-mini-Q4_K_M.gguf"
    model.write_bytes(b"weights")
    size, url, _ = ms.verdict.DOWNLOADS[model.name]
    monkeypatch.setitem(ms.verdict.DOWNLOADS, model.name, (size, url, hashlib.sha256(b"weights").hexdigest()))
    ms.check_model_hash(str(model))
    assert (tmp_path / (model.name + ".sha256")).is_file()
    monkeypatch.setattr(hashlib, "sha256", None)   # the record beside it: not hashed again
    ms.check_model_hash(str(model))


def test_wrong_model_file_says_what_to_do(tmp_path, capsys):
    model = tmp_path / "vllm-d3-mini-Q4_K_M.gguf"
    model.write_bytes(b"half a download")
    with pytest.raises(SystemExit) as e:
        ms.check_model_hash(str(model))
    assert "not the one CiteTriage was fitted on" in str(e.value) and "e7230e23" in str(e.value)
    assert not (tmp_path / (model.name + ".sha256")).exists()
    ms.check_model_hash(str(tmp_path / "other.gguf"))   # a file of another name is not checked


class FakeServer:
    """What subprocess.Popen returns for llama-server; exits at once if returncode is set."""
    def __init__(self, returncode=None):
        self.returncode = returncode
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True


def _popen(monkeypatch, proc):
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: proc)
    stops = []
    monkeypatch.setattr(atexit, "register", lambda f, *a: stops.append((f, a)))
    return stops


def test_started_server_is_stopped_at_exit(tmp_path, monkeypatch):
    proc = FakeServer()
    stops = _popen(monkeypatch, proc)
    monkeypatch.setattr(ms.requests, "get", lambda *a, **k: type("R", (), {"json": lambda s: {"status": "ok"}})())
    ms.llamacpp_start("http://localhost:8084", "llama-server", "m.gguf", (), tmp_path / "server.log")
    assert stops == [(ms.llamacpp_stop, (proc,))]
    ms.llamacpp_stop(proc)
    assert proc.terminated


def test_server_dying_at_start_shows_its_log(tmp_path, monkeypatch):
    _popen(monkeypatch, FakeServer(returncode=1))
    log = tmp_path / "server.log"
    log.write_text("error: failed to load model")
    with pytest.raises(SystemExit) as e:
        ms.llamacpp_start("http://localhost:8084", "llama-server", "m.gguf", (), log)
    assert "failed to load model" in str(e.value)


def test_running_server_is_used_and_left_running(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ms, "server_running", lambda url: True)
    monkeypatch.setattr(ms, "served_model", lambda url: "vllm-d3-nano-Q8_0")
    monkeypatch.setattr(vc.sys, "stdout", vc.sys.stdout)  # run() tees it; restored after the test
    def never(*a):
        raise AssertionError("a running server must not be replaced")
    monkeypatch.setattr(ms, "llamacpp_launch", never)
    monkeypatch.setattr(ms, "server_paths", never)
    stops = []
    monkeypatch.setattr(atexit, "register", lambda f, *a: stops.append(f))
    (tmp_path / "in.json").write_text(json.dumps({"refs": {}, "citations": []}))
    parser = argparse.ArgumentParser()
    vc.add_options(parser)
    args = parser.parse_args(["--no-cache"])
    args.citations_json = "in.json"
    report = vc.run(args)
    assert stops == []
    assert json.loads((report.parent / "config.json").read_text())["checker_model"] == "vllm-d3-nano-Q8_0 (verdict.py)"
    assert "WARNING: the running server has vllm-d3-nano-Q8_0" in (report.parent / "run.log").read_text(encoding="utf-8")


def _two_runs(tmp_path, monkeypatch):
    """A job run once on the abstract, then again after a PDF for ref 1 was saved in library/."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ms, "server_running", lambda url: True)
    monkeypatch.setattr(ms, "served_model", lambda url: "vllm-d3-mini-Q4_K_M")
    monkeypatch.setattr(vc.sys, "stdout", vc.sys.stdout)  # run() tees it; restored after the test
    monkeypatch.setattr(atexit, "register", lambda f, *a: None)
    monkeypatch.setattr(vc.fetch_papers, "prefill", lambda entries, **kw: None)
    monkeypatch.setattr(vc, "_prefetch", lambda n, job, refs: {"status": "found"})
    run = {"pdf": False}
    def scored(i, c, job, refs, ref, url):
        pdf = run["pdf"] and c["ref_number"] == 1
        return {"citation_index": i, "ref_number": c["ref_number"], "claim": c["claim"], "verdict": "SCORED",
                "flag_score": 0.1 if pdf else 0.9, "source": "abstract+full_text" if pdf else "abstract",
                "full_text_source": "library" if pdf else None, "skipped": False, "skip_reason": None,
                "kev": {"overstates": 0.1 if pdf else 0.9}}
    monkeypatch.setattr(vc, "verify_citation", scored)
    monkeypatch.setattr(vc, "_new_in_library", lambda n, job, refs, source: run["pdf"] and n == 1 and source != "library")
    (tmp_path / "in.json").write_text(json.dumps({"refs": {"1": {"doi": "10.1/a"}, "2": {"doi": "10.1/b"}},
                                                  "citations": [{"ref_number": 1, "claim": "A [1]."}, {"ref_number": 2, "claim": "B [2]."}]}))
    parser = argparse.ArgumentParser()
    vc.add_options(parser)
    args = parser.parse_args(["--no-cache"])
    args.citations_json = "in.json"
    job = vc.run(args).parent
    run["pdf"], args.job = True, str(job)
    vc.run(args)
    return job


def test_rechecked_citation_keeps_what_it_had_before(tmp_path, monkeypatch):
    job = _two_runs(tmp_path, monkeypatch)
    a, b = (json.loads((job / "citations" / f).read_text()) for f in ("000_ref001.json", "001_ref002.json"))
    assert a["flag_score"] == 0.1 and a["before_library"] == {"flag_score": 0.9, "source": "abstract", "skipped": False, "skip_reason": None}
    assert b["flag_score"] == 0.9 and "before_library" not in b   # not redone
    text = (job / "report.md").read_text(encoding="utf-8")
    assert "## Checked again with library/ PDFs (1)" in text
    assert "- Citation 1 · 78% CHECK (checked on abstract only) → 3% NO PROBLEM FOUND (checked on the full text) · A [1]." in text   # chances
    assert "checked again with its PDF (was 78%, CHECK, checked on abstract only)" in text   # also in its own place
