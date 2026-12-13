# CiteTriage

CiteTriage is a citation checker built around a decision model. It extracts the citations from a manuscript, finds the
cited works' abstracts and open-access full texts through free public services, and picks the passages of each cited
work closest to the citing sentence. A decision model of 4.5 billion parameters, d3-mini, then judges whether the
sentence claims more than the cited text shows, and CiteTriage ranks the manuscript's citations by that judgement. The
intended user is an author checking a manuscript before submission, who reads the list from the top and stops when the
citations stop being worth the time. d3-mini runs on the author's computer, where a draft stays private and scoring a
citation costs nothing.

The paper: TODO (preprint link). `paper/README.md` says how to reproduce its numbers.

## Accuracy

On 2,225 citations labelled by people in the Citation-Integrity dataset (Sarol et al. 2024), the AUC was 0.803, and
0.772 on the dataset's held-out test split. CiteTriage helps the user choose which citations to check; the user decides
which are wrong. A score comes without a justification: it does not say why a citation was flagged, and the passage
shown beside it is the user's only lead. The labels and the development are biomedical.

Citations of works it cannot find, or that have neither an abstract nor a full text, are not scored; the report lists
them apart as not checked, with the reason. Works without an open-access full text are read on the abstract alone,
unless you add them (`library/`, below). Scanned PDFs have no text to read.

## Requirements

- Python 3.12
- llama.cpp, build 11361 or newer (for the `/v1/systemone` endpoint); tested with builds 11580 and 12015.
- About 6 GB of graphics memory, on a GPU backend of llama.cpp. Tested on Windows with an AMD card (ROCm and Vulkan).
- Internet access for the reference lookups.

## Install

```bash
git clone https://github.com/CiteTriage/citetriage
cd citetriage
py -3.12 -m venv .venv            # Linux/macOS: python3.12 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### llama.cpp

CiteTriage starts `llama-server` itself. Get a build of 11361 or newer, for your graphics card:

- **Windows:** `winget install ggml.llamacpp` (a Vulkan build, which runs on AMD, NVIDIA and Intel cards) puts
  `llama-server` on PATH. Or download a zip from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
  (the paper's runs used [b12015](https://github.com/ggml-org/llama.cpp/releases/tag/b12015)): Vulkan, CUDA for NVIDIA
  or ROCm for AMD, and set `LLAMA_SERVER` to the `llama-server.exe` in it.
- **Linux, macOS:** `brew install llama.cpp`, or a release zip as above.

ROCm on Windows was about 40% faster than Vulkan on the author's AMD card, with the same scores. It needs AMD's HIP SDK
installed (CiteTriage finds it under Program Files, or set `ROCM_SDK` to its `bin` folder): without it the build
silently uses no GPU. A ROCm build unpacked to `llms/llamacpp-rocm-<build>/app/llama-server.exe` is used without
setting `LLAMA_SERVER`.

### The model

CiteTriage uses `vllm-d3-mini-Q4_K_M.gguf` (3.7 GB), ggml-org's conversion of d3-mini (vLLM Semantic Router team,
Apache-2.0). Download it to the default path:

```bash
curl -L --create-dirs -o llms/screen/d3mini/vllm-d3-mini-Q4_K_M.gguf \
  https://huggingface.co/ggml-org/vllm-d3-mini-GGUF/resolve/e7230e2309c186c80182fbeed6fef70680b20c64/vllm-d3-mini-Q4_K_M.gguf
```

SHA-256: `ab3d4378c268f7f3238a63607af40c0cb516e4482278b01c2f48e9d0698ce522`

CiteTriage checks this hash the first time it starts the model server on the file (a few seconds) and refuses a file
that does not match; a pass is recorded beside the file (`vllm-d3-mini-Q4_K_M.gguf.sha256`), so the check runs again
only if the file changes. To check it yourself: `certutil -hashfile llms\screen\d3mini\vllm-d3-mini-Q4_K_M.gguf SHA256`
on Windows, `sha256sum` on Linux, `shasum -a 256` on macOS.

The link names a revision: the file now on the repository's main branch (re-uploaded 2026-11-02) has the same weights
with one more header entry, so its hash differs. The cut-off and the calibration were fitted on this file. Stored
elsewhere, point `CITECHECK_MODEL` at it.

## Usage

```bash
python check_paper.py paper.pdf
```

The manuscript can be a PDF (a path or a URL), a Word .docx, Markdown, JATS XML, a PMCID or a DOI. This extracts the citations, starts `llama-server` (and stops it at exit), fetches the references, scores the citations
and prints a short summary: the counts, the report's path and one line per citation worth checking. With `--quiet` that
summary is all it prints, which suits a coding agent. To see one citation in full, with the abstract and every passage
the model read:

```bash
python report.py jobs/job_xxx --citation 12
```

The stages can also be run one at a time:

```bash
python citation_extract.py paper.pdf          # writes out_citations.json
python verify_citations.py out_citations.json # writes jobs/job_xxx/
python report.py jobs/job_xxx                 # rewrites report.md
python report.py jobs/job_xxx --compact       # prints the short summary
```

| Option | Environment | Meaning |
|---|---|---|
| `--llama-server PATH` | `LLAMA_SERVER` | The llama-server binary. Otherwise a ROCm build in `llms/`, then `llama-server` on PATH. |
| `--model PATH` | `CITECHECK_MODEL` | The GGUF to load. Default `llms/screen/d3mini/vllm-d3-mini-Q4_K_M.gguf`. |
| `--model-url URL` | | The model server, default `http://127.0.0.1:8083`. One already running there is used and left running. |
| `--quiet` | | Print only the summary. The progress stays in the job's `run.log`. |
| `--job DIR` | | Resume a job: finished citations are kept. |
| `--refs 17,18` | | Check only these reference numbers. |
| `--no-cache` | | Skip the HTTP cache (`http_cache.sqlite`, 30 days). |
| | `CITECHECK_EMAIL` | A contact address sent to Crossref, OpenAlex and Unpaywall (their polite pools). Or put it on the first line of `contact_email.txt`. |
| | `CITECHECK_OPENALEX_KEY` | An optional free OpenAlex key (or `openalex_key.txt`): a larger daily allowance. |
| | `ROCM_SDK` | AMD's HIP SDK `bin` folder, if it is not under Program Files. Without it a ROCm build silently sees no GPU. |

### Adding cited works by hand

A cited work that the free sources do not have can be put in `library/` as a PDF named by its DOI: lowercase, every
character other than `a-z 0-9 . ( ) -` replaced by `_`. The report's list of full texts to get gives each name. Rerun
with `--job` and only those citations are checked again. A file that is not the cited work (its title and DOI are
checked) is refused.

## Output

`jobs/job_xxx/`, in the current folder:

- `report.md`: the citations worth checking, highest score first and grouped by reference, with the passages the model
  read; then those not checked, with the reason; then those with no problem found, one line each.
- `citations/`: one JSON file per citation, with its score and what the model read. The fields named `kev...` hold
  the model's answers and inputs; the name is from the project's first decision model, Kev-4B.
- `refs/`, `fulltext/`: the fetched abstracts and full texts.
- `run.log`, `verify_summary.json`, `config.json`.

Only reference entries, DOIs and URLs leave your computer, sent to the sources above.

## The web page (early version)

A small web page shows the same list in a browser, one card per citing sentence:

```bash
pip install -r alpha/requirements.txt
python alpha/server.py --dev        # http://127.0.0.1:8001, no password, this computer only
```

Without `--dev` it asks for a shared password (the first line of `alpha/password.txt`, or `CITECHECK_PASSWORD`) and
listens on port 8000. `CITECHECK_PORT` sets another port; Ctrl+C stops it. It is an early version, built for a small test with known users: it is not hardened for the open
internet.

## The agent skill

`skills/cite-check/SKILL.md` lets a coding agent run CiteTriage on a paper and read the list with you.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

No network and no model are needed. The web page's tests are skipped unless its requirements
(`alpha/requirements.txt`) are installed.

## Reading the code

The comments record why things are as they are, with the measurements behind them. Some name development files
(`ROADMAP.md`, `TRIED.md`, `CLAUDE.md`, `docs/history/`, other experiment scripts) that stayed in the development
repository and are not here.

## Licence

AGPL-3.0 (the PDF reader, PyMuPDF, is AGPL-3.0). The d3-mini model is Apache-2.0.
