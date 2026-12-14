# Reproducing the paper

`paper.qmd` and `supplement.qmd` are the paper and its supplement (Quarto: `quarto render paper/paper.qmd`). This
folder holds every result they report, without the papers' text, and the scripts that made them. There are two ways to
check a number:

1. **From the stored results** (no GPU, a few minutes): recompute every number and figure from `paper/data/`.
2. **From scratch**: download the datasets and rerun the pipeline and the models. The scripts are in `experiments/`.

All commands run from the repository's root, in the environment of the main README plus `pip install -r
paper/requirements.txt`.

## 1. From the stored results

```bash
python paper/paper_numbers.py                     # train + dev: AUCs, intervals, calibration, groups -> paper/numbers_e2e_20261110.json
PAPER_SPLITS=test python paper/paper_numbers.py paper/data/e2e_test_20261205   # the test split's one read
python paper/figures/score_rows.py                # Figure 2
python paper/figures/size_speed.py                # Figure 3
python paper/figures/scaling.py                   # Supplement S4: each model against d3-mini, paired intervals
PIPELINE_RUN=biorxiv python paper/figures/pipeline.py   # Figure 1, from pipeline_biorxiv_data.csv
```

Each script writes its numbers next to its figure (`paper/figures/*_data.csv`); they match the files in this
repository, on Windows and on Linux (checked 2026-12-13). On Linux the figures' PNG files differ in their bytes but
not in a pixel: the PNG compression library differs. The commands that set a variable are in bash form; in PowerShell set it first, `$env:PAPER_SPLITS="test"`
(and `Remove-Item Env:PAPER_SPLITS` after), or run them in Git Bash.

`paper/data/` has the same layout as the runs' own folders (`jobs/<run>/`), so a script's report step also runs on it:
copy `paper/data/<run>` to `jobs/<run>`.

| Folder | What it holds | In the paper |
|---|---|---|
| `e2e_20261110/` | Citation-Integrity train + dev, 2,225 citations: for each, its id, split, label (Sarol et al. 2024), the full-text status, every model's answer and score (`results<model>_<split>.json`), the generative models' stored replies, and times per citation (`timing/`) | Results, Figures 2 and 3, Supplement S2 and S4 |
| `e2e_test_20261205/` | The test split, 555 citations, read once: d3-mini with and without passages, the d3 27B, the comparison with RefVerifier | Results, Supplement S3 and S4 |
| `speed_biorxiv_20261124/run100_20261201/` | 100 bioRxiv preprints from start to report: per-preprint times and counts | Results, Figure 1 |
| `speed/` | d3-mini (20 citations) and the d3 27B (17) on the processor alone: seconds and tokens per citation | Methods and Discussion |
| `biorxiv_extract_val/` | Extraction scored on the held-out bioRxiv 10k validation split, per preprint | Supplement S1 |
| `biorxiv200_20261125/` | Fetching on 195 preprints, per preprint | Supplement S1 |
| `sciciteval_scores.json`, `scifact_scores.json`, `scitance_scores.json` | d3-mini's score on each benchmark item, by position or id | Supplement S3 |

Removed from the runs' files: the citing sentences, the reference entries, and the abstracts, passages and evidence
from the cited works. The citing sentences and labels are in Citation-Integrity (MIT licence); the cited works' text
comes from the public services or the datasets below.

## 2. From scratch

### Downloads (into `datasets/`, not redistributed here)

- **Citation-Integrity** (Sarol et al. 2024, MIT): clone `github.com/ScienceNLP-Lab/Citation-Integrity` into
  `datasets/Citation-Integrity/`, and unzip its `Data/annotations.zip` into `datasets/ci_annotations/`.
- **bioRxiv 10k** (Ecer et al. 2020, CC BY 4.0, Zenodo record 3873702): `biorxiv-10k-test-2000.zip` (md5
  `942cb97541b82440e74409e19e17d94d`) and `biorxiv-10k-validation-2000.zip` (md5 `83dbf0d9ee7da1617afc319a38fc07a7`),
  unzipped into `datasets/biorxiv10k/test2000/` and `validation2000/`.
- **SciCiteVal** (CC BY 4.0): Hugging Face `birdie0111/SciCiteVal` at revision
  `d0bcba167856c634237ee87afc564085ae3417b1`, `experiment_dataset.tsv` into `datasets/sciciteval/`.
- **SciFact** (CC BY-NC 2.0): `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`, its
  `data/claims_dev.jsonl` and `data/corpus.jsonl` into `datasets/scifact/data/`.
- **SCitance**: `github.com/larchlab/scitance`, `data/scitance/{train,dev,test,corpus}.jsonl` into `datasets/scitance/`.
- **RefVerifier's reproduction package** (Mocan et al. 2026, MIT), for the comparison on its test items and its
  results on the benchmarks: clone `github.com/stefaniamocan/refverifier-atiqser26` at commit
  `65fafe88a618b73283cacd89824353fbe0426131` into `datasets/refverifier-atiqser26/`.

### Models (into `llms/screen/`)

Pinned by revision, as the main README does for d3-mini. The cut-off and the calibration were fitted on these files.

| Model | File | Hugging Face repository, revision | SHA-256 |
|---|---|---|---|
| d3-mini | `d3mini/vllm-d3-mini-Q4_K_M.gguf` | `ggml-org/vllm-d3-mini-GGUF`, `e7230e2309c186c80182fbeed6fef70680b20c64` | `ab3d4378c268f7f3238a63607af40c0cb516e4482278b01c2f48e9d0698ce522` |
| d3-nano | `d3nano/vllm-d3-nano-Q8_0.gguf` | `ggml-org/vllm-d3-nano-GGUF`, `50dea2057df10c4b393559a155ab3bf0bc7532c6` | `4867d306fd22aec8c5ebd1851b7f1074f480702655e8000ceedf0c47c6a6f337` |
| d3-flash | `d3flash/vllm-d3-flash-Q4_K_M.gguf` | `ggml-org/vllm-d3-flash-GGUF`, `1307737011b75c2d1f389243484296d9d6c54a4f` | `b8753da41b5170a884528940e4403d1a6bdef78de674f11b22358aeceea7750f` |
| d3 27B | `d3_27b/d3-27B-Artemis-IQ4_XS.gguf` | `turintech/d3-27B-Artemis-GGUF`, `f5190161555e9296e381bb16e40bf753a27c39da` | `4ae3fc00c3f7e7475796263a2b2c6311d2090f07f1dbcae9a175faa215366568` |
| d3-edge | `d3edge/vllm-d3-edge-Q8_0.gguf` | `ggml-org/vllm-d3-edge-GGUF`, `e59a4bd76e00c243e08f01182f55fd1893142d95` | `bdffd3a44a2535d8672d3ca7cf110c61bf1fe95788a3d249f18b3310cc0f85cd` |
| d3-lite | `d3lite/vllm-d3-lite-Q8_0.gguf` | `ggml-org/vllm-d3-lite-GGUF`, `0d544132bc35075d6346013f56454ea6dc19e640` | `14e1d3ad398bdc245b5afe42e4e2a90e12b17fac699d3ab28c3b7632aaacc827` |

KnowLine 4B (PelaAI's KnowLine-4B-Gen5.5) and GLiDE 9B (`fastino/GLiDE-9B`) run in their makers' own code on PyTorch
(`experiments/loop/knowline_serve.py`, `experiments/loop/pilot_glide.py`). GLiDE 27B, Qwen3.8-2.4T and Claude Sonnet
5.5 are hosted services: they need your own key or subscription, and they cost money.

The paper's runs used llama.cpp build b12015 (ROCm) on an AMD RX 9070 XT, Windows 11. Times on other hardware differ,
and another backend moves the scores a little: llama.cpp's Linux CPU build against these runs, on one paper's 27
citations with the same input, by 0.007 on average and 0.023 at most (2026-12-13).

### The labelled citations (Results, Figures 2 and 3)

```bash
python experiments/citint/build_items.py                       # datasets/citint_items.json
python experiments/citint/fetch_citing.py                      # the citing papers from PMC's open data
python experiments/citint/extract_citing.py                    # their PDFs through CiteTriage's extraction
python experiments/citint/score_extract.py --split train --save jobs/e2e/extract_train.json   # and dev
python experiments/citint/end_to_end.py select jobs/e2e train  # and dev: the labelled citations CiteTriage extracted
python experiments/citint/end_to_end.py fetch jobs/e2e train   # abstracts and full texts from the public services
python experiments/citint/end_to_end.py score jobs/e2e train                                   # d3-mini on port 8083
python experiments/citint/end_to_end.py score jobs/e2e train http://127.0.0.1:8083 _abs abstract-only   # passages hidden
python experiments/citint/fit_one_question.py jobs/e2e "" --abstract-tag _abs --calibrate verdict_params_d3mini_entry.json
python experiments/citint/split_features.py jobs/e2e   # Figure 2's groups: where the evidence sits, the section
python paper/paper_numbers.py jobs/e2e
```

Start the model server first (`llama-server -m llms/screen/d3mini/vllm-d3-mini-Q4_K_M.gguf --port 8083 --parallel 4 -c
32768 -b 8192 -ub 8192`), or let `check_paper.py` start it once. The test split is the same with `test` and
`PAPER_SPLITS=test`; the paper's test read was made once, after the method was fixed.

Fetching again gives slightly different inputs: the public services change what they hold and answer. The paper's
inputs were fetched on 2026-11-10 (train + dev) and 2026-12-05 (test).

### Other models (Figure 3, Supplement S4)

On the same job, after d3-mini's run: each model reads the same claims, entries and passages.

```bash
python experiments/loop/big_e2e.py jobs/e2e _d3_flash llms/screen/d3flash/vllm-d3-flash-Q4_K_M.gguf   # any llama.cpp model
python experiments/loop/glide_e2e_compare.py jobs/e2e _d3_flash      # paired against d3-mini
python paper/figures/scaling.py
```

`big_e2e.py` with `PILOT_TIMES=FILE` also writes each citation's time (Figure 3's seconds). The generative models run
through `experiments/citint/openrouter_e2e.py`: `OR_VIA=llama` for Qwen3.8-27B on a local llama-server, OpenRouter for
Qwen3.8-2.4T (`OPENROUTER_API_KEY`), `OR_VIA=claude-code` for Sonnet; its docstring gives the settings.

### Speed (Figure 1)

```bash
python experiments/biorxiv/speed.py server
SPEED_SAMPLE=sample100.txt python experiments/biorxiv/speed.py run jobs/speed cold
python experiments/biorxiv/speed.py table jobs/speed
```

`sample100.txt` is the seeded draw of 100 preprints from bioRxiv 10k's test split. Each preprint starts with an empty
HTTP cache, so its time includes every lookup.

On the processor alone (the Discussion's d3-mini and d3 27B times):

```bash
python experiments/loop/speed_per_citation.py cpu 20 jobs/speed/per_citation_cpu.json
SPEED_PORT=8085 SPEED_SETTINGS=latency SPEED_MODEL=llms/screen/d3_27b/d3-27B-Artemis-IQ4_XS.gguf \
  SPEED_ARGS="-c 4096 -b 4096 -ub 4096" python experiments/loop/speed_per_citation.py cpu 20 out.json
```

The script reads the model inputs of an earlier labelled run (`jobs/loop_20261101/data_r1.json`), which hold the
papers' text and are not distributed; the stored times are in `paper/data/speed/`. The d3 27B needs about 15 GB of free
memory; its stored run stopped after 17 of the 20 citations, and its times are read from the server log.

### Supplement

- S1, extraction: `python experiments/biorxiv/score_extract.py --split validation`. Fetching: `python
  experiments/biorxiv/run200.py run`, then `python experiments/biorxiv/coverage.py jobs/biorxiv200_20261125`.
- S3: `python experiments/citint/sciciteval.py score` then `report`; `python experiments/citint/scifact.py score scifact`
  (or `scitance`) then `report`.
- S3, against RefVerifier on its Citation-Integrity test items (from the test read): `python experiments/citint/refverifier_test.py jobs/e2e_test`.
