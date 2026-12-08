# A grounded agentic framework for proteomics metadata extraction

Code, data, compact result tables and figures for the manuscript *A grounded
agentic framework for proteomics metadata extraction* (in preparation).

The framework reads the abstract, the Materials and Methods section and the
PRIDE project descriptor of a ProteomeXchange dataset. Three specialized agents
(biological, technical, experimental design) fill a fixed schema of 38 fields.
Each value carries its supporting evidence span and is normalized against
SDRF-Proteomics-supported ontologies. The output is an SDRF-Proteomics file.
Some folders and files use the framework's working name, HAMLET.

## Summary

| Category | Location | Description |
|---|---|---|
| Code | `framework/` | the extraction framework: agents, prompts, DocETL pipeline, ontology normalization (SapBERT, FAISS), validation, tests |
| Code | `scripts/` | SDRF benchmark runner, LLM judge, annotation merging, checksum tool |
| Workflows | `framework/slurm/`, `analyses/*/README.md` | cluster job scripts for extraction; ordered analysis scripts per figure (see [Workflow](#workflow)) |
| Data | `data/` | benchmark datasets, expert annotations, model outputs, LLM-judge inputs, ontology references |
| Data | Zenodo (DOI to be added), unpacked into `data/zenodo/` | production run on 1,737 PRIDE datasets, per-agent annotations of the 137 benchmark datasets, LLM-judge runs |
| Results | `analyses/*/results/` | compact tables behind every figure |
| Figures | `analyses/*/figures/` | manuscript and supplementary figures (PNG, SVG) |
| Manuscript | not in this repository | unpublished; a link will be added on publication |
| Supplements | `analyses/*/figures/` (`figureS*`), `docs/` | supplementary figures; data dictionary, provenance, data access statement, reproducibility report |
| Environment | `pyproject.toml`, `uv.lock` | pinned Python 3.11 environment |

## Repository layout

```
├── framework/      extraction framework (see framework/README.md)
│   └── slurm/      SLURM job scripts used on the cluster
├── analyses/       one folder per manuscript analysis: scripts/, results/, figures/
│   └── common/     shared plotting and provenance helpers
├── data/           input data tracked in git; data/zenodo/ for the Zenodo deposit
├── scripts/        stand-alone tools (benchmark, LLM judge, annotations, checksums)
├── docs/           data dictionary, provenance, data access, reproducibility report
├── outputs/        written by re-runs (not tracked): run manifests, benchmark output
├── CHECKSUMS.sha256  SHA-256 of all tracked data and result tables
├── pyproject.toml, uv.lock
└── LICENSE, NOTICE
```

## Manuscript figures

| Figure | Analysis | Folder |
|---|---|---|
| Fig. 1 | Agreement between expert annotators and models | `analyses/human_annotation/` |
| Fig. 2 | Framework schematic | not generated from code |
| Fig. 3a-e, Supp. Figs. 1-2 | Cumulative ablation (S0 to S5) | `analyses/cumulative_ablation/` |
| Fig. 3f | Six-model comparison | `analyses/six_model_comparison/` |
| Fig. 4, Supp. Fig. 4 | LLM judge: framework and manually curated SDRFs against the manuscript text | `analyses/llm_judge/` |
| Fig. 5, Supp. Fig. 3 | Manuscript text and PRIDE descriptor across 1,736 datasets | `analyses/pride_context_gain/` |

Output file names inside these folders follow an earlier figure numbering (for
example `analyses/cumulative_ablation/figures/figure2.png` is Fig. 3). The table
above gives the current numbering.

## Installation

Requirements: Linux or macOS, Python 3.11, [uv](https://docs.astral.sh/uv/).
One command installs the pinned environment from `uv.lock`:

```bash
git clone https://github.com/CompOmics/textmining.git
cd textmining
uv sync --frozen                 # add --extra judge to re-run the LLM judge
source .venv/bin/activate
```

Without uv, `pip install -r framework/requirements-frozen.txt` installs the main
pinned packages, but only `uv.lock` pins every transitive dependency.

Steps that score values against ontologies also need the ontology files and the
SapBERT model:

```bash
cd framework && python -m normalization.download && cd ..
```

## Workflow

The work has three stages. Each stage reads the output of the previous one, and
the outputs of stages 1 and 2 are shared, so any stage can be re-run on its own.

| Stage | What | How | Resources |
|---|---|---|---|
| 1. Extraction | LLM extraction of the 38 fields | `framework/` (`main.py`, `docetl_pipeline/run_docetl.py`), cluster jobs in `framework/slurm/` | GPU model server (see below) |
| 2. Scoring | compare extractions with the SDRF golden sets, Lin similarity, judge verdicts | `scripts/benchmark/`, `scripts/llm_judge/`, `analyses/*/scripts/{rescore,score,build_tables}*.py` | CPU; ontologies and SapBERT; OpenRouter for the judge |
| 3. Figures | draw every figure from `analyses/*/results/` | `analyses/*/scripts/draw_*.py` | CPU, about 80 s for all figures |

To redraw all figures from the tracked tables (stage 3):

```bash
export MPLBACKEND=Agg
python analyses/human_annotation/scripts/build_tables.py
python analyses/human_annotation/scripts/draw_figures.py
python analyses/cumulative_ablation/scripts/build_error_analysis.py
python analyses/cumulative_ablation/scripts/draw_figures.py
python analyses/cumulative_ablation/scripts/draw_precision_recall.py
python analyses/six_model_comparison/scripts/draw_six_models.py
python analyses/llm_judge/scripts/draw_figures.py
python analyses/pride_context_gain/scripts/draw_source_choice.py
python analyses/pride_context_gain/scripts/draw_figures.py
```

To recompute the tables (stage 2), follow the script order in each analysis
README. `analyses/llm_judge/scripts/build_tables.py` needs the Zenodo deposit.

To run the framework on new documents (stage 1):

```bash
cd framework
python main.py all --input /path/to/documents/
```

Extraction needs a model server with an OpenAI-compatible API. The manuscript
used the vLLM 0.27.1 OpenAI-compatible server (Apptainer image
`vllm-openai-v0.27.1.sif` in the job scripts) serving `Qwen/Qwen3.8-27B`
in BF16. Model configurations are in `framework/configs/`. The cluster scripts in
`framework/slurm/` expect `HAMLET_ROOT` to point to the folder that contains this
repository; their `#SBATCH` account and partition lines are specific to the cluster
used for the manuscript and must be adapted.

### Provenance

Every analysis script writes a run manifest to `outputs/run_manifests/` with the
command, timestamps, git commit, package versions and checksums of all inputs and
outputs (see `analyses/README.md`). Check the tracked data and tables with:

```bash
sha256sum -c CHECKSUMS.sha256
```

## Expected runtime and resources

| Step | Hardware | Time |
|---|---|---|
| Install (`uv sync --frozen`) | any | a few minutes on first install (PyTorch download, about 2 GB) |
| Redraw all figures | CPU | about 80 s |
| `human_annotation/scripts/build_tables.py` | CPU | about 20 s |
| Ontology download and index build | disk: about 0.5 GB ontologies, about 4 GB indices | about 10 min for the indices |
| Production extraction, 1,737 datasets | 8 jobs, each 1 NVIDIA B300 GPU, 32 CPU cores, 256 GB RAM | up to 6 h per job (SLURM limit) |
| Framework tests (`pytest`) | CPU | about 15 s |

## Data

Data in git are under `data/`; see [`data/README.md`](data/README.md),
[`docs/data_dictionary.md`](docs/data_dictionary.md) and
[`docs/provenance.md`](docs/provenance.md).

Large inputs and intermediate outputs will be deposited on Zenodo (DOI to be
added):

- the production run on 1,737 PRIDE datasets, raw and normalized;
- the per-agent annotations of the 137 benchmark datasets;
- the LLM-judge runs on the framework output and on the manually curated SDRFs.

Unpack the deposit into `data/zenodo/`. The scripts expect
`data/zenodo/annotations/`, `data/zenodo/llm_judge_results/sdrf_results/`,
`data/zenodo/llm_judge_results/hamlet_results/` and
`data/zenodo/train_test_annotations/`.

What is not shared and why: [`docs/data_access_statement.md`](docs/data_access_statement.md).

## Third-party components and constraints

| Component | Constraint |
|---|---|
| LLMs: Qwen3.8-27B, Gemma 4 31B, GLM-4.7, Llama 4 Scout (open weights) | used under their model licences; download from Hugging Face |
| GPT-5.4, Claude Opus 4.5, Gemini 3.5 Flash, Qwen 3.7 Max (commercial APIs) | need API accounts; outputs cannot be regenerated identically; the outputs used are in `data/model_outputs/six_models/` |
| LLM judge (Gemma 4 31B via OpenRouter) | needs `OPENROUTER_API_KEY` as an environment variable; never write the key into a tracked file |
| SapBERT (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) | downloaded from Hugging Face |
| Ontologies (UBERON, CL, CLO, Mondo, DOID, PSI-MS, NCBI Taxonomy, UNIMOD) | downloaded from their maintainers; versions change over time, so normalization can differ slightly on a new download |
| SDRF-Proteomics annotations | community annotations (bigbio `proteomics-sample-metadata`), redistributed under their licence |
| Manuscript texts | abstracts and Materials and Methods sections of the publications linked to the PRIDE datasets |
| vLLM server | version 0.27.1; Gemma 4 needs a Transformers pin, see `framework/docs/gemma4_runtime.md` |

## Troubleshooting and known issues

- **`ImportError: cannot import name 'BucketFullException'`**: `pyrate-limiter`
  4 is installed; DocETL 0.2.6 needs `pyrate-limiter<4`. `uv sync --frozen` installs the right version.
- **Normalization or scoring fails with missing ontology files**: run
  `python -m normalization.download` in `framework/`.
- **Semantic matcher competes with the LLM server for the GPU**: prefix scoring
  commands with `CUDA_VISIBLE_DEVICES=""`.
- **Gemma 4 fails to start in vLLM 0.27.1**: see `framework/docs/gemma4_runtime.md`.
- **Last digits of floats change between runs** in four `human_annotation`
  tables (at most 4.4e-16): sums run over Python sets. Rounded values do not change.
- **SVG files change on every run**: matplotlib writes random element IDs. Compare PNGs.
- **Figures differ by a few pixels across operating systems**: font rasterization.
- **Four framework tests fail** (`test_integration_agent.py::TestPRIDEToolMap`, two
  in `test_normalizer.py`); they predate the publication layout and are under review.
- **Cluster scripts do not run elsewhere**: `framework/slurm/*.sbatch` and the
  scripts listed as "kept as a record" in the analysis READMEs read cluster folders.

See [`docs/reproducibility_report.md`](docs/reproducibility_report.md) for the
last verification run.

## Maintainers and contact

<!-- TODO: add maintainer names and contact e-mail before publication -->
Maintainers: to be added.
CompOmics group, Ghent University and VIB, Belgium. Questions and bug reports:
open an issue on <https://github.com/CompOmics/textmining/issues>.

## Licence

Apache License 2.0, see `LICENSE`. Redistributions must keep the attribution in
`NOTICE`.

## Citation

To be added on publication.
