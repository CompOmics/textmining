# Data and materials access statement

## What is shared

- All code: the extraction framework, the benchmark and LLM-judge scripts, and
  the scripts behind every table and figure.
- All prompts and model configurations (`framework/docetl_pipeline/`,
  `framework/configs/`, `analyses/cumulative_ablation/config/`).
- The computational environment (`pyproject.toml`, `uv.lock`) and the cluster
  job scripts (`framework/slurm/`).
- Benchmark data: SDRF-Proteomics annotations, manuscript texts and golden sets
  of 137 PRIDE datasets (`data/benchmark/`).
- Expert annotations of 27 open-access manuscripts under pseudonymous annotator
  IDs (`data/human_annotation/`).
- All model outputs used in the benchmark analyses (`data/model_outputs/`).
- Compact result tables for every figure (`analyses/*/results/`).
- Large data on Zenodo (DOI to be added): the production run on 1,737 PRIDE
  datasets, the per-agent annotations of the 137 benchmark datasets, and the
  LLM-judge runs.

## What is not shared, and why

| Material | Reason | What is shared instead |
|---|---|---|
| Real names of the expert annotators | privacy of the annotators | annotations under `Annotator1` to `Annotator8` and `SingleHuman`; the key is held by the authors |
| Manuscript draft | unpublished, under embargo until publication | the published article, once available |
| Exact regeneration of commercial-model outputs (GPT, Claude, Gemini) | the providers do not guarantee deterministic or permanently available models | the outputs themselves (`data/model_outputs/six_models/`) and the prompts |
| Ontology files | redistributed by their maintainers; versions change | `framework/normalization/download.py` downloads them |

## Access requests

Questions about the data, and requests for material that is not public, go to the
maintainers listed in the README, or to an issue on the GitHub repository.

## Transparency for restricted parts

- The analysis code runs on the shared pseudonymous annotations exactly as it
  ran on the original files; only folder names changed.
- Variable definitions: `docs/data_dictionary.md`.
- Raw and derived data, and how each derived file was made: `docs/provenance.md`.
