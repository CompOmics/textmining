# Provenance: raw and derived data

This file states which data in the repository are raw (taken from an outside
source, not changed) and which are derived (produced by code in this repository),
and how each derived file was made. Column-level descriptions are in
[`data_dictionary.md`](data_dictionary.md).

## Raw data (external sources)

| Data | Source | Location |
|---|---|---|
| SDRF-Proteomics annotations of 137 PRIDE datasets | community SDRF files (bigbio `proteomics-sample-metadata` on GitHub), collected with `scripts/benchmark/setup_benchmark.py` | `data/benchmark/{train,test}_set/<PXD>/<PXD>.sdrf.tsv`, `data/llm_judge_inputs/` |
| Manuscript text (abstract, Materials and Methods) of the benchmark datasets | publications linked to the PRIDE datasets | `data/benchmark/{train,test}_set/<PXD>/manuscript.txt`, `data/llm_judge_inputs/` |
| Manuscript text of the 27 EuBIC-MS annotation papers | open-access articles (PubMed Central) | `data/human_annotation/pmc_abstract_methods_nosubheadings/` |
| Expert annotations of the 27 papers | EuBIC-MS annotation effort (brat); annotator names replaced by `Annotator1` to `Annotator8` | `data/human_annotation/{SingleHuman,MultiHuman,HarmonizedHuman}/` |
| PRIDE project descriptors | PRIDE Archive | input of the production run (Zenodo) |
| Ontologies (UBERON, CL, CLO, Mondo, DOID, PSI-MS, NCBI Taxonomy, ...) | downloaded by `framework/normalization/download.py`, not stored in git | `framework/ontologies/` |
| UNIMOD, SDRF term list, taxonomy ID lists | UNIMOD, SDRF-Proteomics specification, NCBI Taxonomy | `data/ontology_refs/` |

## Derived data

| Data | Produced by | From |
|---|---|---|
| Golden-set JSONs `data/benchmark/SDRFS_github/` | `scripts/benchmark/sdrf_to_golden.py` | SDRF files |
| Model annotations of the 27 papers `data/human_annotation/s0_model_iaa_27/final_annotations/` | framework run on the 27 texts (cluster) | manuscript texts |
| Cumulative-ablation extractions `data/model_outputs/cumulative_ablation/` | framework, arms S0 to S5 (`analyses/cumulative_ablation/config/arms/`), three models, three replicates, served with vLLM 0.27.1 on the cluster (`framework/slurm/`) | test-set manuscripts |
| Six-model extractions `data/model_outputs/six_models/` | framework with six LLMs (open models via vLLM, commercial models via their APIs; `scripts/benchmark/config_*.yaml`) | test-set manuscripts |
| Production run on 1,737 datasets (Zenodo) | `framework/docetl_pipeline/run_docetl.py` with `framework/slurm/production_qwen_pride_b300.sbatch`, Qwen3.8-27B | manuscript text and PRIDE descriptors |
| Per-agent annotations of the 137 benchmark datasets (Zenodo, `train_test_annotations/`) | framework; merged with `scripts/annotations/merge_agents.py`, re-normalized with `scripts/annotations/renormalize.py` | benchmark manuscripts |
| LLM-judge runs (Zenodo, `llm_judge_results/`) | `scripts/llm_judge/LLm_as_judge.py` (Gemma 4 31B via OpenRouter) | `data/llm_judge_inputs/` and the per-agent annotations |
| Result tables `analyses/*/results/` | the scripts in `analyses/*/scripts/` (see each analysis README) | the data above |
| Figures `analyses/*/figures/` | `draw_*.py` scripts | `analyses/*/results/` |

## Chain from data to figures

```
raw text + PRIDE descriptors ──framework (LLM, GPU)──► model outputs (data/model_outputs/, Zenodo)
SDRF files ──sdrf_to_golden.py──► golden sets (data/benchmark/SDRFS_github/)
model outputs + golden sets ──scoring scripts (CPU, ontologies)──► analyses/*/results/
analyses/*/results/ ──draw_*.py (CPU, seconds)──► analyses/*/figures/
```

## Integrity

- `CHECKSUMS.sha256` holds the SHA-256 checksum of every tracked file under
  `data/` and `analyses/*/results/`. Check with `sha256sum -c CHECKSUMS.sha256`.
  Regenerate with `python scripts/make_checksums.py` after a deliberate change.
- Every analysis run writes a manifest with checksums of its inputs and outputs
  to `outputs/run_manifests/` (see `analyses/README.md`).
- `data/model_outputs/cumulative_ablation/manifest.json` lists every file of the
  ablation snapshot.
- The frozen cluster job in
  `analyses/pride_context_gain/results/matched_prompt_comparison/job_966224/`
  records input hashes in `input_provenance.json`.
