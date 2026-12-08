# Cumulative ablation (S0 to S5)

Manuscript **Fig. 3a-e** and **Supplementary Figs. 1-2**. Three models (Qwen3.8-27B,
Gemma 4 31B, GLM-4.7) run six cumulative pipeline arms (S0 to S5, prompts in
`config/arms/`) on the 30 test datasets, three replicates each. Output file names
use the earlier figure numbering (`figure2*` is Fig. 3, `figureS2*` is Supp. Fig. 2).

## Inputs

| Path | Contents |
|---|---|
| `data/model_outputs/cumulative_ablation/` | extractions per model, arm, replicate and dataset |
| `data/benchmark/SDRFS_github/` | golden-set JSONs derived from the SDRF-Proteomics files |
| `analyses/six_model_comparison/results/` | Fig. 3f panel (drawn by `draw_figures.py`) |
| `analyses/human_annotation/results/` | human agreement overlay in Supp. Fig. 2 |

## Scripts, in order

| Script | Reads | Writes | Needs |
|---|---|---|---|
| `rescore_replicates.py` | model outputs, gold | `results/benchmark_metrics*.csv`, `results/scored_pairs_all_replicates.csv`, `results/benchmark_runs_current_matcher/` | ontologies + SapBERT (`framework/normalization/download.py`) |
| `build_tables.py` | the tables above | `results/lin_*.csv`, `results/consistency_by_cell.csv`, `results/figure2_data.csv`, `figures/figure2_*.png` | ontologies |
| `build_error_analysis.py` | `results/*pairs*.csv` | `results/error_analysis/`, `figures/error_analysis/` | tracked tables only |
| `draw_figures.py` | `results/` | `figures/figure2*`, `figures/figureS2_entities*`, `results/acceptance_decomposition_by_agent.csv` | tracked tables only |
| `draw_precision_recall.py` | `results/` | `figures/figureS2_precision_recall*`, `figures/figure_precision_recall_pooled*`, `results/golden_outcome_by_arm.csv` | tracked tables only |

`run_benchmark.py`, `build_single_run_figures.py` and `run_single_benchmark.sbatch`
produced the earlier single-run scoring (`results/benchmark_runs/`, `results/single_run/`,
`figures/single_run/`) on the cluster. They read the cluster run folder and are kept
as a record.

## Notes

This directory contains a single-run re-scoring of the frozen primary Staircase
annotations. The semantic tier uses
`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`; all other benchmark behavior is
unchanged, including the semantic threshold (`0.70`), historical final metric
threshold (`0.50`), field filtering, SDRF gold files, and match hierarchy.

The original annotations were read from the cluster run folder (`Staircase/benchmark_inputs/`,
not in this repository); their snapshot is `data/model_outputs/cumulative_ablation/`.

Only the primary inference run is included. Consequently, figures contain no
between-run standard deviations or confidence intervals. Repeat consistency is
not reported because it requires multiple independent inference runs.


## Current-matcher re-score and Figure 2 (2026-09-14)

`results/benchmark_runs/` and `results/single_run/` were scored before
`framework/benchmark/semantic_matcher.py` compared numbers as numbers
(a different count was accepted as a match) and cover one inference run.
`scripts/rescore_replicates.py` re-scores all three replicates in
`data/model_outputs/cumulative_ablation/` with the current matcher (tier 4 with CL/UBERON,
SapBERT at 0.70, the six unreported fields dropped) into
`results/benchmark_runs_current_matcher/` and `results/benchmark_metrics.csv`
(mean and SD over runs). `scripts/build_tables.py` adds Lin IC on the eight
ontology-backed fields, output volume and three-run unanimity, and draws
`figures/figure2_performance.png` (a-d) and
`figures/figure2_consistency.png` (e-f). These are the tables the manuscript uses.
