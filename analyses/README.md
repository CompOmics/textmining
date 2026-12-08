# Analyses

One folder per manuscript analysis. Each folder has the same layout:

```
<analysis>/
├── README.md     what the analysis does, its inputs, and the scripts in order
├── scripts/      code; every entry point writes a run manifest (see below)
├── results/      compact result tables (CSV/JSON) behind the figures
└── figures/      the figures (PNG + SVG); figures/panels/ holds single panels
```

| Folder | Manuscript figure | Inputs |
|---|---|---|
| `human_annotation/` | Fig. 1 | `data/human_annotation/` |
| `cumulative_ablation/` | Fig. 3a-e, Supp. Figs. 1-2 | `data/model_outputs/cumulative_ablation/`, `data/benchmark/` |
| `six_model_comparison/` | Fig. 3f | `data/model_outputs/six_models/`, `data/benchmark/` |
| `llm_judge/` | Fig. 4, Supp. Fig. 4 | `data/zenodo/llm_judge_results/`, `data/zenodo/train_test_annotations/` |
| `pride_context_gain/` | Fig. 5, Supp. Fig. 3 | production run on 1,737 PRIDE datasets (Zenodo), summarised in `results/` |
| `common/` | shared code | `figure_style.py` (colours, panel layout), `plot_style.py`, `icgraph.py` (ontology information content, Lin similarity), `provenance.py` (run manifests) |

Fig. 2 is the framework schematic and is not generated from code.

## Conventions

**Scripts read source data, never copies.** Inputs are read from `data/` or from
another analysis' `results/`, never duplicated.

**`results/` holds compact tables, not runtime output.** Enough to redraw every
figure and to check every number, small enough for git. Large intermediate output
is on Zenodo (`data/zenodo/`) or regenerated into `outputs/` (not tracked).

**Two kinds of scripts.** `build_tables.py` and `rescore_*.py`/`score_*.py`
recompute tables from the inputs; some need the downloaded ontologies and the
SapBERT model. `draw_*.py` only read `results/` and redraw the figures in seconds.

**File names keep the earlier figure numbering.** Output files were named when
the figures had other numbers (for example `cumulative_ablation/figures/figure2.png`
is Fig. 3). The table above and each folder's README give the current numbers.

## Run manifests

Every entry point runs inside `common/provenance.run_manifest`. Each run writes
`outputs/run_manifests/<analysis>/<script>_<UTC time>.json` with the command,
start and stop time, exit status, git commit, Python and package versions, and the
SHA-256 checksum of every repository file the run read or wrote.
