# Reproducibility verification

Status: **Passed (partial: figures and tables from tracked data).**
Date: 8 December 2026. Repository state: branch `ncems-compliance`.

## Scope

Re-run of every table and figure script that works from data tracked in git,
in a clean environment installed from the lockfile, with a comparison of every
output against the committed version.

Not re-run, with the reason:

| Step | Reason |
|---|---|
| LLM extraction (production run, ablation, six-model runs) | needs GPU model serving (vLLM, B300/L40S) or paid commercial APIs; LLM output is not deterministic across hardware and API versions. The outputs are shared instead. |
| `cumulative_ablation/scripts/rescore_replicates.py`, `build_tables.py`; `pride_context_gain/scripts/lin_agreement.py`; `six_model_comparison/scripts/score_six_models.py` | need the downloaded ontologies and the SapBERT model (about 5 GB); not part of this check |
| `llm_judge/scripts/build_tables.py` | needs the Zenodo deposit (DOI pending) |
| Cluster-record scripts (`run_benchmark.py`, `build_single_run_figures.py`, `compare_three_levels.py`, `plot_three_sources_excluding_pxd001017.py`) | read the cluster run folders, not part of the repository |

## Environment

- Debian GNU/Linux 13, x86_64, CPU only.
- Python 3.11.2; dependencies from `uv.lock` (`uv sync --frozen --extra judge`,
  212 packages, 22 s with a warm cache).

## Commands

```bash
uv sync --frozen
export MPLBACKEND=Agg
python analyses/human_annotation/scripts/build_tables.py
python analyses/human_annotation/scripts/draw_figures.py
python analyses/llm_judge/scripts/draw_figures.py
python analyses/cumulative_ablation/scripts/build_error_analysis.py
python analyses/cumulative_ablation/scripts/draw_figures.py
python analyses/cumulative_ablation/scripts/draw_precision_recall.py
python analyses/six_model_comparison/scripts/plot_all_models_f1.py
python analyses/six_model_comparison/scripts/draw_six_models.py
python analyses/pride_context_gain/scripts/draw_source_choice.py
python analyses/pride_context_gain/scripts/draw_figures.py
cd framework && python -m pytest
```

Total run time of the ten scripts: 79 s. Each run wrote a manifest to
`outputs/run_manifests/`.

## Acceptance criteria

- Tables (CSV, JSON): identical, or every number within 1e-12 absolute.
- Figures (PNG): identical pixels, or same content with layout differences from
  font rendering only (checked by eye).
- SVG files are not compared byte by byte: matplotlib writes random element IDs.

## Results

| Output | Count | Result |
|---|---|---|
| Result tables written | 22 | 18 identical; 4 within 4.4e-16 (see below) |
| PNG figures, tracked | 66 | 53 pixel-identical; 13 same content, layout shifted by a few pixels |
| PNG/SVG figures not tracked in git | 15 | produced; extra panels not used in the manuscript |
| Framework tests | 214 | 210 passed; 4 failed (the same 4 fail on `main` before this work) |

**Tables within tolerance.** `human_annotation/results/figure1_stats.json`,
`pair_agreement_value_sapbert.csv`, `pair_agreement_value_string.csv` and
`value_movement_by_category.csv` differ in the last digit of some floats (largest
difference 4.4e-16). Sums run over Python sets, whose order changes between runs.
The rounded numbers in the figure are not affected.

**Figures with layout shifts.** The 11 PNGs of `llm_judge/figures/` and the 2 of
`six_model_comparison/figures/` contain the same values and labels as the committed
versions. In the judge figures, text extents differ, which changes the cropped
image size by 0 to 16 pixels; in the six-model figure, 0.4% of the pixels differ
at the same image size. The committed figures were drawn on another operating
system, and font rasterization differs between platforms.

**Failing tests.** `test_integration_agent.py::TestPRIDEToolMap` (2 tests) and
`test_normalizer.py` (`test_get_ontology_for_entity`, `test_get_cache_path`).
They fail identically on `main` and are not caused by the reorganisation.

**Restructure check.** The same ten scripts were also run before and after the
folder reorganisation in the same environment: all PNGs were pixel-identical and
all tables identical within the tolerance above.

## Outputs not reproduced

Model outputs and the tables of the scripts listed under "Scope" were not
regenerated. Their committed versions are checked for integrity with
`sha256sum -c CHECKSUMS.sha256`.
