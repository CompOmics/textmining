# Data dictionary

This file describes the data files in the repository: the extraction output
schema, the input data under `data/`, and the result tables under
`analyses/*/results/`. For how each file was produced, see
[`provenance.md`](provenance.md).

## 1. Extraction output schema (38 fields)

The framework fills 38 fields, split over three agents. Each extracted value is
stored with its evidence span from the source text. After normalization, a value
also carries the ontology accession and the normalization method.

| Agent | Fields |
|---|---|
| Biological (14) | `species`, `tissue`, `cell_type`, `disease_state`, `sample_source`, `age`, `anatomic_site_tumor`, `BMI`, `cell_line`, `sex`, `strain`, `material_type`, `developmental_stage`, `ethnicity` |
| Technical (15) | `acquisition_method`, `alkylation_reagent`, `alkylation_concentration`, `cleavage_agent`, `collision_energy`, `enrichment_method`, `fractionation_method`, `fragmentation_method`, `instrument`, `ionization_type`, `labeling`, `mass_analyzer`, `ptm`, `reduction_reagent`, `reduction_concentration` |
| Experimental design (9) | `biological_replicate`, `technical_replicate`, `experimental_design`, `factor_value`, `number_of_fractions`, `number_of_technical_replicates`, `number_of_biological_replicates`, `number_of_samples`, `technology_type` |

Field definitions and allowed values are in the prompts
(`framework/docetl_pipeline/pipeline_*.yaml`). The mapping from these fields to
SDRF-Proteomics columns and to ontologies is in `framework/core/field_mappings.py`
(`SDRF_TO_GOLDEN`, `FIELD_ONTOLOGY_MAP`).

### Per-agent JSON files (`data/model_outputs/`)

One file per dataset and agent, named `<PXD>_<agent>_<model>.json`.

| Key | Type | Meaning |
|---|---|---|
| `<field>` (raw output) | `[value, evidence]` or list of these | extracted value and the supporting text span |
| `<field>` (normalized output) | `{value, evidence, ontology_id, normalization_method, ...}` | value after ontology normalization |
| `<field>` (integrated output) | `{resolved, confidence, status, sources}` | final value after reconciling the text extraction with the PRIDE descriptor (`status`, e.g. `AGREE`); `sources` holds both candidates |
| `_field_provenance` | object | agent that produced each field (files merged by `scripts/annotations/merge_agents.py`) |
| `_hallucination_flags` | object | values flagged by three checks: cross-field ontology consistency, negation detection (negspacy), numeric mismatch with the evidence |
| `_confidence` | object | overall, evidence, completeness and format scores of the record |

Folders inside each model directory: `BiologicalAgent/`, `TechnicalAgent/`,
`ExperimentalDesignAgent/` (raw agent output), `NormalizedAgent/<Agent>/`
(after normalization) and `IntegratedAgent/` (merged per dataset).

## 2. Input data (`data/`)

| Path | Format | Contents |
|---|---|---|
| `benchmark/train_set/<PXD>/`, `benchmark/test_set/<PXD>/` | `manuscript.txt`, `<PXD>.sdrf.tsv` | 107 training and 30 test PRIDE datasets: manuscript text (abstract and Materials and Methods) and the community SDRF-Proteomics annotation |
| `benchmark/SDRFS_github/` | JSON | golden sets: one file per dataset and agent (`<PXD>_<Agent>_golden.json`), field name to list of SDRF values |
| `benchmark/dataset_mapping.json` | JSON | original source paths of each dataset's SDRF and manuscript |
| `human_annotation/SingleHuman/`, `MultiHuman/Annotator<N>/<batch>/`, `HarmonizedHuman/` | brat `.ann` + `.txt` | expert annotations of 27 open-access manuscripts; one expert (all 27), eight annotators (overlapping batches), and the harmonized consensus |
| `human_annotation/GPT/` | brat | earlier model annotation pass, excluded from the analysis (version not recorded) |
| `human_annotation/s0_model_iaa_27/final_annotations/<model>/ann_files/` | brat | annotations of the same 27 texts by Qwen3.8-27B, Gemma 4 31B and GLM-4.7 |
| `human_annotation/pmc_abstract_methods_nosubheadings/` | text | the 27 manuscript texts given to the models |
| `human_annotation/pxd_pmid_mapping.csv` | CSV | `pxd`, `pmid`: links model sets (keyed by accession) to the human sets (keyed by PMID) |
| `model_outputs/cumulative_ablation/<model>/<arm>/<PXD>/` and `replicate_{2,3}/` | JSON | extractions of the 30 test datasets for arms S0 to S5, three models, three replicates; `manifest.json` lists every file |
| `model_outputs/six_models/<model>/` | JSON | extractions of the 30 test datasets by six models (Llama 4 Scout, GPT-5.4, Claude Opus 4.5, Gemini 3.5 Flash, Gemma 4 31B, Qwen 3.7 Max) |
| `llm_judge_inputs/{train,test}_set/<PXD>/` | `manuscript.txt`, `<PXD>.sdrf.tsv`, `<PXD>_annotation.json` | inputs of the LLM judge: manuscript text and the SDRF to judge |
| `ontology_refs/` | CSV, XML, TXT | SDRF term list (`sdrf-terms.csv`), UNIMOD (`unimod/unimod_tables.xml`), NCBI taxonomy ID lists |
| `zenodo/` (not in git) | see the Zenodo record | production run on 1,737 datasets, per-agent annotations of the 137 benchmark datasets, LLM-judge runs |

## 3. Common columns in the result tables

| Column | Meaning |
|---|---|
| `pxd`, `pxd_id`, `paper_id` | ProteomeXchange accession of the dataset |
| `agent` | `BiologicalAgent`, `TechnicalAgent` or `ExperimentalDesignAgent` |
| `field` | output field (section 1) |
| `model`, `model_dir` | model label and its output folder name |
| `arm` | cumulative ablation arm, `S0` to `S5` |
| `replicate` | inference replicate, 1 to 3 |
| `golden`, `llm` | reference value and extracted value |
| `match_type` | matcher tier that accepted the pair: exact, normalized, ontology, hierarchical, semantic (SapBERT), or no match |
| `score` | matcher score in [0, 1]; a pair counts as correct at `score >= 0.5` |
| `lin` | Lin similarity of the two ontology terms (information content from the ontology graph); 1 = same term |
| `precision`, `recall`, `f1` (`_mean`, `_std`) | per agent or overall; mean and SD over replicates where given |
| `kappa` | Cohen's kappa between two annotators |
| `cohort` | `with_methods` (abstract and Materials and Methods available) or `abstract_only` |
| `split` | `train` (107 datasets) or `test` (30 datasets) |
| `source` | `reference` (community SDRF), `hamlet_raw` (framework, before normalization), `hamlet_norm` (after normalization) |
| `CORRECT`, `PARTIAL`, `TYPE_MISMATCH`, `NO_MATCH`, `HALLUCINATED` | LLM-judge verdict counts; `NO_MATCH` is a wrong value; `HALLUCINATED` is a value not supported by the text |
| `n_not_in_text` | values the judge rule set marked as not verifiable from the text (left out of rates) |

## 4. Result tables per analysis

### `analyses/human_annotation/results/` (Fig. 1)

| File | One row per | Contents |
|---|---|---|
| `label_agreement_presence.csv` | label and annotator pair | presence kappa over the shared documents |
| `label_mention_rate.csv` | label | share of documents in which the label is annotated |
| `agreement_decomposition.csv` | annotator pair | kappa split into raw, chance and positive agreement, prevalences |
| `rater_prevalence.csv` | rater | share of label slots the rater filled |
| `pair_agreement_value_string.csv`, `pair_agreement_value_sapbert.csv` | annotator pair | value-level kappa with exact string matching or SapBERT matching |
| `value_match_by_label.csv` | label | share of values matched exactly, semantically, or not at all |
| `value_movement_by_category.csv` | category and annotator pair | kappa under both matching schemes and the shift between them |
| `figure1_stats.json` | | the numbers printed on Fig. 1 |

### `analyses/cumulative_ablation/results/` (Fig. 3a-e, Supp. Figs. 1-2)

| File | One row per | Contents |
|---|---|---|
| `scored_pairs_all_replicates.csv` | golden/extracted value pair | every scored pair, all models, arms and replicates |
| `lin_pairs_all_replicates.csv` | pair on an ontology-backed field | as above, plus `lin` |
| `benchmark_metrics_per_replicate.csv` | model, arm, replicate | precision, recall, F1 per agent and overall |
| `benchmark_metrics.csv`, `figure2_data.csv` | model and arm | mean and SD of the metrics over replicates (`figure2_data.csv` adds Lin and consistency) |
| `lin_by_cell.csv` | model and arm | mean Lin similarity per agent |
| `consistency_by_cell.csv` | model and arm | output volume and unanimity across the three replicates |
| `golden_outcome_by_arm.csv` | model and arm | share of golden values matched, wrong, or not produced |
| `acceptance_decomposition_by_agent.csv` | agent | share of pairs accepted by each matcher tier |
| `error_analysis/E1..E4*.csv` | field | acceptance by arm, outcome, mistake severity (Lin bands), most frequent confusions |
| `benchmark_runs_current_matcher/replicate_<n>/<model>/<arm>/sdrf_benchmark_detailed.csv` | pair | per-run scoring with the current matcher |
| `benchmark_runs/`, `single_run/` | | earlier single-run scoring (superseded, kept as a record) |

### `analyses/six_model_comparison/results/` (Fig. 3f)

| File | Contents |
|---|---|
| `reports/reports_test_v2_<model>_nopride/sdrf_benchmark_detailed.csv` | scored pairs per model, columns as in `scored_pairs_all_replicates.csv` |
| `f1_all_models_framework_metric.csv` | F1 per model and agent with the framework metric (used in Fig. 3f) |
| `f1_all_models.csv` | F1 per model and agent from `plot_all_models_f1.py` (earlier metric) |
| `score.log` | log of the scoring run |

### `analyses/llm_judge/results/` (Fig. 4, Supp. Fig. 4)

| File | One row per | Contents |
|---|---|---|
| `cells.csv` | judged value | split, source, dataset, SDRF column (`annotation_type`), value, verdict (`match_type`), field, agent |
| `field_level.csv` | dataset, source and field | verdict counts |
| `summary.csv` | split, source and scope | verdict shares at value (`cell_*`) and field (`field_*`) level |
| `reference_resolution.csv` | dataset and field | number of SDRF rows and distinct values in the reference |
| `reproducibility.csv` | judged value | verdicts of two independent judge sessions |
| `normalization_changes.csv` | value changed by normalization | raw and normalized value and verdict, method, ontology ID |
| `normalization_change_review.csv` | reviewed change | as above, plus review class and note |

### `analyses/pride_context_gain/results/` (Fig. 5, Supp. Fig. 3)

| File | One row per | Contents |
|---|---|---|
| `three_source_comparison_excluding_PXD001017_v2/dataset_coverage.csv` | dataset | populated fields and values from the manuscript, from PRIDE, and combined |
| `coverage_by_cohort.csv` | cohort | mean and SD of fields and values per source |
| `field_coverage_manuscript_vs_combined*.csv` | field | datasets where the field came from the manuscript only, from both, or was added by PRIDE |
| `field_population_by_agent_and_cohort.csv` | cohort and agent | the same, per agent |
| `value_agreement_by_agent*.csv` | agent | value-set agreement between the two runs by matcher tier |
| `matcher_tiers_by_agent_*.csv`, `matcher_tiers_by_field_*.csv` | agent or field | the same, per cohort |
| `source_choice_by_*.csv` | agent or field | which source supplied the final value |
| `lin_agreement_pairs.csv` | dataset and field | old and new value sets, Lin similarity, string identity |
| `lin_agreement_by_field.csv` | field | summary of the above |
| `matched_prompt_comparison/job_966224/` | | the cluster job that produced the per-field changes, with its frozen scripts and inputs hashes |
