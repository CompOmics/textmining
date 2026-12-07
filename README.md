# A grounded agentic framework for proteomics metadata extraction

Code, compact result tables and figures for the manuscript *A grounded agentic
framework for proteomics metadata extraction* (in preparation).

The framework reads the abstract, the Materials and Methods section and the
PRIDE project descriptor of a ProteomeXchange dataset. Three specialized agents
(biological, technical, experimental design) fill a fixed schema of 38 fields.
Each value carries its supporting evidence span and is normalized against
SDRF-Proteomics-supported ontologies. The output is an SDRF-Proteomics file.
Some folders and files use the framework's working name, HAMLET.

## Repository layout

| Path | Contents |
|---|---|
| `framework/` | The extraction framework: agents, prompts, DocETL pipeline, ontology normalization (SapBERT, FAISS), validation, grounding and quality control, tests. See `framework/README.md`. |
| `final_analyses/` | One folder per manuscript analysis: scripts, compact result tables and figures. See `final_analyses/README.md`. |
| `EuBIC-annotation/` | Expert annotations of 27 open-access manuscripts (brat), the harmonized consensus, and the model annotations of the same texts. |
| `agentic-benchmark/` | Benchmark datasets: 107 training and 30 test PRIDE datasets with SDRF-Proteomics annotations, and the scripts that convert them to ground truth. |
| `six_model_benchmark/` | Framework output of six models on the 30 test datasets. |
| `llm_judge_results/` | LLM-judge code (`LLm_as_judge.py`) and judge inputs. |
| `ontology_refs/` | Local controlled-vocabulary files (UNIMOD, taxonomy subsets, SDRF terms). Other ontologies are downloaded by `framework/normalization/download.py`. |
| `bigbio_pre2026_test_set/` | An alternative test set of 30 datasets. Not used in the manuscript. |

## Manuscript figures

| Figure | Analysis | Folder |
|---|---|---|
| Fig. 1 | Agreement between expert annotators and models | `final_analyses/HumanAnnotation/` |
| Fig. 2 | Framework schematic | not generated from code |
| Fig. 3a–e, Supp. Fig. 1–2 | Cumulative ablation (S0–S5) | `final_analyses/SapBERTStaircase/` |
| Fig. 3f | Six-model comparison | `final_analyses/SixModelBenchmark/` |
| Fig. 4, Supp. Fig. 4 | LLM judge: framework and manually curated SDRFs against the manuscript text | `final_analyses/LLMJudge/` |
| Fig. 5, Supp. Fig. 3 | Manuscript text and PRIDE descriptor across 1,736 datasets | `final_analyses/PRIDEContextGain1737/` |

Output folder names inside these analyses follow an earlier figure numbering
(for example `SapBERTStaircase/manuscript_figure2/` holds Figure 3). The table
above gives the current numbering.

## Data

Large inputs and intermediate outputs are not in git. They will be deposited on
Zenodo (DOI to be added). These include:

- the production run on 1,737 PRIDE datasets, raw and normalized;
- the per-agent annotations of the 137 benchmark datasets;
- the LLM-judge runs on the framework output and on the manually curated SDRFs.

Unpack the deposit at the repository root. The scripts expect the data in
place (`annotations/`, `llm_judge_results/sdrf_results/`,
`llm_judge_results/hamlet_results/`, `train_test_annotations/`).

The `results/` folders in `final_analyses/` hold compact tables that are enough
to redraw every figure without the Zenodo data.

## Installation

Python 3.11.

```bash
git clone https://github.com/CompOmics/textmining.git
cd textmining
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r framework/requirements-frozen.txt
```

Extraction needs a local model server with an OpenAI-compatible API. The
manuscript used vLLM 0.27.1 serving `Qwen/Qwen3.8-27B` in BF16 on one GPU. The
model configurations are in `framework/configs/`.

The LLM judge calls OpenRouter. Set the key as an environment variable and do
not write it into a file that is tracked by git:

```bash
export OPENROUTER_API_KEY=...
```

## Reproducing the figures

From the repository root:

```bash
# Figure 1
python final_analyses/HumanAnnotation/scripts/build_tables.py
python final_analyses/HumanAnnotation/scripts/build_figure1.py

# Figure 3a-e and Supplementary Figures 1-2
python final_analyses/SapBERTStaircase/scripts/draw_figure2.py
python final_analyses/SapBERTStaircase/scripts/draw_precision_recall.py

# Figure 3f
python final_analyses/SixModelBenchmark/draw_six_models.py

# Figure 4 and Supplementary Figure 4 (needs the Zenodo data for build_tables.py)
python final_analyses/LLMJudge/scripts/build_tables.py
python final_analyses/LLMJudge/scripts/draw_figures.py

# Figure 5 and Supplementary Figure 3
python final_analyses/PRIDEContextGain1737/draw_figure4.py
```

Each folder's README describes its inputs, the scoring steps and the tables it
writes.

## Running the framework

```bash
cd framework
python main.py all --input /path/to/documents/
```

See `framework/README.md` for the input format, the agents and the
normalization settings.

## Human annotation data

The expert annotators are identified only as `Annotator1` to `Annotator8`
(`EuBIC-annotation/MultiHuman/`) and `SingleHuman` (one expert who annotated
all 27 manuscripts). The manuscript texts are open access.

## Licence

Apache License 2.0, see `LICENSE`.

## Citation

To be added on publication.
