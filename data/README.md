# Data

Input data tracked in git. Files here are read by the code in `framework/`,
`scripts/` and `analyses/`, and are not modified by it. Column and key
definitions: [`../docs/data_dictionary.md`](../docs/data_dictionary.md).
Source of each folder (raw or derived): [`../docs/provenance.md`](../docs/provenance.md).

| Folder | Raw or derived | Contents |
|---|---|---|
| `benchmark/` | raw (SDRF, text) and derived (golden sets) | 107 training and 30 test PRIDE datasets: manuscript text and SDRF-Proteomics file per dataset; golden-set JSONs in `SDRFS_github/` |
| `human_annotation/` | raw (expert annotations, texts) and derived (model annotations) | brat annotations of 27 open-access manuscripts by experts (`SingleHuman/`, `MultiHuman/Annotator1-8/`, `HarmonizedHuman/`) and by three models (`s0_model_iaa_27/`) |
| `model_outputs/cumulative_ablation/` | derived | extractions of the 30 test datasets, arms S0 to S5, three models, three replicates |
| `model_outputs/six_models/` | derived | extractions of the 30 test datasets by six models |
| `llm_judge_inputs/` | raw | manuscript text and SDRF of the 137 benchmark datasets, as given to the LLM judge |
| `ontology_refs/` | raw | UNIMOD, SDRF term list, NCBI taxonomy ID lists |
| `zenodo/` | not in git | unpack the Zenodo deposit here (see the main README) |

Checksums of every file: `../CHECKSUMS.sha256` (`sha256sum -c CHECKSUMS.sha256`
from the repository root).
