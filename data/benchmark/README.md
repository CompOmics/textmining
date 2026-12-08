# SDRF benchmark data

137 PRIDE datasets with a community SDRF-Proteomics annotation.

| Path | Contents |
|---|---|
| `train_set/<PXD>/` | 107 datasets: `manuscript.txt` (abstract and Materials and Methods) and `<PXD>.sdrf.tsv` |
| `test_set/<PXD>/` | 30 held-out datasets, same layout; used for all benchmark figures |
| `SDRFS_github/` | golden sets: `<PXD>_<Agent>_golden.json` for all 137 datasets, made with `scripts/benchmark/sdrf_to_golden.py` |
| `dataset_mapping.json` | original source paths of each dataset's files |

The scripts that use these data are in `scripts/benchmark/` (see its README).
