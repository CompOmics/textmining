# LLM judge: HAMLET and the reference SDRFs judged against the paper text

The benchmark F1 scores HAMLET against one reference SDRF, and the human
annotation (Fig. 1) shows that reference is one reasonable annotation among
several. The LLM judge scores both against the source text instead, with the
same judge and the same prompt: every SDRF value is rated CORRECT, PARTIAL,
TYPE_MISMATCH, NO_MATCH (wrong value), HALLUCINATED or NOT_IN_TEXT.

```
python analyses/llm_judge/scripts/build_tables.py   # results/*.csv (needs the Zenodo data)
python analyses/llm_judge/scripts/draw_figures.py   # figures/
```

## Inputs

| Source | Judge run (`data/zenodo/llm_judge_results/`) | Annotation (`data/zenodo/`) |
|---|---|---|
| reference | `sdrf_results/results_{test,train}` | `sdrf_results/{test,train}_set/<PXD>/<PXD>.sdrf.tsv` |
| hamlet_raw | `hamlet_results/results_integrated_notnormalized` | `train_test_annotations/integrated_notnormalized` (raw extractions) |
| hamlet_norm | `hamlet_results/results_integrated_rerun` | `integrated_rerun` (31 Aug normalizer) |
| hamlet_old | `hamlet_results/results` | `integrated` (old normalizer), earlier judge session |

The judge: `scripts/llm_judge/LLm_as_judge.py` (DeepEval GEval, Gemma 4 31B via
OpenRouter). It judges one unit per distinct value of a column, and run-level
columns (replicates, fraction, individual, factor value) as one run-to-value
mapping. HAMLET JSON was converted to SDRF with `json_to_sdrf` before judging.

Counts come from `llm_judge_annotation_review.csv`, one `match_type` per judged
value, so type mismatches are not counted twice (as they are in the judge's
own `llm_judge_aggregate.png` and `llm_judge_annotation_quality_counts.png`).
Train HAMLET: 2,972 values, the judge's own corrected total.

## Metric: verifiable accuracy

All rates follow the judge's own report: **not in text is left out of the
denominator** (kept in the SDRF, not scored). Every percentage below and in
the figures is the share of verifiable values (correct, partial, type
mismatch, wrong value, hallucinated).

Not in text and hallucinated both mean the text does not support the value.
Not in text is not a model verdict: a rule in the judge
(`LLm_as_judge._sample_sheet_guard`) relabels a value afterwards when it is
probably per-sample information from a source the judge never sees:

- sample-sheet guard: a hallucinated value in a sample or subject column (age,
  sex, ancestry, individual, cell line, tissue, disease, cell type,
  developmental stage, strain, material type, extra characteristics) that
  holds ≥ 5 distinct values, or both sexes;
- cell-line guard: donor sex, ancestry, age or developmental stage on rows
  that name a cell line, even with one value;
- range guard: an age or BMI inside a range the paper prints becomes not in
  text, even when the model accepted it; one outside every printed range
  becomes wrong value.

Technical fields and run columns (replicates, fractions) are never relabelled.
The rule needs many distinct values per column, so in practice it only fires
on the reference: 1,003 reference values (sample-sheet 828, cell-line 93,
range 82) and 1 HAMLET value. 89 reference (dataset, field) units hold only
not-in-text values; they count as annotated but have no accuracy.

**Unit.** A reference column can hold one value per sample; HAMLET writes one
value per dataset. The figures count one unit per (dataset, field), the share
of its verifiable values per verdict. Column names are mapped onto the 38
HAMLET fields (`build_tables.unit_name`: both `characteristics[organism part]`
and `OrganismPart`, misspellings such as `charactersitcs[...]`, every
`factor value[...]` column as factor value); the rest are "outside HAMLET
schema". Test and train are pooled (137 datasets).

## Figures

`figures/judge_main`:

- **a** All annotations each source made: correct 75% (reference, 2,411
  units, including columns outside the HAMLET schema) vs 81% (HAMLET, 3,473).
  Hallucinated 10% vs 4%.
- **b** Annotations shared by both: the 1,433 (dataset, field) units both
  annotate, per agent category. Correct, reference vs HAMLET: biological
  76 / 86%, technical 87 / 82%, experimental design 72 / 73%, all 80 / 82%.
  On shared fields the reference is ahead on technical fields (PTM format,
  see supplement), and experimental design is lowest for both.
- **c** Who annotates what: the two annotations aligned on the units both
  make. Both 1,433 (80 / 82% correct); HAMLET only 2,040 (80%); reference only
  978: 669 in columns with no HAMLET field (74%) and 309 where HAMLET left its
  field empty (46% of the 236 with verifiable values; 33% hallucinated).
  Those 309 are mostly sample-sheet values: technical / biological replicate
  (61 / 48 units; 77 / 35% correct), per-donor sex, age and ethnicity
  (40 / 29 / 18 units, nearly all not in text: 60, 256 and 13 values), and
  technical values the text does not state (PTM 16, instrument 14,
  fragmentation 11, cleavage agent 8; 82–100% hallucinated).
- **d** The same per agent category. HAMLET's extra units are technical (850,
  89%), experimental design (755, 72%) and biological (435, 76%); the
  reference's in-schema extras score 48% (biological), 23% (technical) and
  58% (experimental design).

Taken out of the main figure, still drawn as `figures/panels/judge_unused_*`:

- Per dataset: HAMLET higher in 88 of 137 datasets, median 81% vs 77%,
  Wilcoxon p = 9e-6.
- Entities the reference resolves per sample or run (more than one distinct
  value over its rows, from the SDRF files; shown when ≥ 30% of reference
  SDRFs do so). Factor value: per run in 93% of reference SDRFs, HAMLET
  supported 11%; individual, phenotype, treatment, fraction identifier and
  compound are not in the HAMLET schema. Over all 45 entities in ≥ 8
  reference SDRFs, the more often an entity is resolved per sample, the less
  the text supports it (Spearman ρ = −0.44, p = 0.003). With not in text left
  out, age and sex are scored on few reference values (supported 36% and 62%,
  HAMLET 71% and 54%); most per-donor values are not in text.

`figures/judge_supp`:

Verdict by entity, one heatmap: HAMLET's share minus the community SDRF's, in
percentage points (orange: more often in HAMLET; blue: more often in the
community SDRF; colour clipped at ±60, numbers exact). Columns are the 28
entities both sources annotate in ≥ 8 datasets, grouped by agent (white gaps)
and ordered by mean correct; (n) is the number of datasets. Shares are of
verifiable values, mean over the datasets where both annotate the entity
(1,433 units; correct 80.3% vs 81.8%). Largest differences: factor value
(correct −51, wrong value +85), material type (correct +49), age (wrong
value +47, not supported by text −29), PTM (correct −39, partial +42),
biological replicate (correct +34, wrong value −39). † PTM and factor value are a format or
definition difference: HAMLET has no fixed/variable status, so `json_to_sdrf`
guesses `MT=` (150 of 158 PTM values without `MT=` are not CORRECT; HAMLET's
PTM is 61% partial), and HAMLET's factor value is the variable name where the
SDRF wants its level per run (88% wrong value).

## For the text only: judge reproducibility

On 3,724 values with identical input, two judge sessions disagree on 4.9%, in
both directions; correct moves 77.0 → 77.1%. The raw and normalized runs were
judged in one session and disagree on only 0.1–0.4% of identical values
(`results/reproducibility.csv`).

## For the text only: effect of normalization

Normalization (31 Aug normalizer) changed 225 judged values: 33 verdicts worse,
3 better, none better on test. Correct overall: 76.9 → 76.4% (test),
77.3 → 76.3% (train). Manual review of the 36 changes
(`results/normalization_change_review.csv`, *to be checked by a domain
expert*): 18 wrong terms (Q Exactive → Q Exactive GC Orbitrap ×6, Velos →
Velos Pro, high-grade → low-grade serous carcinoma, obsolete MCF-7), 4 less
specific, 4 multi-value collapses, 10 valid ontology terms whose label the
judge rejects (skin → *zone of skin*, the UBERON term with EXACT synonym
"skin").

## Not yet possible

**Judge validation against people.** The paper argues (Fig. 1e) that models
share biases a model-only comparison cannot reveal; an LLM judge is open to
the same objection. A stratified sample of judged values (all HALLUCINATED, a
sample of the rest, both sources) labelled by a curator would give the judge's
agreement with a human, per verdict.

## Results

- `cells.csv`: every judged value, with its HAMLET field, agent and entity.
- `field_level.csv`: share of verifiable values per verdict per (split, source, dataset, entity), with `n_cells` and `n_not_in_text`.
- `reference_resolution.csv`: per reference SDRF and entity, rows and distinct values.
- `summary.csv`: headline rates (verifiable values) per split and source, per value and per unit, with `n_not_in_text`.
- `normalization_changes.csv`: the 225 values normalization changed, with route and ontology ID.
- `normalization_change_review.csv`: manual class for the 36 changed verdicts (hand-written; not produced by the scripts).
- `reproducibility.csv`: verdicts of two judge sessions on identical input.
