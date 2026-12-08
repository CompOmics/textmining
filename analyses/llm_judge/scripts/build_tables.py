"""Compact tables from the LLM-judge runs on the reference SDRFs and on HAMLET.

Reads the judge review CSVs in data/zenodo/llm_judge_results/ (one row per judged SDRF
cell) and the normalized HAMLET outputs in data/zenodo/train_test_annotations/, and writes
results/:

    cells.csv                    every judged cell, field mapped onto the HAMLET schema
    field_level.csv              one row per split/source/dataset/field: share of verifiable cells per verdict
    normalization_change_review.csv  (written by hand, not by this script) class of every verdict change
    normalization_changes.csv    cells whose judged value differs between raw and normalized HAMLET
    reproducibility.csv          verdicts of two judge sessions on identical HAMLET input
    summary.csv                  headline rates, cell-weighted and (dataset, field)-weighted
    reference_resolution.csv     per reference SDRF and entity: rows and distinct values (per-sample resolution)

Sources: reference = community/curated SDRF; hamlet_raw = integrated_notnormalized;
hamlet_norm = integrated_rerun (31 Aug normalizer); hamlet_old = integrated (old
normalizer, earlier judge session, only used for reproducibility).

    python analyses/llm_judge/scripts/build_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE.parent / "results"
JUDGE = REPO / "data" / "zenodo" / "llm_judge_results"
ANNOT = REPO / "data" / "zenodo" / "train_test_annotations"

RUNS = {
    "reference": "sdrf_results/results_{s}/llm_judge_annotation_review.csv",
    "hamlet_raw": "hamlet_results/results_integrated_notnormalized/results_integrated_notnormalized/judge_results/{s}/llm_judge_annotation_review.csv",
    "hamlet_norm": "hamlet_results/results_integrated_rerun/results_integrated_rerun/{s}/llm_judge_annotation_review.csv",
    "hamlet_old": "hamlet_results/results/{s}/llm_judge_annotation_review.csv",
}
SPLITS = {"test": "qwen_test", "train": "qwen_train"}
VERDICTS = ["CORRECT", "PARTIAL", "TYPE_MISMATCH", "NO_MATCH", "HALLUCINATED", "NOT_IN_TEXT"]
# NOT_IN_TEXT (relabelled per-sample values, LLm_as_judge._sample_sheet_guard) is kept but left out of
# every rate, as in the judge's own verifiable accuracy
VERIFIABLE = VERDICTS[:-1]
# order used to call a verdict change better or worse (NOT_IN_TEXT never occurs on both sides)
RANK = {"CORRECT": 0, "PARTIAL": 1, "TYPE_MISMATCH": 2, "NO_MATCH": 3, "HALLUCINATED": 4, "NOT_IN_TEXT": 5}

# SDRF column names (after lower-casing and dropping non-letters) that mean a HAMLET field
ALIASES = {"organismpart": "tissue", "disease": "disease_state", "celltype": "cell_type", "organism": "species",
           "modification": "ptm", "modificationparameters": "ptm", "biologicalreplicates": "biological_replicate",
           "proteomicsdataacquisitionmethod": "acquisition_method", "label": "labeling", "strainbreed": "strain",
           "cleavageagentdetails": "cleavage_agent", "ancestrycategory": "ethnicity", "massanalyzertype": "mass_analyzer",
           "dissociationmethod": "fragmentation_method", "enrichmentprocess": "enrichment_method"}


def schema() -> dict[str, str]:
    """{HAMLET field: agent} from the merged HAMLET files."""
    f = next((ANNOT / "integrated_notnormalized" / "test").glob("PXD*.json"))
    return {k: a.replace("Agent", "") for k, a in json.loads(f.read_text(encoding="utf-8"))["_field_provenance"].items()}


def to_field(annotation_type: str, fields: dict[str, str]) -> str | None:
    """HAMLET field for a judged column name, None for columns outside the schema."""
    name = annotation_type.strip()
    m = re.search(r"\[(.*)\]", name)
    inner = m.group(1) if m else name
    key = re.sub(r"[^a-z]", "", inner.lower())
    by_key = {re.sub(r"[^a-z]", "", f.lower()): f for f in fields}
    if key.endswith("strain"):  # plasmodium strain, rice strain: the judge reads these as strain too
        return "strain"
    return by_key.get(key) or ALIASES.get(key)


def unit_name(column: str, fields: dict[str, str]) -> str:
    """One name per entity for judged columns and SDRF headers alike: the HAMLET field, factor_value for every
    factor value[...] column, else the column's inner name in plain words ("SpikedCompound" -> "spiked compound")."""
    if re.sub(r"[^a-z]", "", column.lower()).startswith("factorvalue"):
        return "factor_value"
    field = to_field(column, fields)
    if field:
        return field
    m = re.search(r"\[(.*)\]", column)
    inner = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(1) if m else column)
    return re.sub(r"[^a-z0-9]+", " ", inner.lower()).strip() or "(unnamed column)"


# SDRF columns that identify runs or files rather than describe samples (as in LLm_as_judge._IDENTIFIER_KEYS)
IDENTIFIERS = {"sourcename", "assayname", "toolmetadata", "sdrfversion", "sdrftemplate", "sdrfannotationtool",
               "sdrftool", "toolversion"}
MISSING = {"", "not available", "not applicable", "na", "n/a", "none", "unknown"}


def reference_resolution(fields: dict[str, str]) -> pd.DataFrame:
    """Per reference SDRF and entity: rows, and distinct values over its columns (max), i.e. whether the
    reference resolves the entity per sample or run rather than giving one value for the dataset."""
    rows = []
    for split, folder in {"test": "test_set", "train": "train_set"}.items():
        for path in sorted((JUDGE / "sdrf_results" / folder).glob("*/*.sdrf.tsv")):
            lines = [l.split("\t") for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            header, body = lines[0], lines[1:]
            per_unit: dict[str, int] = {}
            for i, h in enumerate(header):
                key = re.sub(r"[^a-z]", "", h.lower())
                if key in IDENTIFIERS or "file" in key or "accession" in key or key.endswith(("uri", "url")):
                    continue
                values = {r[i].strip().lower() for r in body if i < len(r)} - MISSING
                if values:
                    unit = unit_name(h, fields)
                    per_unit[unit] = max(per_unit.get(unit, 0), len(values))
            for unit, n in per_unit.items():
                rows.append({"split": split, "paper_id": path.parent.name, "unit": unit,
                             "agent": fields.get(unit, "not in HAMLET schema"), "n_rows": len(body), "n_distinct": n})
    return pd.DataFrame(rows)


def load_cells(fields: dict[str, str]) -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        for source, pattern in RUNS.items():
            d = pd.read_csv(JUDGE / pattern.format(s=split), dtype=str, keep_default_na=False)
            d = d[["paper_id", "annotation_type", "extracted_value", "match_type"]].copy()
            d["occ"] = d.groupby(["paper_id", "annotation_type"]).cumcount()
            d["field"] = d.annotation_type.map(lambda t: to_field(t, fields))
            d["agent"] = d.field.map(fields).fillna("not in HAMLET schema")
            d["unit"] = d.annotation_type.map(lambda t: unit_name(t, fields))
            d.insert(0, "source", source)
            d.insert(0, "split", split)
            frames.append(d)
    cells = pd.concat(frames, ignore_index=True)
    unknown = set(cells.match_type) - set(VERDICTS)
    assert not unknown, unknown
    return cells


def field_level(cells: pd.DataFrame) -> pd.DataFrame:
    """Share of verifiable cells per verdict within each (dataset, field): one unit per field, however many
    sample rows. NOT_IN_TEXT is left out of the shares, as in the judge's own "verifiable accuracy"; a unit
    with only NOT_IN_TEXT cells keeps its row with NaN shares. unit is the HAMLET field, or the column name
    for columns outside the schema (unit_name)."""
    keys = ["split", "source", "paper_id", "unit", "agent"]
    n = cells.groupby(keys).size()
    ver = cells[cells.match_type.isin(VERIFIABLE)]
    t = pd.crosstab([ver[k] for k in keys], ver.match_type, normalize="index")
    t = t.reindex(index=n.index, columns=VERIFIABLE)
    t.loc[t.notna().any(axis=1)] = t.loc[t.notna().any(axis=1)].fillna(0.0)
    t["n_cells"] = n
    t["n_not_in_text"] = (cells.match_type == "NOT_IN_TEXT").groupby([cells[k] for k in keys]).sum()
    return t.reset_index()


def normalized_entries(split: str) -> dict[tuple[str, str], list[dict]]:
    """{(PXD, field): [normalized value dicts]} from NormalizedAgent_rerun."""
    out = {}
    for f in (ANNOT / SPLITS[split] / "NormalizedAgent_rerun").glob("*Agent/PXD*.json"):
        pxd = f.name.split("_")[0]
        for field, v in json.loads(f.read_text(encoding="utf-8")).items():
            items = v if isinstance(v, list) else [v]
            out[(pxd, field)] = [i for i in items if isinstance(i, dict)]
    return out


def normalization_changes(cells: pd.DataFrame) -> pd.DataFrame:
    keys = ["split", "paper_id", "annotation_type", "occ"]
    raw = cells[cells.source == "hamlet_raw"].set_index(keys)
    norm = cells[cells.source == "hamlet_norm"].set_index(keys)
    assert raw.index.equals(norm.index)
    changed = raw.extracted_value != norm.extracted_value
    t = pd.DataFrame({"field": raw.field, "raw_value": raw.extracted_value, "raw_verdict": raw.match_type,
                      "normalized_value": norm.extracted_value, "normalized_verdict": norm.match_type})[changed].reset_index()
    entries = {s: normalized_entries(s) for s in SPLITS}
    routes, ids = [], []
    for r in t.itertuples():
        hits = [e for e in entries[r.split].get((r.paper_id, r.field), [])
                if e.get("ontology_name") and str(e["ontology_name"]).lower() in r.normalized_value.lower()]
        routes.append(hits[0].get("normalization_method", "") if hits else "")
        ids.append(hits[0].get("ontology_id", "") if hits else "")
    t["normalization_method"], t["ontology_id"] = routes, ids
    delta = t.normalized_verdict.map(RANK) - t.raw_verdict.map(RANK)
    t["change"] = pd.cut(delta, [-99, -1, 0, 99], labels=["better", "same", "worse"]).astype(str)
    return t


def reproducibility(cells: pd.DataFrame) -> pd.DataFrame:
    """Two judge sessions on identical input: hamlet_old (earlier session) vs hamlet_raw, cells with the same value."""
    keys = ["split", "paper_id", "annotation_type", "occ"]
    a = cells[cells.source == "hamlet_old"].set_index(keys)
    b = cells[cells.source == "hamlet_raw"].set_index(keys)
    same = a.extracted_value == b.extracted_value
    return pd.DataFrame({"field": a.field, "agent": a.agent, "session_1": a.match_type, "session_2": b.match_type})[same].reset_index()


def summary(cells: pd.DataFrame, fl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, source), g in cells.groupby(["split", "source"]):
        for scope, gg in [("all", g), ("schema fields", g[g.field.notna()])]:
            vc = gg[gg.match_type.isin(VERIFIABLE)].match_type.value_counts(normalize=True)
            f = fl[(fl.split == split) & (fl.source == source)]
            f = f if scope == "all" else f[f.agent != "not in HAMLET schema"]
            rows.append({"split": split, "source": source, "scope": scope, "n_cells": len(gg),
                         "n_not_in_text": int((gg.match_type == "NOT_IN_TEXT").sum()),
                         "n_dataset_fields": len(f), "n_datasets": gg.paper_id.nunique(),
                         **{f"cell_{v.lower()}": round(vc.get(v, 0.0), 4) for v in VERIFIABLE},
                         **{f"field_{v.lower()}": round(f[v].mean(), 4) for v in VERIFIABLE}})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    fields = schema()
    cells = load_cells(fields)
    fl = field_level(cells)
    nc = normalization_changes(cells)
    rp = reproducibility(cells)
    sm = summary(cells, fl)
    rr = reference_resolution(fields)
    rr.to_csv(OUT / "reference_resolution.csv", index=False)
    cells.to_csv(OUT / "cells.csv", index=False)
    fl.round(4).to_csv(OUT / "field_level.csv", index=False)
    nc.to_csv(OUT / "normalization_changes.csv", index=False)
    rp.to_csv(OUT / "reproducibility.csv", index=False)
    sm.to_csv(OUT / "summary.csv", index=False)
    print(sm[sm.scope == "all"][["split", "source", "n_cells", "n_not_in_text", "n_dataset_fields", "cell_correct", "field_correct"]].to_string(index=False))
    print("\nnormalization changes:", nc.groupby(["split", "change"]).size().to_dict())
    print("reproducibility: identical-input cells", len(rp), "flipped", (rp.session_1 != rp.session_2).sum())
    print("unmapped reference columns:", cells[(cells.source == "reference") & cells.field.isna()].annotation_type.nunique())


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
    from provenance import run_manifest

    with run_manifest(__file__):
        main()
