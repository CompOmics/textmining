"""Merge the per-agent Qwen annotations into one JSON per PXD.

Reads qwen_test/ and qwen_train/ in data/zenodo/train_test_annotations/. For every PXD the
BiologicalAgent, TechnicalAgent and ExperimentalDesignAgent files are merged
into integrated/<split>/<PXD>.json. Where a split has NormalizedAgent/ output
(only qwen_test), the normalized file is used, else the raw agent file.

The layout follows SingleOutput in framework/docetl_pipeline/run_docetl.py:
fields flat at the top level, values copied unchanged ([value, evidence] for
raw fields, {value, evidence, ontology_id, ...} for normalized ones),
_field_provenance naming the agent each field came from, and per-agent
metadata keys (_hallucination_flags) kept as {agent: value}.

    python scripts/annotations/merge_agents.py

Options select another normalized folder and output folder, e.g. the rerun
with the current normalizer (renormalize.py):

    python scripts/annotations/merge_agents.py --normalized NormalizedAgent_rerun --out integrated_rerun

or the raw extractions only, without normalization:

    python scripts/annotations/merge_agents.py --raw --out integrated_notnormalized

A folder with one subfolder per PXD (biological.json, technical.json,
experimental_design.json; e.g. data/zenodo/annotations/raw, values as [{value, evidence}])
is merged the same way into <folder>/../<out>/<PXD>.json, without a split:

    python scripts/annotations/merge_agents.py --pxd-folders data/zenodo/annotations/raw --out integrated_raw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Per-agent Qwen annotations from the Zenodo deposit (see README, "Data").
ANNOT = HERE.parents[1] / "data" / "zenodo" / "train_test_annotations"
SPLITS = {"test": ANNOT / "qwen_test", "train": ANNOT / "qwen_train"}
AGENTS = ["BiologicalAgent", "TechnicalAgent", "ExperimentalDesignAgent"]
# file names inside a per-PXD folder (--pxd-folders)
AGENT_FILE = {"BiologicalAgent": "biological.json", "TechnicalAgent": "technical.json",
              "ExperimentalDesignAgent": "experimental_design.json"}


def agent_files(split_dir: Path, agent: str, normalized_name: str | None) -> tuple[dict[str, Path], str]:
    """{PXD: file} for one agent, from the normalized folder when the split has it (None: raw only)."""
    normalized = split_dir / normalized_name / agent if normalized_name else None
    source, folder = ("normalized", normalized) if normalized and normalized.is_dir() else ("raw", split_dir / agent)
    return {f.name.split("_")[0]: f for f in sorted(folder.glob("PXD*.json"))}, source


def merge(pxd: str, paths: dict[str, Path | None], sources: dict[str, str], label: str,
          problems: list[str], split: str | None = None) -> dict:
    """One merged dict from the per-agent files of one PXD."""
    merged: dict = {"pxd_id": pxd, "split": split} if split else {"pxd_id": pxd}
    provenance: dict[str, str] = {}
    meta: dict[str, dict] = {}
    for agent in AGENTS:
        path = paths.get(agent)
        if path is None:
            problems.append(f"{label}: no {agent} file")
            continue
        for key, value in json.loads(path.read_text(encoding="utf-8")).items():
            if key.startswith("_"):
                # per-agent metadata such as _hallucination_flags or _confidence, kept per agent
                meta.setdefault(key, {})[agent] = value
                continue
            if key in provenance:
                problems.append(f"{label}: {key} in {provenance[key]} and {agent}")
                continue
            merged[key] = value
            provenance[key] = agent
    merged.update(meta)
    merged["_field_provenance"] = provenance
    merged["_source"] = {a: sources[a] for a in AGENTS}
    return merged


def write(path: Path, merged: dict) -> None:
    path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normalized", default="NormalizedAgent", help="normalized folder inside each split")
    ap.add_argument("--raw", action="store_true", help="ignore normalized folders, use the raw agent outputs")
    ap.add_argument("--pxd-folders", type=Path, help="folder with one subfolder per PXD instead of the qwen splits")
    ap.add_argument("--out", default="integrated", help="output folder in data/zenodo/train_test_annotations/ (or next to --pxd-folders)")
    args = ap.parse_args()
    if args.raw:
        args.normalized = None

    problems = []
    if args.pxd_folders:
        src = args.pxd_folders.resolve()
        out_dir = src.parent / args.out
        out_dir.mkdir(parents=True, exist_ok=True)
        pxds = sorted(d for d in src.iterdir() if d.is_dir() and d.name.startswith("PXD"))
        sources = {a: src.name for a in AGENTS}
        for d in pxds:
            paths = {a: (d / f) if (d / f).is_file() else None for a, f in AGENT_FILE.items()}
            write(out_dir / f"{d.name}.json", merge(d.name, paths, sources, d.name, problems))
        print(f"{len(pxds)} PXDs -> {out_dir}")

    for split, split_dir in ({} if args.pxd_folders else SPLITS).items():
        files, sources = {}, {}
        for agent in AGENTS:
            files[agent], sources[agent] = agent_files(split_dir, agent, args.normalized)
        pxds = sorted(set().union(*(f.keys() for f in files.values())))
        out_dir = ANNOT / args.out / split
        out_dir.mkdir(parents=True, exist_ok=True)

        for pxd in pxds:
            paths = {a: files[a].get(pxd) for a in AGENTS}
            write(out_dir / f"{pxd}.json", merge(pxd, paths, sources, f"{split} {pxd}", problems, split))

        print(f"{split:5s} {len(pxds):3d} PXDs -> {out_dir}  ({', '.join(f'{a}: {s}' for a, s in sources.items())})")

    for p in problems:
        print("WARNING", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
