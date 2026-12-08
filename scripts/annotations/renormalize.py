"""Re-normalize the raw Qwen agent outputs with the current framework normalizer.

Same steps as framework/rerun_normalization_outputs.py (which expects cluster
shard_N folders), applied to qwen_test/ and qwen_train/ in data/zenodo/train_test_annotations/.
Raw outputs are read from <split>/<Agent>/ and written to
<split>/NormalizedAgent_rerun/<Agent>/; existing NormalizedAgent/ folders are
left untouched. Run from framework/ so config.yaml, ontologies/ and
ontology_cache/ resolve:

    cd framework
    PYTHONPATH=. PYTHONUTF8=1 python ../scripts/annotations/renormalize.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

from agents.normalization_agent import NormalizationAgent
from rerun_normalization_outputs import AGENTS, load_json_files, load_required_ontologies, write_json_atomic

HERE = Path(__file__).resolve().parent
# Per-agent Qwen annotations from the Zenodo deposit (see README, "Data").
ANNOT = HERE.parents[1] / "data" / "zenodo" / "train_test_annotations"
SPLITS = [ANNOT / "qwen_test", ANNOT / "qwen_train"]
OUT_NAME = "NormalizedAgent_rerun"


def ontology_versions(agent: NormalizationAgent) -> dict[str, str]:
    """data-version / date header line of every loaded ontology file."""
    versions = {}
    for ontology_id in agent.normalizer.graphs:
        path = agent.config.get_ontology_path(ontology_id)
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = [next(fh, "") for _ in range(40)]
        line = next((l for l in head if l.startswith(("data-version:", "date:", "<owl:versionInfo"))), "")
        versions[ontology_id] = line.strip()
    return versions


def main() -> int:
    for split in SPLITS:
        if (split / OUT_NAME).exists():
            sys.exit(f"Refusing to overwrite {split / OUT_NAME}")

    started = time.time()
    agent = NormalizationAgent(auto_load=False)
    load_required_ontologies(agent)
    loaded = time.time()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    for split in SPLITS:
        counts, seconds = {}, {}
        for agent_name in AGENTS:
            t = time.time()
            raw = load_json_files(split / agent_name)
            normalized = agent.normalize_batch(raw)
            for filename, payload in normalized.items():
                write_json_atomic(split / OUT_NAME / agent_name / filename, payload)
            if len(normalized) != len(raw):
                sys.exit(f"{split.name} {agent_name}: {len(raw)} in, {len(normalized)} out")
            counts[agent_name], seconds[agent_name] = len(normalized), round(time.time() - t, 1)
        summary = {
            "source": str(split), "output": str(split / OUT_NAME), "run_date": date.today().isoformat(),
            "framework_commit": commit, "counts": counts, "agent_seconds": seconds,
            "ontology_load_seconds": round(loaded - started, 1), "ontology_versions": ontology_versions(agent),
            "source_outputs_modified": False, "llm_inference_run": False,
        }
        write_json_atomic(split / OUT_NAME / "normalization_summary.json", summary)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
