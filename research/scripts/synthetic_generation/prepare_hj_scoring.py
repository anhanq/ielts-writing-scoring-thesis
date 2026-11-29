#!/usr/bin/env python3
"""Prepare an offline, neutral scoring packet for the 30 distinct H/J essays.

No examiner scores or review notes are read. Opaque scoring IDs hide the H/J
series and conditions. The private source map is kept outside the public packet.
Preparation never calls a model or changes a historical generation run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation.prepare_fresh_scoring import (
    PACKET_FILES, PROMPT_VERSION, RUBRIC, load_rubric, make_scoring_prompt,
    output_schema as fresh_output_schema,
)

EXPERIMENT = ROOT / "experiments/scorer_calibration/hj_v1"
DEFAULT_PACKET = EXPERIMENT / "scoring_packet_v1"
DEFAULT_PRIVATE = EXPERIMENT / "private"
DEFAULT_H_RUN = ROOT / "experiments/error_profile_pilot/v1/runs/run_01"
DEFAULT_J_RUN = ROOT / "experiments/prompt_refinement_pilot/v1/runs/run_01"
IDS = tuple(f"S{i:03d}" for i in range(1, 31))
SOURCE_IDS = tuple(f"H{i:03d}" for i in range(1, 13)) + tuple(f"J{i:03d}" for i in range(1, 19))
SHUFFLE_SEED = 20261022


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def portable_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def input_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def strict_json(text: str) -> Any:
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("Non-finite JSON value")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def read_json(path: Path) -> Any:
    return strict_json(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Empty JSONL or blank record: {path}")
    rows = [strict_json(line) for line in lines]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects: {path}")
    return rows


def contained_file(run: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Historical artifact paths must be relative")
    path = (run / relative).resolve()
    if not path.is_relative_to(run.resolve()) or not path.is_file():
        raise ValueError(f"Missing or escaping source artifact: {relative}")
    return path


def collect_source(run_dir: Path, prefix: str, count: int,
                   expected_kind: str) -> tuple[list[dict], dict[str, str]]:
    """Check source exports, identities, essays and saved attempt-file hashes."""
    run = run_dir.resolve()
    manifest_path = run / "run_manifest.json"
    manifest = read_json(manifest_path)
    expected_ids = tuple(f"{prefix}{i:03d}" for i in range(1, count + 1))
    items = manifest.get("items")
    if (manifest.get("run_kind") != expected_kind
            or manifest.get("status") != "candidates_pending_labeling_and_review"
            or manifest.get("candidate_count") != count
            or not isinstance(items, dict) or len(items) != count):
        raise ValueError(f"Expected a completed {count}-essay {prefix} run")
    tracked = {portable_path(manifest_path): sha256_file(manifest_path)}
    for filename in ("scoring_inputs.jsonl", "id_mapping_private.json"):
        path = contained_file(run, filename)
        digest = sha256_file(path)
        if manifest.get("exports", {}).get(filename) != digest:
            raise ValueError(f"Historical export changed or unrecorded: {prefix}/{filename}")
        tracked[portable_path(path)] = digest
    inputs = read_jsonl(run / "scoring_inputs.jsonl")
    source_map = read_json(run / "id_mapping_private.json").get("items")
    if not isinstance(source_map, list) or len(source_map) != count:
        raise ValueError(f"Invalid private source mapping: {prefix}")
    mapped = {}
    for row in source_map:
        if (not isinstance(row, dict) or row.get("review_id") not in expected_ids
                or row["review_id"] in mapped):
            raise ValueError(f"Unexpected or duplicate source mapping: {prefix}")
        mapped[row["review_id"]] = row
    if len(inputs) != count or tuple(row.get("review_id") for row in inputs) != expected_ids:
        raise ValueError(f"Expected neutral source IDs {expected_ids[0]}–{expected_ids[-1]} in order")
    records, synthetic_ids = [], set()
    for row in inputs:
        rid = row["review_id"]
        if (set(row) != {"review_id", "prompt", "essay"}
                or any(not isinstance(row[key], str) or not row[key].strip() for key in ("prompt", "essay"))):
            raise ValueError(f"Invalid neutral source record: {rid}")
        mapping = mapped[rid]
        sid = mapping.get("synthetic_id")
        if not isinstance(sid, str) or sid not in items or sid in synthetic_ids:
            raise ValueError(f"Invalid/duplicate source synthetic ID: {rid}")
        synthetic_ids.add(sid)
        item = items[sid]
        if (item.get("synthetic_id") != sid
                or item.get("status") != "candidate_pending_labeling_and_review"):
            raise ValueError(f"Unfinished or mismatched candidate: {rid}")
        essay_path = contained_file(run, item["essay_path"])
        digest = sha256_file(essay_path)
        if digest != item.get("essay_sha256"):
            raise ValueError(f"Source essay changed: {rid}")
        tracked[portable_path(essay_path)] = digest
        if row["prompt"] != item.get("prompt_text") or row["essay"] != essay_path.read_text(encoding="utf-8").strip():
            raise ValueError(f"Neutral export does not match the completed essay: {rid}")
        attempts = item.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError(f"Candidate lacks attempt provenance: {rid}")
        for attempt in attempts:
            for kind in ("request", "response"):
                if f"{kind}_path" not in attempt:
                    continue
                path = contained_file(run, attempt[f"{kind}_path"])
                digest = sha256_file(path)
                if digest != attempt.get(f"{kind}_sha256"):
                    raise ValueError(f"Historical {kind} changed: {rid}")
                tracked[portable_path(path)] = digest
        records.append({"source_review_id": rid, "source_run": portable_path(run),
                        "synthetic_id": sid, "source_prompt_id": item.get("source_prompt_id"),
                        "condition": item.get("condition"), "prompt": row["prompt"], "essay": row["essay"]})
    return records, tracked


def output_schema() -> dict:
    schema = fresh_output_schema()
    schema["properties"]["review_id"]["enum"] = list(IDS)
    return schema


def neutralise(records: list[dict]) -> tuple[list[dict], list[dict]]:
    if len(records) != len(IDS) or {row["source_review_id"] for row in records} != set(SOURCE_IDS):
        raise ValueError("Expected H001–H012 and J001–J018 exactly once")
    keys = [(row["prompt"], row["essay"]) for row in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate question/essay pair; do not rescore historical CURRENT copies")
    order = sorted(records, key=lambda row: row["source_review_id"])
    random.Random(SHUFFLE_SEED).shuffle(order)
    public, private = [], []
    for rid, row in zip(IDS, order):
        neutral = {"review_id": rid, "prompt": row["prompt"], "essay": row["essay"]}
        public.append(neutral)
        private.append({"review_id": rid, "source_review_id": row["source_review_id"],
                        "source_run": row["source_run"], "synthetic_id": row["synthetic_id"],
                        "source_prompt_id": row["source_prompt_id"], "condition": row["condition"],
                        "neutral_input_sha256": input_hash(neutral)})
    return public, private


def build_packet(h_run: Path = DEFAULT_H_RUN, j_run: Path = DEFAULT_J_RUN,
                 out_dir: Path = DEFAULT_PACKET, private_dir: Path = DEFAULT_PRIVATE) -> dict:
    out, private = out_dir.resolve(), private_dir.resolve()
    if out.exists() or private.exists():
        raise ValueError("Packet/private directory exists; use new paths to preserve frozen artifacts")
    if out.is_relative_to(private) or private.is_relative_to(out):
        raise ValueError("Public packet and private provenance must be separate directories")
    for source in (h_run.resolve(), j_run.resolve()):
        if out.is_relative_to(source) or private.is_relative_to(source):
            raise ValueError("Outputs must be outside historical generation runs")
    h_records, h_files = collect_source(h_run, "H", 12, "preselected_error_profile_pilot_v1")
    j_records, j_files = collect_source(j_run, "J", 18, "prompt_refinement_historical_current_v1")
    inputs, mapping = neutralise(h_records + j_records)
    tracked = {**h_files, **j_files}
    rubric, rubric_digest = load_rubric(RUBRIC)
    schema = output_schema()
    prompt = make_scoring_prompt(rubric, schema)
    requests = [{"review_id": row["review_id"], "system_prompt": prompt,
                 "user_message": json.dumps(row, ensure_ascii=False)} for row in inputs]
    for source, digest in tracked.items():
        path = Path(source)
        if not path.is_absolute():
            path = ROOT / path
        if sha256_file(path) != digest:
            raise ValueError("Historical input changed during packet preparation")
    out.mkdir(parents=True, exist_ok=False)
    private.mkdir(parents=True, exist_ok=False)
    atomic_write_text(out / "scoring_inputs.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in inputs))
    atomic_write_text(out / "scoring_requests.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests))
    atomic_write_text(out / "scoring_prompt.txt", prompt + "\n")
    atomic_write_json(out / "scoring_output.schema.json", schema)
    manifest = {"prepared_at": utc_now(), "status": "prepared_not_scored",
                "candidate_count": len(inputs), "builder_sha256": sha256_file(Path(__file__)),
                "rubric_path": portable_path(RUBRIC), "rubric_sha256": rubric_digest,
                "prompt_version": PROMPT_VERSION,
                "files": {name: sha256_file(out / name) for name in PACKET_FILES}}
    atomic_write_json(out / "review_packet_manifest.json", manifest)
    atomic_write_json(private / "scoring_id_mapping.json", {"items": mapping})
    atomic_write_json(private / "provenance.json", {
        "prepared_at": manifest["prepared_at"], "packet_dir": portable_path(out),
        "packet_manifest_sha256": sha256_file(out / "review_packet_manifest.json"),
        "mapping_sha256": sha256_file(private / "scoring_id_mapping.json"),
        "builder_sha256": manifest["builder_sha256"], "shuffle_seed": SHUFFLE_SEED,
        "source_files": [{"path": path, "sha256": digest} for path, digest in sorted(tracked.items())],
        "source_counts": {"H": 12, "J": 18}, "unique_essay_count": len(inputs),
        "historical_current_extra_copies_included": False,
        "examiner_files_read": False, "api_calls": 0,
        "evaluation_scope": "descriptive development-set agreement; no held-out calibration/check split",
    })
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h-run", type=Path, default=DEFAULT_H_RUN)
    parser.add_argument("--j-run", type=Path, default=DEFAULT_J_RUN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--private-dir", type=Path, default=DEFAULT_PRIVATE)
    args = parser.parse_args()
    try:
        manifest = build_packet(args.h_run, args.j_run, args.out_dir, args.private_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Prepared {manifest['candidate_count']} neutral essays; API calls: 0; scores assigned: 0.")
    print(args.out_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
