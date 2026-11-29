#!/usr/bin/env python3
"""Assign provisional Task 2 scores to the frozen, condition-hidden ten-essay packet.

The private ID mapping is never loaded or sent to the labeler. Importing this
module does not create a client or call an API. Run only when ready to score.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.project_paths import resolve_project_path, same_run_configuration
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file

PACKET = ROOT / "experiments/generation_batch_v2/review_run_v1"
OUTPUT = ROOT / "experiments/generation_batch_v2/scoring_run_v1"
MODEL = "claude-opus-5-5"
CRITERIA = ("TR", "CC", "LR", "GRA")
IDS = tuple(f"E{i:03d}" for i in range(1, 11))
MAX_TOKENS = 8192


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Empty line or empty JSONL: {path}")
    return [json.loads(line) for line in lines]


def load_packet(packet_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads((packet_dir / "review_packet_manifest.json").read_text(encoding="utf-8"))
    for name in ("scoring_inputs.jsonl", "scoring_requests.jsonl", "scoring_prompt.txt", "scoring_output.schema.json"):
        if sha256_file(packet_dir / name) != manifest["files"][name]:
            raise ValueError(f"Frozen scoring packet changed: {name}")
    source = resolve_project_path(manifest["source_run"]) / "run_manifest.json"
    if sha256_file(source) != manifest["source_run_manifest_sha256"]:
        raise ValueError("Source generation manifest changed")
    inputs = read_jsonl(packet_dir / "scoring_inputs.jsonl")
    requests = read_jsonl(packet_dir / "scoring_requests.jsonl")
    if len(inputs) != 10 or len(requests) != 10:
        raise ValueError("Expected exactly ten neutral scoring records")
    system_prompt = (packet_dir / "scoring_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    for index, (item, request) in enumerate(zip(inputs, requests)):
        review_id = IDS[index]
        if set(item) != {"review_id", "prompt", "essay"} or item["review_id"] != review_id:
            raise ValueError(f"Unexpected neutral input at position {index + 1}")
        if not item["prompt"].strip() or not item["essay"].strip():
            raise ValueError(f"Empty question or essay: {review_id}")
        if set(request) != {"review_id", "system_prompt", "user_message"}:
            raise ValueError(f"Unexpected request fields: {review_id}")
        if request["review_id"] != review_id or request["system_prompt"] != system_prompt:
            raise ValueError(f"Prompt or ID mismatch: {review_id}")
        if json.loads(request["user_message"]) != item:
            raise ValueError(f"Neutral input mismatch: {review_id}")
    schema = json.loads((packet_dir / "scoring_output.schema.json").read_text(encoding="utf-8"))
    return requests, schema


def api_schema(original: dict[str, Any]) -> dict[str, Any]:
    """Drop constraints unsupported by Claude's JSON-schema output grammar.

The original frozen schema and additional essay checks are enforced locally.
"""
    unsupported = {"minimum", "maximum", "minLength", "maxLength", "maxItems"}

    def simplify(node: Any) -> Any:
        if isinstance(node, dict):
            return {key: simplify(value) for key, value in node.items() if key not in unsupported}
        if isinstance(node, list):
            return [simplify(value) for value in node]
        return node

    return simplify(original)


def validate_label(value: Any, review_id: str, essay: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"review_id", "criteria", "needs_adjudication", "uncertainty_note"}:
        raise ValueError("Output keys do not match the frozen schema")
    if value["review_id"] != review_id:
        raise ValueError("Model returned the wrong review_id")
    if not isinstance(value["criteria"], dict) or set(value["criteria"]) != set(CRITERIA):
        raise ValueError("Expected TR, CC, LR and GRA")
    if type(value["needs_adjudication"]) is not bool or not isinstance(value["uncertainty_note"], str):
        raise ValueError("Invalid adjudication fields")
    if value["needs_adjudication"] and not value["uncertainty_note"].strip():
        raise ValueError("Adjudication is flagged without an uncertainty note")
    for name in CRITERIA:
        score = value["criteria"][name]
        if not isinstance(score, dict) or set(score) != {"band", "rationale", "evidence"}:
            raise ValueError(f"Invalid {name} fields")
        if type(score["band"]) is not int or not 0 <= score["band"] <= 9:
            raise ValueError(f"Invalid {name} band")
        if not isinstance(score["rationale"], str) or not score["rationale"].strip():
            raise ValueError(f"Empty {name} rationale")
        evidence = score["evidence"]
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 3:
            raise ValueError(f"Expected 1–3 {name} evidence quotes")
        for quote in evidence:
            if not isinstance(quote, str) or not quote.strip() or quote not in essay:
                raise ValueError(f"{name} evidence is not an exact essay excerpt")
    return value


def make_label(value: dict[str, Any], response: Any) -> dict[str, Any]:
    bands = {name: value["criteria"][name]["band"] for name in CRITERIA}
    total = sum(bands.values())
    # Four equally weighted integer criteria. Round a quarter-band tie upward.
    overall_half_units = (total + 1) // 2
    return {
        "review_id": value["review_id"],
        "label_status": "provisional_model_label_pending_human_review",
        "model_requested": MODEL,
        "model_returned": response.model,
        "response_id": response.id,
        "criteria": value["criteria"],
        "task2_mean_raw": total / 4,
        "task2_overall_provisional": overall_half_units / 2,
        "needs_adjudication": value["needs_adjudication"],
        "uncertainty_note": value["uncertainty_note"],
    }


def export_labels(out_dir: Path, manifest: dict[str, Any]) -> None:
    rows = []
    for review_id in IDS:
        item = manifest["items"].get(review_id, {})
        if item.get("status") == "completed":
            path = out_dir / item["label_path"]
            if sha256_file(path) != item["label_sha256"]:
                raise ValueError(f"Stored label changed: {review_id}")
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    atomic_write_text(out_dir / "provisional_scores.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def score(packet_dir: Path, out_dir: Path, client: Any, *, resume: bool = False) -> dict[str, Any]:
    requests, schema = load_packet(packet_dir)
    output_schema = api_schema(schema)
    frozen = {name: sha256_file(packet_dir / name) for name in (
        "review_packet_manifest.json", "scoring_inputs.jsonl", "scoring_requests.jsonl",
        "scoring_prompt.txt", "scoring_output.schema.json")}
    config = {"model": MODEL, "max_tokens": MAX_TOKENS, "packet_sha256": frozen,
              "script_sha256": sha256_file(Path(__file__))}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = out_dir / "run_manifest.json"
        if manifest_path.exists():
            if not resume:
                raise ValueError("Scoring run exists; use --resume to continue")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not same_run_configuration(manifest["config"], config, Path(__file__)):
                raise ValueError("Frozen run configuration changed")
        else:
            if resume or any(path.name != ".lock" for path in out_dir.iterdir()):
                raise ValueError("Cannot resume an absent run or reuse a nonempty directory")
            manifest = {"created_at": utc_now(), "config": config,
                        "items": {review_id: {"status": "pending"} for review_id in IDS}}
            atomic_write_json(manifest_path, manifest)
        for request in requests:
            review_id = request["review_id"]
            item = manifest["items"][review_id]
            if item["status"] == "completed":
                if sha256_file(out_dir / item["label_path"]) != item["label_sha256"]:
                    raise ValueError(f"Stored label changed: {review_id}")
                continue
            if item["status"] == "in_flight":
                raise ValueError(f"{review_id} was interrupted during an API request; inspect billing/logs before retrying")
            attempt = item.get("attempt", 0) + 1
            attempt_path = out_dir / "responses" / f"{review_id}_attempt_{attempt}.json"
            if attempt_path.exists():
                raise ValueError(f"Attempt file already exists: {attempt_path}")
            item.update(status="in_flight", attempt=attempt, started_at=utc_now())
            atomic_write_json(manifest_path, manifest)
            try:
                response = client.messages.create(
                    model=MODEL, max_tokens=MAX_TOKENS,
                    system=request["system_prompt"],
                    messages=[{"role": "user", "content": request["user_message"]}],
                    output_config={"format": {"type": "json_schema", "schema": output_schema}},
                )
            except Exception as exc:
                # The request may have reached the server: make retry explicit.
                item.update(status="api_error", error_type=type(exc).__name__, finished_at=utc_now())
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{review_id}: API error ({type(exc).__name__}); inspect before --resume") from exc
            texts = [block.text for block in response.content if block.type == "text"]
            record = {"review_id": review_id, "response_id": response.id,
                      "model_returned": response.model, "stop_reason": response.stop_reason,
                      "usage": response.usage.model_dump() if hasattr(response.usage, "model_dump") else vars(response.usage),
                      "text_blocks": texts, "received_at": utc_now()}
            atomic_write_json(attempt_path, record)
            item.update(response_path=str(attempt_path.relative_to(out_dir)),
                        response_sha256=sha256_file(attempt_path))
            try:
                if response.stop_reason != "end_turn" or len(texts) != 1:
                    raise ValueError(f"Incomplete response: {response.stop_reason}; {len(texts)} text blocks")
                value = validate_label(json.loads(texts[0]), review_id,
                                       json.loads(request["user_message"])["essay"])
                label = make_label(value, response)
            except (ValueError, json.JSONDecodeError) as exc:
                item.update(status="invalid_response", validation_error=str(exc), finished_at=utc_now())
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{review_id}: invalid model response; inspect before --resume") from exc
            label_path = out_dir / "labels" / f"{review_id}.json"
            if label_path.exists():
                raise ValueError(f"Label already exists: {label_path}")
            atomic_write_json(label_path, label)
            item.update(status="completed", label_path=str(label_path.relative_to(out_dir)),
                        label_sha256=sha256_file(label_path), finished_at=utc_now())
            atomic_write_json(manifest_path, manifest)
            export_labels(out_dir, manifest)
        manifest["status"] = "provisional_labels_complete_pending_human_review"
        manifest["completed_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)
        export_labels(out_dir, manifest)
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path, default=PACKET)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    # Validate all frozen inputs before loading a key or creating an output run.
    load_packet(args.packet_dir)
    load_project_environment()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        parser.error("ANTHROPIC_API_KEY is required (shell or project .env)")
    try:
        from anthropic import Anthropic
    except ImportError as exc:
        parser.error("Install dependencies: python -m pip install -r requirements.txt")
        raise AssertionError from exc
    client = Anthropic(api_key=key, max_retries=0, timeout=180.0)
    manifest = score(args.packet_dir, args.out_dir, client, resume=args.resume)
    print(f"Scored {sum(item['status'] == 'completed' for item in manifest['items'].values())}/10 essays")
    print(args.out_dir / "provisional_scores.jsonl")


if __name__ == "__main__":
    main()
