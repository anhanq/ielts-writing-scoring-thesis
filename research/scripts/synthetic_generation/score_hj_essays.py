#!/usr/bin/env python3
"""Score the neutral 30-essay H/J packet with Claude, without examiner material.

Preparation and comparison are separate programs. This program reads only the
public packet and frozen public rubric; all API requests are independent.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import prepare_fresh_scoring as rubric_helper
from scripts.synthetic_generation import score_fresh_prompt_pilot as scoring_helper
from scripts.synthetic_generation.score_fresh_prompt_pilot import (
    CRITERIA, EFFORT, LABEL_STATUS, MAX_TOKENS, MODEL, PACKET_FILES, PROTOCOL,
    build_request, create_client, input_hash, make_label, portable_path,
    project_path, read_json, read_jsonl, response_value, settings, strict_json,
    utc_now, validate_label,
)

DEFAULT_ROOT = ROOT / "experiments/scorer_calibration/hj_v1"
DEFAULT_PACKET = DEFAULT_ROOT / "scoring_packet_v1"
DEFAULT_OUTPUT = DEFAULT_ROOT / "scoring_run_01"
IDS = tuple(f"S{i:03d}" for i in range(1, 31))
MANIFEST_FILE = "review_packet_manifest.json"


def expected_schema() -> dict:
    schema = rubric_helper.output_schema()
    schema["properties"]["review_id"]["enum"] = list(IDS)
    return schema


def load_packet(packet_dir: Path) -> tuple[list[dict], dict]:
    """Verify only neutral files. Never open private mappings or source runs."""
    packet_dir = Path(packet_dir).resolve()
    manifest = read_json(packet_dir / MANIFEST_FILE)
    if (manifest.get("prompt_version") != PROTOCOL
            or manifest.get("candidate_count") != len(IDS)
            or manifest.get("status") != "prepared_not_scored"):
        raise ValueError("Expected a prepared 30-essay neutral scoring packet")
    if set(manifest.get("files", {})) != set(PACKET_FILES):
        raise ValueError("Unexpected public packet file inventory")
    for name in PACKET_FILES:
        if sha256_file(packet_dir / name) != manifest["files"][name]:
            raise ValueError(f"Frozen scoring packet changed: {name}")
    rubric_path = project_path(manifest["rubric_path"])
    if rubric_path != rubric_helper.RUBRIC.resolve():
        raise ValueError("Use the frozen project public rubric")
    rubric, rubric_hash = rubric_helper.load_rubric(rubric_path)
    if rubric_hash != manifest["rubric_sha256"]:
        raise ValueError("Frozen public rubric changed")
    schema = read_json(packet_dir / "scoring_output.schema.json")
    if schema != expected_schema():
        raise ValueError("Scoring output schema differs from the fixed H/J protocol")
    prompt = (packet_dir / "scoring_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    if prompt != rubric_helper.make_scoring_prompt(rubric, schema):
        raise ValueError("Scoring instructions differ from the fixed rubric protocol")
    inputs = read_jsonl(packet_dir / "scoring_inputs.jsonl")
    requests = read_jsonl(packet_dir / "scoring_requests.jsonl")
    if len(inputs) != len(IDS) or len(requests) != len(IDS):
        raise ValueError("Expected exactly 30 inputs and requests")
    seen_essays = set()
    for rid, item, request in zip(IDS, inputs, requests):
        if (not isinstance(item, dict) or set(item) != {"review_id", "prompt", "essay"}
                or item["review_id"] != rid):
            raise ValueError(f"Unexpected neutral input: {rid}")
        if any(not isinstance(item[key], str) or not item[key].strip()
               for key in ("prompt", "essay")):
            raise ValueError(f"Missing question or essay: {rid}")
        if item["essay"].strip() in seen_essays:
            raise ValueError(f"Repeated essay in scoring packet: {rid}")
        seen_essays.add(item["essay"].strip())
        if (not isinstance(request, dict)
                or set(request) != {"review_id", "system_prompt", "user_message"}
                or request["review_id"] != rid or request["system_prompt"] != prompt):
            raise ValueError(f"Unexpected request fields or prompt: {rid}")
        if strict_json(request["user_message"]) != item:
            raise ValueError(f"Request differs from its neutral input: {rid}")
    return requests, schema


def frozen_config(packet_dir: Path, options: dict) -> dict:
    return {
        **options,
        "packet_dir": portable_path(packet_dir),
        "packet_sha256": {name: sha256_file(packet_dir / name)
                          for name in (*PACKET_FILES, MANIFEST_FILE)},
        "script_sha256": sha256_file(Path(__file__)),
        "scoring_helper_sha256": sha256_file(Path(scoring_helper.__file__)),
        "rubric_helper_sha256": sha256_file(Path(rubric_helper.__file__)),
        "public_rubric_sha256": sha256_file(rubric_helper.RUBRIC),
        "sdk_max_retries": 0,
        "timeout_seconds": 600.0,
        "scoring_protocol": PROTOCOL,
    }


def verify_saved(out_dir: Path, manifest: dict, requests: list[dict], schema: dict) -> list[dict]:
    if set(manifest.get("items", {})) != set(IDS):
        raise ValueError("Stored run IDs differ from S001–S030")
    labels = []
    for request in requests:
        rid = request["review_id"]
        item = manifest["items"][rid]
        if item["status"] not in {"pending", "in_flight", "api_error", "invalid_response", "completed"}:
            raise ValueError(f"Unknown item status: {rid}")
        for attempt in item.get("attempts", []):
            for kind in ("request", "response"):
                if f"{kind}_path" in attempt:
                    path = (out_dir / attempt[f"{kind}_path"]).resolve()
                    if not path.is_relative_to(out_dir.resolve()):
                        raise ValueError(f"Stored {kind} path escapes the scoring directory")
                    if sha256_file(path) != attempt[f"{kind}_sha256"]:
                        raise ValueError(f"Stored {kind} changed: {rid}")
            if read_json(out_dir / attempt["request_path"]) != build_request(request, schema, manifest["config"]):
                raise ValueError(f"Stored API request mismatch: {rid}")
        if item["status"] == "completed":
            if not item.get("attempts"):
                raise ValueError(f"Completed item has no attempts: {rid}")
            path = (out_dir / item["label_path"]).resolve()
            if not path.is_relative_to(out_dir.resolve()):
                raise ValueError("Stored label path escapes the scoring directory")
            if sha256_file(path) != item["label_sha256"]:
                raise ValueError(f"Stored label changed: {rid}")
            label = read_json(path)
            response = read_json(out_dir / item["attempts"][-1]["response_path"])
            neutral = strict_json(request["user_message"])
            value = response_value(response, rid, neutral["essay"])
            if label != make_label(value, response, neutral, manifest["config"]["model"]):
                raise ValueError(f"Stored label differs from its validated response: {rid}")
            labels.append(label)
    return labels


def export_labels(out_dir: Path, labels: list[dict]) -> None:
    atomic_write_text(out_dir / "provisional_scores.jsonl",
                      "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in labels))


def load_completed_labels(out_dir: Path) -> list[dict]:
    out_dir = Path(out_dir).resolve()
    manifest = read_json(out_dir / "run_manifest.json")
    config = manifest["config"]
    packet_dir = project_path(config["packet_dir"])
    requests, schema = load_packet(packet_dir)
    if config != frozen_config(packet_dir, settings(config["model"], config["max_tokens"], config["effort"])):
        raise ValueError("Frozen scoring configuration changed")
    labels = verify_saved(out_dir, manifest, requests, schema)
    if (len(labels) != len(IDS)
            or manifest.get("status") != "provisional_labels_complete_pending_adjudication"):
        raise ValueError("Expected a completed 30-essay scoring run")
    if read_jsonl(out_dir / "provisional_scores.jsonl") != labels:
        raise ValueError("Score export differs from the verified labels")
    return labels


def score(packet_dir: Path, out_dir: Path, client: Any = None, *, resume: bool = False,
          options: dict | None = None, client_factory=None,
          retry_in_flight: tuple[str, ...] = ()) -> dict:
    packet_dir, out_dir = Path(packet_dir).resolve(), Path(out_dir).resolve()
    if out_dir.is_relative_to(packet_dir) or packet_dir.is_relative_to(out_dir):
        raise ValueError("Scoring output and public packet must be separate directories")
    requests, schema = load_packet(packet_dir)
    options = settings(**(options or {}))
    config = frozen_config(packet_dir, options)
    if retry_in_flight and (not resume or len(set(retry_in_flight)) != len(retry_in_flight)
                            or not set(retry_in_flight).issubset(IDS)):
        raise ValueError("--retry-in-flight requires --resume and unique S IDs")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = out_dir / "run_manifest.json"
        if manifest_path.exists():
            if not resume:
                raise ValueError("Scoring run exists; use --resume to continue")
            manifest = read_json(manifest_path)
            if manifest["config"] != config:
                raise ValueError("Frozen scoring configuration changed; use a new output directory")
        else:
            if resume or any(path.name != ".lock" for path in out_dir.iterdir()):
                raise ValueError("Cannot resume an absent run or reuse a nonempty directory")
            manifest = {"created_at": utc_now(), "config": config, "status": "in_progress",
                        "items": {rid: {"status": "pending", "attempts": []} for rid in IDS}}
        labels = verify_saved(out_dir, manifest, requests, schema)
        for rid in retry_in_flight:
            if manifest["items"][rid]["status"] != "in_flight":
                raise ValueError(f"{rid} is not in_flight")
        unresolved = [rid for rid in IDS if manifest["items"][rid]["status"] == "in_flight"
                      and rid not in retry_in_flight]
        if unresolved:
            raise ValueError(f"Interrupted requests: {', '.join(unresolved)}. Inspect logs/billing; "
                             "only then use --resume --retry-in-flight ID")
        if len(labels) < len(IDS) and client is None:
            if client_factory is None:
                raise ValueError("A client or client_factory is required for live scoring")
            client = client_factory()
        atomic_write_json(manifest_path, manifest)
        for request in requests:
            rid = request["review_id"]
            item = manifest["items"][rid]
            if item["status"] == "completed":
                continue
            if rid in retry_in_flight:
                item["attempts"][-1].update(status="interrupted_retry_acknowledged", acknowledged_at=utc_now())
            attempt_number = len(item["attempts"]) + 1
            stem = f"{rid}_attempt_{attempt_number}"
            request_path = out_dir / "attempts" / f"{stem}.request.json"
            response_path = out_dir / "attempts" / f"{stem}.response.json"
            label_path = out_dir / "labels" / f"{rid}.json"
            if any(path.exists() for path in (request_path, response_path, label_path)):
                raise ValueError(f"Untracked attempt or label exists: {rid}; inspect before retrying")
            payload = build_request(request, schema, options)
            atomic_write_json(request_path, payload)
            attempt = {"number": attempt_number, "status": "in_flight", "started_at": utc_now(),
                       "request_path": str(request_path.relative_to(out_dir)),
                       "request_sha256": sha256_file(request_path)}
            item["attempts"].append(attempt)
            item["status"] = "in_flight"
            manifest["status"] = "in_progress"
            atomic_write_json(manifest_path, manifest)
            print(f"Scoring {rid} (attempt {attempt_number})", flush=True)
            try:
                response = client.messages.create(**payload)
            except Exception as exc:
                # Avoid printing SDK response bodies, headers or credentials.
                attempt.update(status="api_error", error_type=type(exc).__name__, finished_at=utc_now())
                item["status"] = manifest["status"] = "api_error"
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{rid}: API error ({type(exc).__name__}); inspect before --resume") from None
            texts = [block.text for block in response.content if block.type == "text"]
            usage = (response.usage.model_dump() if hasattr(response.usage, "model_dump")
                     else vars(response.usage))
            record = {"review_id": rid, "response_id": response.id,
                      "model_returned": response.model, "stop_reason": response.stop_reason,
                      "usage": usage, "text_blocks": texts,
                      "content_block_types": [block.type for block in response.content],
                      "received_at": utc_now()}
            atomic_write_json(response_path, record)
            attempt.update(response_path=str(response_path.relative_to(out_dir)),
                           response_sha256=sha256_file(response_path))
            try:
                neutral = strict_json(request["user_message"])
                value = response_value(record, rid, neutral["essay"])
                label = make_label(value, record, neutral, options["model"])
            except ValueError as exc:
                attempt.update(status="invalid_response", validation_error=str(exc), finished_at=utc_now())
                item["status"] = manifest["status"] = "invalid_response"
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{rid}: invalid or incomplete response; inspect before --resume") from None
            atomic_write_json(label_path, label)
            attempt.update(status="completed", finished_at=utc_now())
            item.update(status="completed", label_path=str(label_path.relative_to(out_dir)),
                        label_sha256=sha256_file(label_path))
            atomic_write_json(manifest_path, manifest)
            labels = verify_saved(out_dir, manifest, requests, schema)
            export_labels(out_dir, labels)
        manifest.update(status="provisional_labels_complete_pending_adjudication")
        manifest.setdefault("completed_at", utc_now())
        atomic_write_json(manifest_path, manifest)
        export_labels(out_dir, labels)
        return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default=EFFORT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", nargs="+", choices=IDS, default=[])
    parser.add_argument("--preview", type=Path,
                        help="Write exact API payloads to a new file; no credentials, SDK or calls")
    args = parser.parse_args(argv)
    try:
        options = settings(args.model, args.max_tokens, args.effort)
        requests, schema = load_packet(args.packet_dir)
        if args.preview:
            if args.resume or args.retry_in_flight:
                raise ValueError("Preview cannot be combined with resume/retry")
            if args.preview.exists():
                raise ValueError("Preview file already exists; choose a new path")
            atomic_write_json(args.preview, {"api_calls": 0, "requests": [
                build_request(request, schema, options) for request in requests]})
            print(f"Offline preview: {args.preview}")
            return 0
        score(args.packet_dir, args.out_dir, resume=args.resume, options=options,
              client_factory=create_client, retry_in_flight=tuple(args.retry_in_flight))
        print(f"Scored {len(IDS)}/{len(IDS)} essays: {args.out_dir / 'provisional_scores.jsonl'}")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
