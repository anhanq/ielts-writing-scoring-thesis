#!/usr/bin/env python3
"""Score the frozen F001–F010 packet with Claude; preview is entirely offline.

Only the public rubric, neutral ID, question and essay enter each independent
request. Examiner scores, targets, controls and private mappings are never read.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file

DEFAULT_PACKET = ROOT / "experiments/fresh_prompt_pilot/v1/scoring_packet_v1"
DEFAULT_OUTPUT = ROOT / "experiments/fresh_prompt_pilot/v1/scoring_run_01"
MODEL = "claude-opus-5-5"
IDS = tuple(f"F{i:03d}" for i in range(1, 11))
CRITERIA = ("TR", "CC", "LR", "GRA")
PROTOCOL = "task2_scoring_provisional_halfband_v1"
MAX_TOKENS = 16384
EFFORT = "medium"
PACKET_FILES = ("scoring_inputs.jsonl", "scoring_requests.jsonl", "scoring_prompt.txt",
                "scoring_output.schema.json")
LABEL_STATUS = "provisional_model_label_pending_adjudication"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def strict_json(text: str) -> Any:
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("Non-finite JSON value")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def read_json(path: Path) -> Any:
    return strict_json(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Empty JSONL or blank record: {path}")
    return [strict_json(line) for line in lines]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def portable_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def input_hash(value: dict) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def load_packet(packet_dir: Path) -> tuple[list[dict], dict]:
    manifest = read_json(packet_dir / "review_packet_manifest.json")
    if manifest["prompt_version"] != PROTOCOL:
        raise ValueError("Unexpected scoring protocol")
    for name in PACKET_FILES:
        if sha256_file(packet_dir / name) != manifest["files"][name]:
            raise ValueError(f"Frozen scoring packet changed: {name}")
    source = project_path(manifest["source_run"])
    if sha256_file(source / "run_manifest.json") != manifest["source_run_manifest_sha256"]:
        raise ValueError("Source generation manifest changed")
    if sha256_file(source / "scoring_inputs.jsonl") != manifest["source_inputs_sha256"]:
        raise ValueError("Source neutral essays changed")
    if sha256_file(packet_dir / "scoring_inputs.jsonl") != manifest["source_inputs_sha256"]:
        raise ValueError("Packet does not exactly copy the source neutral essays")
    if sha256_file(project_path(manifest["rubric_path"])) != manifest["rubric_sha256"]:
        raise ValueError("Frozen public rubric changed")
    inputs = read_jsonl(packet_dir / "scoring_inputs.jsonl")
    requests = read_jsonl(packet_dir / "scoring_requests.jsonl")
    if len(inputs) != 10 or len(requests) != 10:
        raise ValueError("Expected exactly ten neutral records")
    prompt = (packet_dir / "scoring_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    for rid, item, request in zip(IDS, inputs, requests):
        if not isinstance(item, dict) or set(item) != {"review_id", "prompt", "essay"} or item["review_id"] != rid:
            raise ValueError(f"Unexpected neutral input: {rid}")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in ("prompt", "essay")):
            raise ValueError(f"Missing question or essay: {rid}")
        if set(request) != {"review_id", "system_prompt", "user_message"}:
            raise ValueError(f"Unexpected request fields: {rid}")
        if request["review_id"] != rid or request["system_prompt"] != prompt:
            raise ValueError(f"Prompt or ID mismatch: {rid}")
        if strict_json(request["user_message"]) != item:
            raise ValueError(f"Request differs from the neutral essay: {rid}")
    return requests, read_json(packet_dir / "scoring_output.schema.json")


def api_schema(original: dict) -> dict:
    """Locally validate constraints not supported by the API output grammar."""
    unsupported = {"minimum", "maximum", "minLength", "maxLength", "maxItems"}

    def simplify(node):
        if isinstance(node, dict):
            return {key: simplify(value) for key, value in node.items() if key not in unsupported}
        if isinstance(node, list):
            return [simplify(value) for value in node]
        return node

    return simplify(original)


def validate_band(value: Any) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 9 or value * 2 != int(value * 2):
        raise ValueError("Bands must be finite numbers from 0 to 9 in steps of 0.5")


def task2_scores(bands: dict[str, float]) -> tuple[float, float]:
    if set(bands) != set(CRITERIA):
        raise ValueError("Expected four criterion bands")
    for band in bands.values():
        validate_band(band)
    mean = sum(Decimal(str(bands[c])) for c in CRITERIA) / Decimal(4)
    rounded = (mean * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2
    return float(mean), float(rounded)


def validate_label(value: Any, review_id: str, essay: str) -> dict:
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
        validate_band(score["band"])
        if not isinstance(score["rationale"], str) or not score["rationale"].strip():
            raise ValueError(f"Empty {name} rationale")
        evidence = score["evidence"]
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 3:
            raise ValueError(f"Expected 1–3 {name} evidence quotes")
        if any(not isinstance(q, str) or not q.strip() or q not in essay for q in evidence):
            raise ValueError(f"{name} evidence is not an exact essay excerpt")
    return value


def make_label(value: dict, response: dict, neutral: dict, model: str = MODEL) -> dict:
    raw, rounded = task2_scores({c: value["criteria"][c]["band"] for c in CRITERIA})
    return {**value, "label_status": LABEL_STATUS, "scoring_protocol": PROTOCOL,
            "model_requested": model, "model_returned": response["model_returned"],
            "response_id": response["response_id"], "neutral_input_sha256": input_hash(neutral),
            "task2_mean_raw": raw, "task2_overall_provisional": rounded}


def settings(model: str = MODEL, max_tokens: int = MAX_TOKENS, effort: str = EFFORT) -> dict:
    if not model.strip() or type(max_tokens) is not int or max_tokens < 1024 or effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Invalid model, max_tokens (minimum 1024), or effort")
    return {"model": model, "max_tokens": max_tokens, "effort": effort}


def build_request(request: dict, schema: dict, options: dict) -> dict:
    return {"model": options["model"], "max_tokens": options["max_tokens"],
            "system": request["system_prompt"],
            "messages": [{"role": "user", "content": request["user_message"]}],
            "output_config": {"effort": options["effort"],
                              "format": {"type": "json_schema", "schema": api_schema(schema)}}}


def frozen_config(packet_dir: Path, options: dict) -> dict:
    return {**options, "packet_dir": portable_path(packet_dir),
            "packet_sha256": {name: sha256_file(packet_dir / name)
                              for name in (*PACKET_FILES, "review_packet_manifest.json")},
            "script_sha256": sha256_file(Path(__file__))}


def verify_saved(out_dir: Path, manifest: dict, requests: list[dict], schema: dict) -> list[dict]:
    if set(manifest["items"]) != set(IDS):
        raise ValueError("Stored run IDs changed")
    labels = []
    for request in requests:
        rid = request["review_id"]
        item = manifest["items"][rid]
        if item["status"] not in {"pending", "in_flight", "api_error", "invalid_response", "completed"}:
            raise ValueError(f"Unknown item status: {rid}")
        for attempt in item.get("attempts", []):
            for kind in ("request", "response"):
                if f"{kind}_path" in attempt:
                    path = out_dir / attempt[f"{kind}_path"]
                    if sha256_file(path) != attempt[f"{kind}_sha256"]:
                        raise ValueError(f"Stored {kind} changed: {rid}")
            if read_json(out_dir / attempt["request_path"]) != build_request(request, schema, manifest["config"]):
                raise ValueError(f"Stored API request mismatch: {rid}")
        if item["status"] == "completed":
            if not item.get("attempts"):
                raise ValueError(f"Completed item has no attempts: {rid}")
            path = out_dir / item["label_path"]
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


def response_value(response: dict, rid: str, essay: str) -> dict:
    texts = response["text_blocks"]
    if response["stop_reason"] != "end_turn" or len(texts) != 1:
        raise ValueError(f"Incomplete response ({response['stop_reason']}; {len(texts)} text blocks)")
    return validate_label(strict_json(texts[0]), rid, essay)


def export_labels(out_dir: Path, labels: list[dict]) -> None:
    atomic_write_text(out_dir / "provisional_scores.jsonl",
                      "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in labels))


def load_completed_labels(out_dir: Path) -> list[dict]:
    manifest = read_json(out_dir / "run_manifest.json")
    packet_dir = project_path(manifest["config"]["packet_dir"])
    requests, schema = load_packet(packet_dir)
    config = manifest["config"]
    if config != frozen_config(packet_dir, settings(config["model"], config["max_tokens"], config["effort"])):
        raise ValueError("Frozen scoring configuration changed")
    labels = verify_saved(out_dir, manifest, requests, schema)
    if len(labels) != 10 or manifest.get("status") != "provisional_labels_complete_pending_adjudication":
        raise ValueError("Expected a completed ten-essay scoring run")
    if read_jsonl(out_dir / "provisional_scores.jsonl") != labels:
        raise ValueError("Score export differs from the verified labels")
    return labels


def score(packet_dir: Path, out_dir: Path, client: Any = None, *, resume: bool = False,
          options: dict | None = None, client_factory=None, retry_in_flight: tuple[str, ...] = ()) -> dict:
    requests, schema = load_packet(packet_dir)
    options = settings(**(options or {}))
    config = frozen_config(packet_dir, options)
    if retry_in_flight and (not resume or not set(retry_in_flight).issubset(IDS)):
        raise ValueError("--retry-in-flight requires --resume and valid F IDs")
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
        unresolved = [rid for rid in IDS if manifest["items"][rid]["status"] == "in_flight" and rid not in retry_in_flight]
        if unresolved:
            raise ValueError(f"Interrupted requests: {', '.join(unresolved)}. Inspect logs/billing; only then use --resume --retry-in-flight ID")
        # No credentials or client are needed for a verified, completed resume.
        if len(labels) < 10 and client is None:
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
                       "request_path": str(request_path.relative_to(out_dir)), "request_sha256": sha256_file(request_path)}
            item["attempts"].append(attempt)
            item["status"] = "in_flight"
            manifest["status"] = "in_progress"
            atomic_write_json(manifest_path, manifest)
            print(f"Scoring {rid} ({attempt_number=})", flush=True)
            try:
                response = client.messages.create(**payload)
            except Exception as exc:
                # Do not expose SDK exception bodies, headers or credentials.
                attempt.update(status="api_error", error_type=type(exc).__name__, finished_at=utc_now())
                item["status"] = manifest["status"] = "api_error"
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{rid}: API error ({type(exc).__name__}); inspect before --resume") from None
            texts = [block.text for block in response.content if block.type == "text"]
            usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else vars(response.usage)
            record = {"review_id": rid, "response_id": response.id, "model_returned": response.model,
                      "stop_reason": response.stop_reason, "usage": usage, "text_blocks": texts,
                      "content_block_types": [block.type for block in response.content], "received_at": utc_now()}
            atomic_write_json(response_path, record)
            attempt.update(response_path=str(response_path.relative_to(out_dir)), response_sha256=sha256_file(response_path))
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
            item.update(status="completed", label_path=str(label_path.relative_to(out_dir)), label_sha256=sha256_file(label_path))
            atomic_write_json(manifest_path, manifest)
            labels = verify_saved(out_dir, manifest, requests, schema)
            export_labels(out_dir, labels)
        manifest.update(status="provisional_labels_complete_pending_adjudication")
        manifest.setdefault("completed_at", utc_now())
        atomic_write_json(manifest_path, manifest)
        export_labels(out_dir, labels)
        return manifest


def create_client():
    load_project_environment()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("ANTHROPIC_API_KEY is required in the shell or project .env")
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ValueError("Install dependencies: python3 -m pip install -r requirements.txt") from None
    # Explicit CLI resume, rather than implicit SDK retries, controls repeat calls.
    return Anthropic(api_key=key, max_retries=0, timeout=600.0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default=EFFORT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", nargs="+", choices=IDS, default=[])
    parser.add_argument("--preview", type=Path, help="Write exact API payloads to a new file; no credentials, SDK or calls")
    args = parser.parse_args(argv)
    try:
        options = settings(args.model, args.max_tokens, args.effort)
        requests, schema = load_packet(args.packet_dir)
        if args.preview:
            if args.resume or args.retry_in_flight:
                raise ValueError("Preview cannot be combined with resume/retry")
            if args.preview.exists():
                raise ValueError("Preview file already exists; choose a new path")
            atomic_write_json(args.preview, {"api_calls": 0, "requests": [build_request(r, schema, options) for r in requests]})
            print(f"Offline preview: {args.preview}")
            return 0
        score(args.packet_dir.resolve(), args.out_dir.resolve(), resume=args.resume, options=options,
              client_factory=create_client, retry_in_flight=tuple(args.retry_in_flight))
        print(f"Scored 10/10 essays: {args.out_dir / 'provisional_scores.jsonl'}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
