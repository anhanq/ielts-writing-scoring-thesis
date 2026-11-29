#!/usr/bin/env python3
"""Prepare the frozen neutral TN14 Claude packet offline; never call a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_score_spectrum_qualification as study
from scripts.synthetic_generation import tn14_scoring_protocol as protocol
from scripts.synthetic_generation import score_fresh_prompt_pilot as core


def build_packet(run: Path, out: Path) -> dict:
    run, out = run.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError("Use a new packet directory separate from the frozen generation run")
    bundle = study.load_bundle()
    manifest = study.read_json(run / "run_manifest.json")
    study.verify_run(run, manifest, bundle)
    if (manifest.get("candidate_count") != 150 or manifest.get("export_status") != "complete"
            or manifest.get("status") != "complete_pending_labeling_and_review"):
        raise ValueError("All 150 TN14 responses and final neutral exports are required")
    source = run / "scoring_inputs.jsonl"
    inputs = core.read_jsonl(source)
    protocol.validate_inputs(inputs)
    rubric, digest = protocol.rubric_helper.load_rubric()
    schema = protocol.expected_schema()
    prompt = protocol.make_scoring_prompt(rubric, schema)
    requests = [{"review_id": x["review_id"], "system_prompt": prompt,
                 "user_message": json.dumps(x, ensure_ascii=False)} for x in inputs]
    provenance = {"source_run": core.portable_path(run),
                  "source_run_manifest_sha256": sha256_file(run / "run_manifest.json"),
                  "source_inputs_sha256": sha256_file(source)}
    out.mkdir(parents=True, exist_ok=False)
    atomic_write_text(out / "scoring_inputs.jsonl", source.read_text(encoding="utf-8"))
    atomic_write_text(out / "scoring_prompt.txt", prompt + "\n")
    atomic_write_json(out / "scoring_output.schema.json", schema)
    atomic_write_text(out / "scoring_requests.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in requests))
    packet = {"prepared_at": core.utc_now(), "status": "prepared_not_scored", "candidate_count": 150,
              "prompt_version": protocol.PROTOCOL, "builder_sha256": sha256_file(Path(__file__)),
              "protocol_sha256": sha256_file(Path(protocol.__file__)),
              "rubric_path": core.portable_path(protocol.rubric_helper.RUBRIC), "rubric_sha256": digest,
              **provenance, "api_calls_during_preparation": 0,
              "files": {name: sha256_file(out / name) for name in protocol.PACKET_FILES}}
    atomic_write_json(out / protocol.MANIFEST_FILE, packet)
    protocol.load_packet(out)
    return packet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=protocol.BASE / "runs/run_01")
    parser.add_argument("--packet-dir", type=Path, default=protocol.DEFAULT_PACKET)
    args = parser.parse_args(argv)
    try:
        build_packet(args.run_dir, args.packet_dir)
        print("Prepared 150 neutral TN14 requests; API calls: 0")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Packet preparation stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
