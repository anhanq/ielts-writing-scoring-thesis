#!/usr/bin/env python3
"""Annotate the author's final outside-corpus prompts with the frozen seed protocol.

The runner reuses protocol 2.1, prompt v004, schema v2, question taxonomy 2.2.0,
topic taxonomy 1.2.0 and seed validation. Source IDs remain in the mapping.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, read_csv, read_json
from scripts.shared.run_state import exclusive_run_lock
from scripts.ielts_writing_seed.prompt_annotation import annotate_prompt_metadata as seed

DEFAULT_SELECTION = ROOT / "data/external_prompts/selected_prompts.csv"
DEFAULT_RUN_DIR = (
    ROOT / "experiments/prompt_annotation/external/runs/"
    "run_2026-10-01_protocol-v2.1_v004_main"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL") or os.getenv("OPENAI_ANNOTATION_MODEL"))
    parser.add_argument("--provider", choices=["openai-responses", "openai-compatible-chat"],
                        default=os.getenv("ANNOTATION_PROVIDER", "openai-responses"))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL"))
    parser.add_argument("--api-key-env", default=os.getenv("ANNOTATION_API_KEY_ENV", "ANNOTATION_API_KEY"))
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="high")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.25)
    return parser.parse_args()


def seed_arguments(args: argparse.Namespace) -> argparse.Namespace:
    run_dir = args.run_dir.resolve()
    return argparse.Namespace(
        input=args.input.resolve(), schema=seed.DEFAULT_SCHEMA,
        guideline=seed.DEFAULT_GUIDELINE, question_taxonomy=seed.DEFAULT_QUESTION_TAXONOMY,
        topic_taxonomy=seed.DEFAULT_TOPIC_TAXONOMY, system_prompt=seed.DEFAULT_SYSTEM_PROMPT,
        user_prompt=seed.DEFAULT_USER_PROMPT, provider=args.provider, model=args.model,
        base_url=args.base_url, api_key_env=args.api_key_env, reasoning_effort=args.reasoning_effort,
        raw_output=run_dir / "model_outputs/annotations.jsonl",
        error_output=run_dir / "model_outputs/errors.jsonl",
        review_output=run_dir / "human_review/prompt_annotations.csv",
        run_manifest=run_dir / "model_outputs/run_manifest.json",
        pilot=False, ids=None, limit=None, overwrite=False, dry_run=args.dry_run,
        max_retries=args.max_retries, sleep=args.sleep,
    )


def prepare_id_mapping(args: argparse.Namespace) -> None:
    """Persist every source ID, including aliases and incomplete prompts."""
    source_rows = read_csv(args.input)
    rows = seed.read_source_rows(args.input)
    seed_ids = {row["canonical_prompt_id"] for row in read_csv(seed.DEFAULT_INPUT)}
    canonical_by_id = {row["external_prompt_id"]: row["canonical_prompt_id"] for row in rows}
    first_by_canonical = {row["canonical_prompt_id"]: row["external_prompt_id"] for row in rows}
    records = []
    for row in source_rows:
        source_id = row["id"].strip()
        prompt = row["question"].strip()
        schema_id, full_hash, _ = seed.prompt_identity(prompt)
        status = (
            "needs_source_verification" if not seed.TASK_INSTRUCTION_RE.search(prompt)
            else "exact_seed_overlap" if schema_id in seed_ids
            else "annotate" if source_id in canonical_by_id
            else "exact_duplicate"
        )
        records.append({
            "external_prompt_id": source_id,
            "canonical_prompt_id": schema_id,
            "canonical_prompt_sha256": full_hash,
            "canonical_prompt": prompt,
            "source": row["source"],
            "source_url": row["link"],
            "annotation_status": status,
            "annotation_source_id": first_by_canonical.get(schema_id, ""),
        })
    mapping = {
        "source_path": str(args.input),
        "source_sha256": seed.sha256(args.input),
        "id_method": "seed_corpus_prompt_identity_NFC_whitespace_lower_sha256_12",
        "source_records": len(source_rows),
        "annotation_records": len(rows),
        "records": records,
    }
    path = args.run_manifest.parent.parent / "input/prompt_id_mapping.json"
    if path.exists():
        if read_json(path) != mapping:
            raise ValueError("Existing source-to-PR mapping differs from the final CSV")
    else:
        atomic_write_json(path, mapping)


def main() -> int:
    try:
        load_project_environment()
        args = seed_arguments(parse_args())
        # A dry run creates the review sheet; both modes hold the same run lock.
        with exclusive_run_lock(args.run_manifest):
            prepare_id_mapping(args)
            return seed.run_annotation(args)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
