#!/usr/bin/env python3
"""Build the active canonical prompt corpus and its auditable exclusion log."""

import csv
import hashlib
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import read_csv

PROMPTS_FILE = (
    ROOT
    / "data/ielts_writing_seed/corpus/frozen/v1/"
      "collected_prompt_variants.csv"
)

MAPPING_FILE = (
    ROOT
    / "experiments/prompt_deduplication/"
      "canonical_mapping_v1/canonical_prompt_mapping.csv"
)

EXCLUSIONS_FILE = (
    ROOT
    / "resources/schemas/prompt_quality/v1/"
      "canonical_prompt_exclusions.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data/ielts_writing_seed/prompts/working/"
      "canonical_prompts.csv"
)

EXCLUSIONS_OUTPUT_FILE = (
    ROOT
    / "data/ielts_writing_seed/prompts/working/"
      "excluded_canonical_prompts.csv"
)

OUTPUT_FIELDS = [
    "canonical_prompt_id",
    "canonical_prompt",
    "canonical_prompt_sha256",
    "variant_count",
    "variant_prompt_ids",
    "essay_count",
    "source_codes",
    "duplicate_group_id",
    "canonical_selection_method",
]

EXCLUSION_POLICY_FIELDS = [
    "exclusion_status",
    "exclusion_reason",
    "decision_basis",
    "evidence_summary",
    "decided_by",
    "decided_at",
    "policy_version",
]
EXCLUSION_OUTPUT_FIELDS = OUTPUT_FIELDS + EXCLUSION_POLICY_FIELDS


def split_values(value):
    return {
        item.strip()
        for item in value.split(";")
        if item.strip()
    }


def normalize_prompt(prompt):
    """Apply the same normalization used to create prompt_id and prompt_sha256."""
    normalized = unicodedata.normalize("NFC", prompt)
    return " ".join(normalized.split()).lower()


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_exclusion_policy(exclusion_rows, canonical_ids):
    required = {"canonical_prompt_id", *EXCLUSION_POLICY_FIELDS}
    if exclusion_rows:
        missing_columns = required - set(exclusion_rows[0])
        if missing_columns:
            raise ValueError(
                f"Exclusion policy is missing columns: {sorted(missing_columns)}"
            )

    exclusion_ids = [row["canonical_prompt_id"].strip() for row in exclusion_rows]
    if len(exclusion_ids) != len(set(exclusion_ids)):
        raise ValueError("Duplicate canonical_prompt_id in exclusion policy.")

    unknown_ids = sorted(set(exclusion_ids) - canonical_ids)
    if unknown_ids:
        raise ValueError(f"Exclusion policy contains unknown IDs: {unknown_ids}")

    invalid_status = sorted(
        row["canonical_prompt_id"]
        for row in exclusion_rows
        if row["exclusion_status"].strip() != "exclude"
    )
    if invalid_status:
        raise ValueError(
            "Every active exclusion-policy row must use exclusion_status=exclude: "
            f"{invalid_status}"
        )

    incomplete = sorted(
        row["canonical_prompt_id"]
        for row in exclusion_rows
        if any(not row[field].strip() for field in EXCLUSION_POLICY_FIELDS)
    )
    if incomplete:
        raise ValueError(f"Incomplete exclusion policy rows: {incomplete}")


def build_canonical_rows(prompt_rows, mapping_rows):
    """Materialize all canonical groups before applying quality exclusions."""
    prompts_by_id = {
        row["prompt_id"]: row
        for row in prompt_rows
    }

    prompt_ids = set(prompts_by_id)
    mapping_ids = {
        row["prompt_id"]
        for row in mapping_rows
    }

    if prompt_ids != mapping_ids:
        missing_from_mapping = sorted(prompt_ids - mapping_ids)
        unknown_in_mapping = sorted(mapping_ids - prompt_ids)

        raise ValueError(
            "Prompt/mapping ID mismatch. "
            f"Missing from mapping: {missing_from_mapping}; "
            f"Unknown in mapping: {unknown_in_mapping}"
        )

    variants_by_canonical = defaultdict(list)

    for mapping in mapping_rows:
        variants_by_canonical[
            mapping["canonical_prompt_id"]
        ].append(mapping)

    output_rows = []

    for canonical_id in sorted(variants_by_canonical):
        if canonical_id not in prompts_by_id:
            raise ValueError(
                f"Canonical prompt does not exist: {canonical_id}"
            )

        canonical_source_row = prompts_by_id[canonical_id]
        variant_mappings = variants_by_canonical[canonical_id]

        variant_ids = sorted(
            row["prompt_id"]
            for row in variant_mappings
        )

        variant_prompt_rows = [
            prompts_by_id[prompt_id]
            for prompt_id in variant_ids
        ]

        source_codes = set()
        total_essay_count = 0

        for row in variant_prompt_rows:
            source_codes.update(
                split_values(row["source_codes"])
            )
            total_essay_count += int(row["essay_count"])

        duplicate_group_ids = {
            row["duplicate_group_id"]
            for row in variant_mappings
            if row["duplicate_group_id"]
        }

        if len(duplicate_group_ids) > 1:
            raise ValueError(
                f"Multiple duplicate groups for {canonical_id}: "
                f"{sorted(duplicate_group_ids)}"
            )

        duplicate_group_id = (
            next(iter(duplicate_group_ids))
            if duplicate_group_ids
            else ""
        )

        canonical_prompt = canonical_source_row["prompt"]

        calculated_hash = hashlib.sha256(
            normalize_prompt(canonical_prompt).encode("utf-8")
        ).hexdigest()

        stored_hash = canonical_source_row["prompt_sha256"]

        if calculated_hash != stored_hash:
            raise ValueError(
                f"Prompt hash mismatch for {canonical_id}"
            )

        output_rows.append({
            "canonical_prompt_id": canonical_id,
            "canonical_prompt": canonical_prompt,
            "canonical_prompt_sha256": stored_hash,
            "variant_count": len(variant_ids),
            "variant_prompt_ids": ";".join(variant_ids),
            "essay_count": total_essay_count,
            "source_codes": ";".join(sorted(source_codes)),
            "duplicate_group_id": duplicate_group_id,
            "canonical_selection_method": (
                "manual_pairwise_transitive_winner"
                if len(variant_ids) > 1
                else "self_no_confirmed_duplicate"
            ),
        })

    if len(output_rows) != 121:
        raise ValueError(
            f"Expected 121 canonical prompts, "
            f"found {len(output_rows)}"
        )

    if sum(int(row["essay_count"]) for row in output_rows) != 288:
        raise ValueError(
            "Aggregated essay count does not equal 288."
        )

    return output_rows


def apply_exclusions(canonical_rows, exclusion_rows):
    canonical_ids = {row["canonical_prompt_id"] for row in canonical_rows}
    validate_exclusion_policy(exclusion_rows, canonical_ids)
    policy_by_id = {
        row["canonical_prompt_id"]: row for row in exclusion_rows
    }

    active_rows = []
    excluded_rows = []
    for row in canonical_rows:
        policy = policy_by_id.get(row["canonical_prompt_id"])
        if policy is None:
            active_rows.append(row)
            continue
        excluded_rows.append(
            {
                **row,
                **{field: policy[field] for field in EXCLUSION_POLICY_FIELDS},
            }
        )

    if len(active_rows) + len(excluded_rows) != len(canonical_rows):
        raise ValueError("Active and excluded partitions do not cover the corpus.")
    if {row["canonical_prompt_id"] for row in active_rows}.intersection(
        row["canonical_prompt_id"] for row in excluded_rows
    ):
        raise ValueError("A canonical prompt appears in both output partitions.")
    return active_rows, excluded_rows


def main():
    prompt_rows = read_csv(PROMPTS_FILE)
    mapping_rows = read_csv(MAPPING_FILE)
    exclusion_rows = read_csv(EXCLUSIONS_FILE)
    canonical_rows = build_canonical_rows(prompt_rows, mapping_rows)
    active_rows, excluded_rows = apply_exclusions(canonical_rows, exclusion_rows)

    write_csv(OUTPUT_FILE, active_rows, OUTPUT_FIELDS)
    write_csv(
        EXCLUSIONS_OUTPUT_FILE,
        excluded_rows,
        EXCLUSION_OUTPUT_FIELDS,
    )

    print({
        "canonical_prompts_before_exclusion": len(canonical_rows),
        "active_canonical_prompts": len(active_rows),
        "excluded_canonical_prompts": len(excluded_rows),
        "active_essay_count": sum(
            int(row["essay_count"])
            for row in active_rows
        ),
        "output": str(OUTPUT_FILE),
        "exclusion_log": str(EXCLUSIONS_OUTPUT_FILE),
    })


if __name__ == "__main__":
    main()
