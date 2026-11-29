#!/usr/bin/env python3
"""Build the unified IELTS Writing Task 2 seed corpus from frozen inputs.

The script:
1. verifies every frozen input against CHECKSUMS_SHA256.txt;
2. maps four source-specific schemas into the versioned unified-corpus record schema;
3. derives stable prompt IDs, length fields, criterion means, and evidence tiers;
4. performs strict dataset-level quality checks; and
5. writes the enriched corpus, unique-prompt table, QC report, and run manifest.

Frozen source files are read-only inputs and are never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)

DEFAULT_INPUT_DIR = ROOT / "data/ielts_writing_seed/sources/v1"
DEFAULT_SCHEMA = ROOT / "resources/schemas/unified_corpus/v1/record_schema.json"
DEFAULT_OUTPUT = ROOT / "data/ielts_writing_seed/corpus/working/unified_seed_essays.csv"
DEFAULT_PROMPTS_OUTPUT = ROOT / "data/ielts_writing_seed/corpus/working/collected_prompt_variants.csv"
DEFAULT_MANIFEST = ROOT / "data/ielts_writing_seed/corpus/working/build_manifest.json"
DEFAULT_QC_REPORT = ROOT / "data/ielts_writing_seed/corpus/working/quality_control_report.md"

CHILLIES_CORRECTED_IDS = {"CHI_82", "CHI_92", "CHI_133", "CHI_138", "CHI_142"}


@dataclass(frozen=True)
class SourceConfig:
    key: str
    filename: str
    source_file_label: str
    expected_rows: int
    source_code: str
    id_prefix: str
    comment_layout: str
    default_comment_method: str


SOURCES = (
    SourceConfig(
        key="ms",
        filename="ms_seed_essays.csv",
        source_file_label="ielts-seed-corpus - 1_source_ms_clean.csv",
        expected_rows=115,
        source_code="ielts_center_1",
        id_prefix="MS_",
        comment_layout="overall",
        default_comment_method="teacher_written",
    ),
    SourceConfig(
        key="hf",
        filename="hf_teacher_model_essays.csv",
        source_file_label="ielts-seed-corpus - 2_source_hf_clean.csv",
        expected_rows=15,
        source_code="ielts_center_2",
        id_prefix="HF_",
        comment_layout="criterion",
        default_comment_method="teacher_written",
    ),
    SourceConfig(
        key="ielts_advantage",
        filename="ielts_advantage_seed_essays.csv",
        source_file_label="ielts-seed-corpus - 3_source_ielts_advantage_clean.csv",
        expected_rows=40,
        source_code="ielts_center_3",
        id_prefix="IA_",
        comment_layout="criterion",
        default_comment_method="llm_generated_conditioned_on_teacher_scores",
    ),
    SourceConfig(
        key="chillies",
        filename="chillies_seed_essays.csv",
        source_file_label="ielts-seed-corpus - 4_source_chillies_clean.csv",
        expected_rows=118,
        source_code="ielts_center_4",
        id_prefix="CHI_",
        comment_layout="overall",
        default_comment_method="teacher_written",
    ),
)

PROMPT_COLUMNS = [
    "prompt_id",
    "prompt",
    "prompt_sha256",
    "essay_count",
    "source_codes",
    "question_type",
    "primary_topic",
    "secondary_topics",
    "required_tasks",
    "stance_requirement",
    "annotation_status",
    "review_status",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompts-output", type=Path, default=DEFAULT_PROMPTS_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--qc-report", type=Path, default=DEFAULT_QC_REPORT)
    parser.add_argument(
        "--confirm-chillies-corrections",
        action="store_true",
        help=(
            "Mark the five corrected Chillies overall bands as human_verified. "
            "Use only after explicit teacher confirmation."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing processed outputs. Frozen inputs are never replaced.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Build and validate in memory without writing output files.",
    )
    return parser.parse_args()


def parse_checksum_manifest(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Checksum manifest not found: {path}")
    checksums: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Invalid checksum line {line_number} in {path}")
        digest, filename = parts
        checksums[filename] = digest.lower()
    return checksums


def verify_frozen_inputs(input_dir: Path) -> dict[str, str]:
    checksum_path = input_dir / "CHECKSUMS_SHA256.txt"
    expected = parse_checksum_manifest(checksum_path)
    required_files = {source.filename for source in SOURCES}
    if set(expected) != required_files:
        missing = sorted(required_files - set(expected))
        unexpected = sorted(set(expected) - required_files)
        raise ValueError(
            f"Checksum manifest does not match expected sources; "
            f"missing={missing}, unexpected={unexpected}"
        )

    actual: dict[str, str] = {}
    for source in SOURCES:
        path = input_dir / source.filename
        if not path.exists():
            raise FileNotFoundError(f"Frozen source not found: {path}")
        digest = sha256_file(path)
        actual[source.filename] = digest
        if digest != expected[source.filename]:
            raise RuntimeError(
                f"Frozen input checksum mismatch for {source.filename}: "
                f"expected {expected[source.filename]}, found {digest}"
            )
    return actual


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        if any(field is None or not field.strip() for field in reader.fieldnames):
            raise ValueError(f"CSV contains a blank header: {path}")
        return list(reader)


def require_columns(rows: list[dict[str, str]], columns: Iterable[str], source: str) -> None:
    if not rows:
        raise ValueError(f"Source is empty: {source}")
    missing = set(columns) - set(rows[0])
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")


def normalize_prompt(prompt: str) -> str:
    normalized = unicodedata.normalize("NFC", prompt)
    return " ".join(normalized.split()).lower()


def prompt_identity(prompt: str) -> tuple[str, str, str]:
    normalized = normalize_prompt(prompt)
    full_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"PR_{full_hash[:12]}", full_hash, normalized


def is_word_character(character: str) -> bool:
    return bool(character) and unicodedata.category(character)[0] in {"L", "N"}


def word_count(text: str) -> int:
    """Count Unicode letter/number tokens with internal apostrophes or hyphens."""
    count = 0
    in_token = False
    for index, character in enumerate(text):
        if is_word_character(character):
            if not in_token:
                count += 1
            in_token = True
            continue
        if (
            character in {"'", "’", "-"}
            and in_token
            and index + 1 < len(text)
            and is_word_character(text[index + 1])
        ):
            continue
        in_token = False
    return count


def parse_decimal(value: str | None, field: str, record_id: str) -> Decimal | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        number = Decimal(text)
    except Exception as exc:
        raise ValueError(f"{record_id}: invalid numeric {field}={text!r}") from exc
    if number < 0 or number > 9:
        raise ValueError(f"{record_id}: {field} outside 0-9: {number}")
    return number


def validate_half_band(value: Decimal | None, field: str, record_id: str) -> None:
    if value is not None and value * 2 != (value * 2).to_integral_value():
        raise ValueError(f"{record_id}: {field} is not a 0.5-band increment: {value}")


def round_to_half(value: Decimal) -> Decimal:
    return (value * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2


def format_band(value: Decimal | None) -> str:
    return "" if value is None else f"{value:.1f}"


def format_decimal(value: Decimal | None) -> str:
    if value is None:
        return ""
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def source_columns(config: SourceConfig) -> set[str]:
    common = {
        "id", "prompt", "essay", "text_source", "authorship_type",
        "score_source", "comment_source", "label_type",
    }
    if config.key == "ms":
        return common | {"band_raw", "band_lower", "band_upper", "band_midpoint", "comment"}
    score_fields = {"band", "tr_score", "cc_score", "lr_score", "gra_score"}
    if config.comment_layout == "criterion":
        comment_fields = {"tr_comment", "cc_comment", "lr_comment", "gra_comment"}
    else:
        comment_fields = {"comment"}
    if config.key == "ielts_advantage":
        comment_fields.add("comment_method")
    return common | score_fields | comment_fields


def evidence_assignment(config: SourceConfig, label_type: str) -> tuple[str, str]:
    if config.key in {"ielts_advantage", "chillies"}:
        return (
            "tier_1_human_scored_learner_exact",
            "primary_exact_learner_evidence",
        )
    if config.key == "ms" and label_type == "exact":
        return (
            "tier_2_teacher_estimated_learner_exact",
            "supplementary_exact_learner_evidence",
        )
    if config.key == "ms" and label_type == "interval":
        return (
            "tier_3_teacher_estimated_learner_interval",
            "interval_range_evidence",
        )
    if config.key == "hf":
        return (
            "tier_4_verified_teacher_model_exact",
            "upper_band_model_reference",
        )
    raise ValueError(f"Unsupported evidence assignment: {config.key}/{label_type}")


def transform_row(
    raw: dict[str, str],
    config: SourceConfig,
    source_row: int,
    confirm_chillies_corrections: bool,
) -> dict[str, Any]:
    record_id = raw["id"].strip()
    prompt = raw["prompt"]
    essay = raw["essay"]
    if not record_id.startswith(config.id_prefix):
        raise ValueError(f"Unexpected ID prefix in {config.filename}: {record_id}")
    if not prompt.strip() or not essay.strip():
        raise ValueError(f"{record_id}: prompt or essay is empty")
    if raw["text_source"].strip() != config.source_code:
        raise ValueError(
            f"{record_id}: source_code mismatch; expected {config.source_code}, "
            f"found {raw['text_source']!r}"
        )

    prompt_id, _, _ = prompt_identity(prompt)
    label_type = raw["label_type"].strip()
    if label_type not in {"exact", "interval"}:
        raise ValueError(f"{record_id}: invalid label_type={label_type!r}")

    band_raw = (raw.get("band_raw") or raw.get("band") or "").strip()
    if not band_raw:
        raise ValueError(f"{record_id}: missing band_raw")

    band_exact: Decimal | None = None
    band_lower: Decimal | None = None
    band_upper: Decimal | None = None
    band_midpoint: Decimal | None = None
    if label_type == "exact":
        band_exact = parse_decimal(band_raw, "band_exact", record_id)
        validate_half_band(band_exact, "band_exact", record_id)
        if config.key == "ms" and any((raw.get(name) or "").strip() for name in ("band_lower", "band_upper", "band_midpoint")):
            raise ValueError(f"{record_id}: exact MS label unexpectedly contains interval fields")
    else:
        if config.key != "ms":
            raise ValueError(f"{record_id}: interval labels are only expected in MS")
        band_lower = parse_decimal(raw.get("band_lower"), "band_lower", record_id)
        band_upper = parse_decimal(raw.get("band_upper"), "band_upper", record_id)
        source_midpoint = parse_decimal(raw.get("band_midpoint"), "band_midpoint", record_id)
        validate_half_band(band_lower, "band_lower", record_id)
        validate_half_band(band_upper, "band_upper", record_id)
        if band_lower is None or band_upper is None or source_midpoint is None:
            raise ValueError(f"{record_id}: incomplete interval fields")
        if band_lower >= band_upper:
            raise ValueError(f"{record_id}: band_lower must be below band_upper")
        band_midpoint = (band_lower + band_upper) / 2
        if source_midpoint != band_midpoint:
            raise ValueError(
                f"{record_id}: stored midpoint {source_midpoint} != calculated {band_midpoint}"
            )

    criterion_values: list[Decimal | None]
    if config.key == "ms":
        criterion_values = [None, None, None, None]
    else:
        criterion_values = [
            parse_decimal(raw.get(field), field, record_id)
            for field in ("tr_score", "cc_score", "lr_score", "gra_score")
        ]
        for field, value in zip(("tr_score", "cc_score", "lr_score", "gra_score"), criterion_values):
            validate_half_band(value, field, record_id)

    if any(value is None for value in criterion_values) and any(value is not None for value in criterion_values):
        raise ValueError(f"{record_id}: criterion scores must be all present or all null")

    if all(value is not None for value in criterion_values):
        typed_values = [value for value in criterion_values if value is not None]
        criterion_mean = sum(typed_values, Decimal("0")) / Decimal("4")
        calculated_overall = round_to_half(criterion_mean)
        if band_exact is None:
            raise ValueError(f"{record_id}: criterion scores require an exact band")
        consistency = "consistent" if band_exact == calculated_overall else "inconsistent"
    else:
        criterion_mean = None
        calculated_overall = None
        consistency = "not_applicable"

    if config.comment_layout == "overall":
        overall_comment = (raw.get("comment") or "").strip() or None
        criterion_comments = [None, None, None, None]
    else:
        overall_comment = None
        criterion_comments = [
            (raw.get(field) or "").strip() or None
            for field in ("tr_comment", "cc_comment", "lr_comment", "gra_comment")
        ]
    if overall_comment is None and all(comment is None for comment in criterion_comments):
        raise ValueError(f"{record_id}: no comments available")

    comment_method = (raw.get("comment_method") or config.default_comment_method).strip()
    if config.key == "ielts_advantage":
        comment_verification = "not_human_verified"
    else:
        comment_verification = "human_verified"

    if (
        config.key == "chillies"
        and record_id in CHILLIES_CORRECTED_IDS
        and not confirm_chillies_corrections
    ):
        score_verification = "mechanically_corrected_pending_confirmation"
    else:
        score_verification = "human_verified"

    evidence_tier, feature_use_role = evidence_assignment(config, label_type)
    essay_word_count = word_count(essay)

    return {
        "record_id": record_id,
        "source_row": source_row,
        "source_code": config.source_code,
        "source_file": config.source_file_label,
        "prompt_id": prompt_id,
        "prompt": prompt,
        "essay": essay,
        "authorship_type": raw["authorship_type"].strip(),
        "label_type": label_type,
        "band_raw": band_raw,
        "band_exact": format_band(band_exact),
        "band_lower": format_band(band_lower),
        "band_upper": format_band(band_upper),
        "band_midpoint": format_decimal(band_midpoint),
        "tr_score": format_band(criterion_values[0]),
        "cc_score": format_band(criterion_values[1]),
        "lr_score": format_band(criterion_values[2]),
        "gra_score": format_band(criterion_values[3]),
        "criterion_mean": format_decimal(criterion_mean),
        "calculated_overall_band": format_band(calculated_overall),
        "score_consistency_status": consistency,
        "overall_comment": overall_comment or "",
        "tr_comment": criterion_comments[0] or "",
        "cc_comment": criterion_comments[1] or "",
        "lr_comment": criterion_comments[2] or "",
        "gra_comment": criterion_comments[3] or "",
        "score_source": raw["score_source"].strip(),
        "comment_source": raw["comment_source"].strip(),
        "comment_method": comment_method,
        "score_verification_status": score_verification,
        "comment_verification_status": comment_verification,
        "word_count": essay_word_count,
        "underlength_flag": essay_word_count < 250,
        "evidence_tier": evidence_tier,
        "feature_use_role": feature_use_role,
        "inclusion_status": "included",
        "exclusion_reason": "",
    }


def build_rows(
    input_dir: Path,
    confirm_chillies_corrections: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    output: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    for config in SOURCES:
        path = input_dir / config.filename
        raw_rows = read_csv(path)
        require_columns(raw_rows, source_columns(config), config.filename)
        if len(raw_rows) != config.expected_rows:
            raise ValueError(
                f"{config.filename}: expected {config.expected_rows} rows, found {len(raw_rows)}"
            )
        source_counts[config.key] = len(raw_rows)
        output.extend(
            transform_row(row, config, source_row, confirm_chillies_corrections)
            for source_row, row in enumerate(raw_rows, 1)
        )
    return output, source_counts


def build_prompt_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    full_hashes: dict[str, str] = {}
    normalized_by_id: dict[str, str] = {}
    for record in records:
        prompt_id, full_hash, normalized = prompt_identity(str(record["prompt"]))
        if prompt_id in full_hashes and full_hashes[prompt_id] != full_hash:
            raise ValueError(f"Prompt-ID collision detected: {prompt_id}")
        full_hashes[prompt_id] = full_hash
        normalized_by_id[prompt_id] = normalized
        grouped[prompt_id].append(record)

    prompt_rows: list[dict[str, Any]] = []
    for prompt_id in sorted(grouped):
        members = grouped[prompt_id]
        canonical_prompt = members[0]["prompt"]
        if any(normalize_prompt(str(member["prompt"])) != normalized_by_id[prompt_id] for member in members):
            raise ValueError(f"Prompt normalization mismatch for {prompt_id}")
        prompt_rows.append(
            {
                "prompt_id": prompt_id,
                "prompt": canonical_prompt,
                "prompt_sha256": full_hashes[prompt_id],
                "essay_count": len(members),
                "source_codes": ";".join(sorted({str(member["source_code"]) for member in members})),
                "question_type": "",
                "primary_topic": "",
                "secondary_topics": "",
                "required_tasks": "",
                "stance_requirement": "",
                "annotation_status": "pending",
                "review_status": "pending",
            }
        )
    return prompt_rows


def validate_schema_contract(schema: dict[str, Any]) -> list[str]:
    properties = list(schema.get("properties", {}))
    required = list(schema.get("required", []))
    order = list(schema.get("x-csv-column-order", []))
    errors: list[str] = []
    if set(properties) != set(required):
        errors.append("Schema properties and required fields differ.")
    if set(properties) != set(order):
        errors.append("Schema properties and CSV column order differ.")
    if len(order) != len(set(order)):
        errors.append("CSV column order contains duplicates.")
    return errors


def validate_dataset(
    records: list[dict[str, Any]],
    prompt_rows: list[dict[str, Any]],
    schema: dict[str, Any],
) -> list[str]:
    errors = validate_schema_contract(schema)
    column_order = schema["x-csv-column-order"]
    expected_columns = set(column_order)
    if len(records) != 288:
        errors.append(f"Expected 288 records, found {len(records)}.")
    ids = [str(record["record_id"]) for record in records]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate record_id values detected.")
    if any(set(record) != expected_columns for record in records):
        errors.append("One or more records do not match the schema column set.")
    essay_keys = [unicodedata.normalize("NFC", str(record["essay"]).strip()).lower() for record in records]
    if len(essay_keys) != len(set(essay_keys)):
        errors.append("Duplicate essays detected in the unified corpus.")
    inconsistent = [
        str(record["record_id"])
        for record in records
        if record["score_consistency_status"] == "inconsistent"
    ]
    if inconsistent:
        errors.append(f"Score inconsistencies detected: {inconsistent}")
    for record in records:
        if bool(record["underlength_flag"]) != (int(record["word_count"]) < 250):
            errors.append(f"{record['record_id']}: underlength flag mismatch.")
        if record["label_type"] == "exact":
            if not record["band_exact"] or any(
                record[field] for field in ("band_lower", "band_upper", "band_midpoint")
            ):
                errors.append(f"{record['record_id']}: invalid exact-band representation.")
        elif record["label_type"] == "interval":
            if record["band_exact"] or not all(
                record[field] for field in ("band_lower", "band_upper", "band_midpoint")
            ):
                errors.append(f"{record['record_id']}: invalid interval-band representation.")
            if record["feature_use_role"] != "interval_range_evidence":
                errors.append(f"{record['record_id']}: interval used in an invalid evidence role.")
    prompt_ids = {str(row["prompt_id"]) for row in prompt_rows}
    if prompt_ids != {str(record["prompt_id"]) for record in records}:
        errors.append("Prompt-table coverage does not match essay-table prompt IDs.")
    if sum(int(row["essay_count"]) for row in prompt_rows) != len(records):
        errors.append("Prompt-table essay counts do not reconcile to the corpus.")
    return errors


def counter_dict(values: Iterable[Any]) -> dict[str, int]:
    counts = Counter(str(value) for value in values)
    return dict(sorted(counts.items(), key=lambda item: item[0]))


def build_statistics(
    records: list[dict[str, Any]],
    prompt_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_source: dict[str, dict[str, Any]] = {}
    for config in SOURCES:
        rows = [record for record in records if record["source_code"] == config.source_code]
        by_source[config.key] = {
            "records": len(rows),
            "unique_prompts": len({record["prompt_id"] for record in rows}),
            "exact": sum(record["label_type"] == "exact" for record in rows),
            "interval": sum(record["label_type"] == "interval" for record in rows),
            "underlength": sum(bool(record["underlength_flag"]) for record in rows),
        }
    exact_rows = [record for record in records if record["label_type"] == "exact"]
    return {
        "records": len(records),
        "unique_prompts": len(prompt_rows),
        "exact_labels": sum(record["label_type"] == "exact" for record in records),
        "interval_labels": sum(record["label_type"] == "interval" for record in records),
        "learner_essays": sum(record["authorship_type"] == "learner_essay" for record in records),
        "teacher_essays": sum(record["authorship_type"] == "teacher_essay" for record in records),
        "underlength": sum(bool(record["underlength_flag"]) for record in records),
        "score_consistency": counter_dict(record["score_consistency_status"] for record in records),
        "score_verification": counter_dict(record["score_verification_status"] for record in records),
        "evidence_tiers": counter_dict(record["evidence_tier"] for record in records),
        "exact_band_distribution": counter_dict(record["band_exact"] for record in exact_rows),
        "by_source": by_source,
    }


def render_qc_report(
    statistics: dict[str, Any],
    input_hashes: dict[str, str],
    corrected_confirmed: bool,
) -> str:
    source_rows = "\n".join(
        f"| {key} | {value['records']} | {value['unique_prompts']} | "
        f"{value['exact']} | {value['interval']} | {value['underlength']} |"
        for key, value in statistics["by_source"].items()
    )
    band_rows = "\n".join(
        f"| {band} | {count} |"
        for band, count in statistics["exact_band_distribution"].items()
    )
    hash_rows = "\n".join(
        f"| `{filename}` | `{digest}` |" for filename, digest in input_hashes.items()
    )
    correction_note = (
        "The five corrected Chillies bands were marked human-verified because "
        "`--confirm-chillies-corrections` was supplied."
        if corrected_confirmed
        else "The five corrected Chillies bands remain marked "
        "`mechanically_corrected_pending_confirmation`."
    )
    return f"""# Seed Corpus Enrichment QC Report v1

## Result

The frozen inputs passed checksum validation, schema mapping, duplicate checks,
label-granularity checks, derived-field reconciliation, and score-consistency checks.

## Corpus summary

- Records: {statistics['records']}
- Unique prompts: {statistics['unique_prompts']}
- Exact labels: {statistics['exact_labels']}
- Interval labels: {statistics['interval_labels']}
- Learner essays: {statistics['learner_essays']}
- Teacher essays: {statistics['teacher_essays']}
- Essays below 250 words: {statistics['underlength']}

| Source | Records | Unique prompts | Exact | Interval | Underlength |
|---|---:|---:|---:|---:|---:|
{source_rows}

## Exact-band distribution

| Band | Records |
|---:|---:|
{band_rows}

## Score consistency

```json
{json.dumps(statistics['score_consistency'], indent=2)}
```

## Verification note

{correction_note}

## Verified frozen inputs

| File | SHA-256 |
|---|---|
{hash_rows}

## Interpretation

`underlength_flag` is an analytical feature and does not automatically exclude a record.
Interval-labelled MS essays remain range-level evidence and are not treated as exact labels.
"""


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def ensure_outputs_available(paths: Iterable[Path], overwrite: bool) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing outputs without --overwrite: " + ", ".join(existing)
        )


def main() -> int:
    args = parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    input_hashes = verify_frozen_inputs(args.input_dir)
    records, source_counts = build_rows(
        args.input_dir,
        confirm_chillies_corrections=args.confirm_chillies_corrections,
    )
    prompt_rows = build_prompt_rows(records)
    errors = validate_dataset(records, prompt_rows, schema)
    statistics = build_statistics(records, prompt_rows)

    validation_summary = {
        "valid": not errors,
        "errors": errors,
        "statistics": statistics,
        "source_counts": source_counts,
        "input_checksums_verified": True,
    }
    if errors:
        print(json.dumps(validation_summary, ensure_ascii=False, indent=2))
        return 1

    if args.validate_only:
        print(json.dumps(validation_summary, ensure_ascii=False, indent=2))
        return 0

    output_paths = [args.output, args.prompts_output, args.manifest, args.qc_report]
    ensure_outputs_available(output_paths, args.overwrite)

    atomic_write_csv(
        args.output,
        records,
        schema["x-csv-column-order"],
        extrasaction="raise",
    )
    atomic_write_csv(
        args.prompts_output,
        prompt_rows,
        PROMPT_COLUMNS,
        extrasaction="raise",
    )
    qc_text = render_qc_report(
        statistics,
        input_hashes,
        corrected_confirmed=args.confirm_chillies_corrections,
    )
    atomic_write_text(args.qc_report, qc_text)

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest = {
        "dataset": "unified_seed_corpus_v1",
        "schema_version": schema.get("schema_version"),
        "generated_at": timestamp,
        "processing_script": str(Path(__file__).relative_to(ROOT)),
        "processing_script_sha256": sha256_file(Path(__file__)),
        "schema_file": str(args.schema.relative_to(ROOT) if args.schema.is_relative_to(ROOT) else args.schema),
        "schema_sha256": sha256_file(args.schema),
        "git_commit": git_commit(),
        "parameters": {
            "confirm_chillies_corrections": args.confirm_chillies_corrections,
        },
        "inputs": [
            {
                "path": str((args.input_dir / source.filename).relative_to(ROOT)),
                "sha256": input_hashes[source.filename],
                "records": source.expected_rows,
            }
            for source in SOURCES
        ],
        "outputs": {
            "corpus": {
                "path": str(args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output),
                "sha256": sha256_file(args.output),
            },
            "prompts": {
                "path": str(args.prompts_output.relative_to(ROOT) if args.prompts_output.is_relative_to(ROOT) else args.prompts_output),
                "sha256": sha256_file(args.prompts_output),
            },
            "qc_report": {
                "path": str(args.qc_report.relative_to(ROOT) if args.qc_report.is_relative_to(ROOT) else args.qc_report),
                "sha256": sha256_file(args.qc_report),
            },
        },
        "statistics": statistics,
        "validation": {"valid": True, "errors": []},
    }
    atomic_write_json(args.manifest, manifest)

    print(
        json.dumps(
            {
                "valid": True,
                "output": str(args.output),
                "prompts_output": str(args.prompts_output),
                "manifest": str(args.manifest),
                "qc_report": str(args.qc_report),
                "statistics": statistics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
