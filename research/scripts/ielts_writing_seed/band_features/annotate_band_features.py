#!/usr/bin/env python3
"""LLM-assisted band-feature annotation for the IELTS Writing Task 2 seed corpus.

Unit of work is one (essay x criterion) pair. Eligibility is two-stage in
metadata v4: 262 essays for CC/LR/GRA, 257 of those for TR = 1043 records. Each request carries the essay, its prompt, the prompt's
required_tasks, and the descriptors and feature levels for ONE criterion.

Two protocol rules are enforced here rather than left to discipline:

* No score reaches the annotator. Every score field is stripped from the record
  before the request is built, and the assembled request is scanned for score
  fields and band talk before it is sent. A leak aborts the run.
* Every feature value carries a verbatim quote. Quotes are checked against the
  essay text at response time, so a fabricated quote is rejected and retried
  instead of reaching human review.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import random
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256 as _sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = ROOT / ".env"

DEFAULT_ESSAYS = ROOT / "data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv"
DEFAULT_JOIN = ROOT / "data/ielts_writing_seed/essay_prompt_metadata/v4/essay_prompt_metadata.csv"
DEFAULT_SCHEMA = ROOT / "resources/schemas/band_feature_schema/v2/annotation_schema.json"
DEFAULT_LEVELS = ROOT / "resources/schemas/band_feature_schema/v2/feature_levels.csv"
DEFAULT_DESCRIPTORS = ROOT / "resources/shared/ielts_band_descriptors/writing_task2/v1/descriptors.csv"
DEFAULT_GUIDELINE = ROOT / "docs/protocols/band_annotation/v1/guidelines.md"
DEFAULT_SYSTEM_PROMPT = ROOT / "resources/prompts/band_features/v1/system.txt"
DEFAULT_USER_PROMPT = ROOT / "resources/prompts/band_features/v1/user.txt"
DEFAULT_RUN = ROOT / "experiments/band_annotation/runs/working"

GUIDELINE_BEGIN = "<!-- LLM-ANNOTATION-GUIDELINE-BEGIN -->"
GUIDELINE_END = "<!-- LLM-ANNOTATION-GUIDELINE-END -->"

PROTOCOL_VERSION = "1.0.0"
ANNOTATION_PROMPT_VERSION = "v001"
SCHEMA_VERSION = "band_feature_schema_v2"

CRITERIA = ["task_response", "coherence_cohesion", "lexical_resource", "grammatical_range_accuracy"]
CRITERION_NAMES = {
    "task_response": "Task Response",
    "coherence_cohesion": "Coherence and Cohesion",
    "lexical_resource": "Lexical Resource",
    "grammatical_range_accuracy": "Grammatical Range and Accuracy",
}
CRITERION_CODES = {
    "task_response": "TR", "coherence_cohesion": "CC",
    "lexical_resource": "LR", "grammatical_range_accuracy": "GRA",
}

# Anything matching these must never appear in an outgoing request.
SCORE_FIELDS = (
    "tr_score", "cc_score", "lr_score", "gra_score", "band_raw", "band_exact",
    "band_lower", "band_upper", "band_midpoint", "criterion_mean",
    "calculated_overall_band", "overall_comment", "tr_comment", "cc_comment",
    "lr_comment", "gra_comment",
)
BAND_TALK = re.compile(r"\bband\s*[0-9]", re.IGNORECASE)

# The only fields a record may carry into a request.
RECORD_FIELDS = ("record_id", "essay", "word_count", "canonical_prompt_id",
                 "canonical_prompt", "prompt_required_tasks")

# Twelve essays chosen to answer the pilot's real question: do the CC and LR
# features separate a band-5 essay from a band-7 one? Three at band 7 with
# per-criterion teacher comments, three at band 5, two mid, two low, and two
# with a large spread across criteria to test that features are judged
# independently. See docs/protocols/band_annotation/v1/guidelines.md 12.
PILOT_IDS = (
    "IA_1", "IA_11", "IA_16",
    "CHI_20", "CHI_21", "CHI_23",
    "IA_13", "CHI_100",
    "CHI_11", "CHI_116",
    # CHI_1 is retained for CC/LR/GRA only; the metadata sets its tr_eligible false.
    # CHI_118 was in the 2026-08-26 pilot and the metadata excludes it outright:
    # it is a course syllabus, not an essay. The pilot found that; see the run's
    # FINDINGS.md. Its four pilot records are void.
    "CHI_1",
)

REVIEW_STATIC = [
    "record_id", "criterion", "canonical_prompt_id", "prompt_required_tasks",
    "word_count",
]
REVIEW_TAIL = [
    "review_decision", "review_notes", "human_verified", "reviewed_at",
    "annotator_model", "annotation_prompt_version", "schema_version",
    "response_id", "annotated_at",
]


# --------------------------------------------------------------------------- io

def load_project_environment(path: Path = DEFAULT_ENV_FILE) -> None:
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            f"{path} exists, but python-dotenv is not installed. "
            "Run: python -m pip install -r requirements.txt"
        ) from exc
    load_dotenv(dotenv_path=path, override=False)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = _sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


_WRITE_LOCK = threading.Lock()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one line. Serialised so concurrent workers cannot interleave writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{number}: {exc}") from exc
    return out


@contextmanager
def exclusive_run_lock(manifest_path: Path):
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another run is already using {manifest_path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ------------------------------------------------------------------- prompt build

def load_llm_guideline(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if GUIDELINE_BEGIN not in text or GUIDELINE_END not in text:
        raise ValueError(f"{path} is missing the LLM guideline markers.")
    excerpt = text.split(GUIDELINE_BEGIN, 1)[1].split(GUIDELINE_END, 1)[0].strip()
    if not excerpt:
        raise ValueError(f"{path} has an empty LLM guideline section.")
    return excerpt


def descriptor_text(rows: list[dict[str, str]], criterion: str) -> str:
    code = CRITERION_CODES[criterion]
    selected = [r for r in rows if r["criterion_code"] == code]
    selected.sort(key=lambda r: (-int(r["band"]), int(r["clause_index"])))
    lines, band = [], None
    for row in selected:
        if row["band"] != band:
            band = row["band"]
            lines.append(f"\nBand {band}")
        polarity = "" if row["polarity"] == "positive" else f"  [polarity: {row['polarity']}]"
        lines.append(f"  - {row['clause_text']}{polarity}")
    return "\n".join(lines).strip()


def feature_level_text(rows: list[dict[str, str]], criterion: str) -> str:
    selected = [r for r in rows if r["criterion"] == criterion]
    order, seen = [], set()
    for row in selected:
        if row["feature_id"] not in seen:
            seen.add(row["feature_id"])
            order.append(row["feature_id"])
    lines = []
    for feature_id in order:
        levels = [r for r in selected if r["feature_id"] == feature_id]
        levels.sort(key=lambda r: int(r["level_ordinal"]))
        lines.append(f"\n{feature_id} — {levels[0]['feature_name']}")
        lines.append(f"  {levels[0]['feature_definition']}")
        for level in levels:
            bands = level["anchor_bands"].replace(";", ", ")
            lines.append(f"    {level['level_ordinal']} = {level['level_label']}   (band {bands})")
    return "\n".join(lines).strip()


def build_system_prompt(template: str, criterion: str, guideline: str,
                        descriptors: list[dict[str, str]], levels: list[dict[str, str]]) -> str:
    task_rule = ""
    if criterion == "task_response":
        task_rule = (
            "8. In TR1_tasks_attempted, give one entry per required task in the order supplied. "
            "Judge whether the essay attempts the task at all, not how well it does it."
        )
    return (
        template
        .replace("{{CRITERION_NAME}}", CRITERION_NAMES[criterion])
        .replace("{{ANNOTATION_GUIDELINE}}", guideline)
        .replace("{{DESCRIPTORS}}", descriptor_text(descriptors, criterion))
        .replace("{{FEATURE_LEVELS}}", feature_level_text(levels, criterion))
        .replace("{{TASK_RULE}}", task_rule)
    )


def build_user_prompt(template: str, criterion: str, record: dict[str, str]) -> str:
    tasks = [t for t in record["prompt_required_tasks"].split(";") if t]
    return (
        template
        .replace("{{CRITERION_NAME}}", CRITERION_NAMES[criterion])
        .replace("{{RECORD_ID}}", record["record_id"])
        .replace("{{PROMPT_TEXT}}", record["canonical_prompt"])
        .replace("{{REQUIRED_TASKS}}", "\n".join(f"  - {t}" for t in tasks))
        .replace("{{ESSAY_TEXT}}", record["essay"])
    )


def assert_record_is_score_free(record: dict[str, str]) -> None:
    """The record carried into a request must hold no score field at all.

    This is the structural guarantee: select_records builds each record from a
    fixed whitelist, and this asserts the whitelist was not widened by accident.
    """
    if set(record) != set(RECORD_FIELDS):
        unexpected = sorted(set(record) - set(RECORD_FIELDS))
        raise RuntimeError(
            f"Record {record.get('record_id')!r} carries unexpected fields: {unexpected}"
        )


def assert_no_score_leak(user_prompt: str, record_id: str) -> None:
    """No score or band may reach the annotator through the record.

    Only the user prompt is scanned. The system prompt is static per criterion
    and legitimately contains both band numbers, in the descriptor block, and
    the names of score fields, where the guideline explains why they are
    withheld. The essay and everything specific to it travel in the user prompt,
    so that is where a leak would appear.
    """
    lowered = user_prompt.lower()
    leaked = [field for field in SCORE_FIELDS if field in lowered]
    if leaked:
        raise RuntimeError(
            f"Refusing to send request for {record_id}: score fields in the user prompt: {leaked}"
        )
    if BAND_TALK.search(user_prompt):
        raise RuntimeError(
            f"Refusing to send request for {record_id}: band reference in the user prompt."
        )


# ---------------------------------------------------------------------- validate

def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def validate_annotation(annotation: dict[str, Any], record: dict[str, str],
                        criterion: str, sub_schema: dict[str, Any]) -> None:
    if annotation.get("record_id") != record["record_id"]:
        raise ValueError(
            f"record_id mismatch: got {annotation.get('record_id')!r}, "
            f"expected {record['record_id']!r}"
        )
    if annotation.get("criterion") != criterion:
        raise ValueError(f"criterion mismatch: got {annotation.get('criterion')!r}")

    properties = sub_schema["properties"]
    expected = set(sub_schema["required"])
    if set(annotation) != expected:
        raise ValueError(
            f"Unexpected keys: got {sorted(annotation)}, expected {sorted(expected)}"
        )

    essay = normalise(record["essay"])
    for key, value in annotation.items():
        if key in ("record_id", "criterion", "TR1_tasks_attempted"):
            continue
        allowed = properties[key]["properties"]["level"]["enum"]
        if value["level"] not in allowed:
            raise ValueError(f"{key}: level {value['level']} outside {allowed}")
        quote = (value.get("evidence_quote") or "").strip()
        if not quote:
            raise ValueError(f"{key}: empty evidence_quote")
        if quote.lower() != "none" and normalise(quote) not in essay:
            raise ValueError(
                f"{key}: evidence_quote is not a verbatim span of the essay: {quote[:80]!r}"
            )

    if criterion == "task_response":
        required = [t for t in record["prompt_required_tasks"].split(";") if t]
        given = [entry["task"] for entry in annotation["TR1_tasks_attempted"]]
        if given != required:
            raise ValueError(
                f"TR1_tasks_attempted must list the prompt's required_tasks in order. "
                f"Got {given}, expected {required}"
            )
        for entry in annotation["TR1_tasks_attempted"]:
            quote = (entry.get("evidence_quote") or "").strip()
            if quote.lower() != "none" and normalise(quote) not in essay:
                raise ValueError(
                    f"TR1_tasks_attempted[{entry['task']}]: quote not found in essay"
                )


# ------------------------------------------------------------------------- model

def resolve_api_key(args: argparse.Namespace) -> str | None:
    return os.getenv(args.api_key_env)


def create_client(args: argparse.Namespace, api_key: str):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Missing dependency. Run: python -m pip install -r requirements.txt") from exc
    kwargs: dict[str, Any] = {"api_key": api_key}
    if args.base_url:
        kwargs["base_url"] = args.base_url
    return OpenAI(**kwargs)


def call_model(client: Any, args: argparse.Namespace, system_prompt: str,
               user_prompt: str, sub_schema: dict[str, Any], criterion: str):
    name = f"ielts_band_features_{criterion}_v1"
    if args.provider == "openai-responses":
        request: dict[str, Any] = {
            "model": args.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "text": {"format": {"type": "json_schema", "name": name,
                                "strict": True, "schema": sub_schema}},
            "store": False,
        }
        if args.reasoning_effort != "none":
            request["reasoning"] = {"effort": args.reasoning_effort}
        response = client.responses.create(**request)
        return json.loads(response.output_text), response.id, response.usage

    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": name, "strict": True, "schema": sub_schema}},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Chat completion returned empty content.")
    return json.loads(content), response.id, response.usage


def usage_to_json(usage: Any) -> Any:
    if usage is None:
        return None
    return usage.model_dump(mode="json") if hasattr(usage, "model_dump") else usage


# --------------------------------------------------------------------------- run

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--essays", type=Path, default=DEFAULT_ESSAYS)
    parser.add_argument("--join", type=Path, default=DEFAULT_JOIN)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--levels", type=Path, default=DEFAULT_LEVELS)
    parser.add_argument("--descriptors", type=Path, default=DEFAULT_DESCRIPTORS)
    parser.add_argument("--guideline", type=Path, default=DEFAULT_GUIDELINE)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--user-prompt", type=Path, default=DEFAULT_USER_PROMPT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--provider", choices=["openai-responses", "openai-compatible-chat"],
                        default=os.getenv("ANNOTATION_PROVIDER", "openai-responses"))
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL") or os.getenv("OPENAI_ANNOTATION_MODEL"))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL"))
    parser.add_argument("--api-key-env", default=os.getenv("ANNOTATION_API_KEY_ENV", "ANNOTATION_API_KEY"))
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="high")
    parser.add_argument("--pilot", action="store_true", help="Run the fixed 12-essay pilot.")
    parser.add_argument("--ids", nargs="*", help="Annotate only these record IDs.")
    parser.add_argument("--criteria", nargs="*", choices=CRITERIA, default=CRITERIA)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build and check every request without calling the API.")
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.25)
    parser.add_argument("--concurrency", type=int,
                        default=int(os.getenv("ANNOTATION_CONCURRENCY", "1")),
                        help="Requests in flight at once. Default 1 (sequential). "
                             "Records are independent, so this changes wall-clock only.")
    return parser.parse_args()


def select_records(essays: list[dict[str, str]], join: dict[str, dict[str, str]],
                   args: argparse.Namespace) -> tuple[list[dict[str, str]], set[str]]:
    """Return the eligible records, and the subset whose TR label is usable.

    metadata v3 splits eligibility in two. `feature_extraction_status` gates the
    record entirely; `tr_eligible` gates Task Response alone, and is false for
    essays that are genuine Task 2 prose written to a different prompt — their
    CC/LR/GRA labels judge the text as text and stand, their TR label measures
    only off-topicness. Filtering on status alone would pull those into the
    Task Response profiles, which is the failure this column exists to prevent.
    """
    wanted = set(args.ids or (PILOT_IDS if args.pilot else []))
    out: list[dict[str, str]] = []
    tr_ok: set[str] = set()
    for row in essays:
        meta = join.get(row["record_id"])
        if not meta or meta["feature_extraction_status"] != "eligible":
            continue
        if wanted and row["record_id"] not in wanted:
            continue
        if "tr_eligible" not in meta:
            raise ValueError(
                f"{args.join} has no 'tr_eligible' column. This runner requires "
                "essay_prompt_metadata v3 or later; pass --join explicitly to override.")
        if meta["tr_eligible"] == "True":
            tr_ok.add(row["record_id"])
        out.append({
            "record_id": row["record_id"],
            "essay": row["essay"],
            "word_count": row["word_count"],
            "canonical_prompt_id": meta["canonical_prompt_id"],
            "canonical_prompt": meta["canonical_prompt"],
            "prompt_required_tasks": meta["prompt_required_tasks"],
        })
    if wanted:
        missing = wanted - {r["record_id"] for r in out}
        if missing:
            raise ValueError(f"Requested records are not eligible or not found: {sorted(missing)}")
    out.sort(key=lambda r: r["record_id"])
    if args.limit:
        out = out[: args.limit]
    return out, tr_ok & {r["record_id"] for r in out}


def review_fieldnames(levels: list[dict[str, str]]) -> list[str]:
    by_criterion: dict[str, list[str]] = {}
    for row in levels:
        ids = by_criterion.setdefault(row["criterion"], [])
        if row["feature_id"] not in ids:
            ids.append(row["feature_id"])
    columns = list(REVIEW_STATIC)
    for criterion in CRITERIA:
        for feature_id in by_criterion[criterion]:
            columns += [f"llm_{feature_id}", f"llm_{feature_id}_quote", f"llm_{feature_id}_note",
                        f"final_{feature_id}"]
        if criterion == "task_response":
            columns += ["llm_tasks_attempted", "final_tasks_attempted"]
    return columns + REVIEW_TAIL


def write_review_csv(path: Path, records: list[dict[str, Any]], levels: list[dict[str, str]],
                     lookup: dict[str, dict[str, str]]) -> None:
    """Rebuild the review sheet, preserving any human columns already filled."""
    existing = {}
    if path.exists():
        for row in read_csv(path):
            existing[(row["record_id"], row["criterion"])] = row
    fieldnames = review_fieldnames(levels)
    rows = []
    for record in records:
        annotation = record["annotation"]
        key = (record["record_id"], record["criterion"])
        previous = existing.get(key, {})
        meta = lookup[record["record_id"]]
        row: dict[str, Any] = {
            "record_id": record["record_id"], "criterion": record["criterion"],
            "canonical_prompt_id": meta["canonical_prompt_id"],
            "prompt_required_tasks": meta["prompt_required_tasks"],
            "word_count": meta["word_count"],
            "annotator_model": record["model"],
            "annotation_prompt_version": ANNOTATION_PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "response_id": record["response_id"], "annotated_at": record["annotated_at"],
        }
        for key_name, value in annotation.items():
            if key_name in ("record_id", "criterion"):
                continue
            if key_name == "TR1_tasks_attempted":
                row["llm_tasks_attempted"] = ";".join(
                    f"{e['task']}={'yes' if e['attempted'] else 'no'}" for e in value)
                row["final_tasks_attempted"] = previous.get("final_tasks_attempted", "")
                continue
            row[f"llm_{key_name}"] = value["level"]
            row[f"llm_{key_name}_quote"] = value["evidence_quote"]
            row[f"llm_{key_name}_note"] = value.get("note") or ""
            row[f"final_{key_name}"] = previous.get(f"final_{key_name}", "")
        for column in REVIEW_TAIL[:4]:
            row[column] = previous.get(column, "")
        rows.append(row)
    rows.sort(key=lambda r: (r["record_id"], CRITERIA.index(r["criterion"])))
    atomic_write_csv(path, rows, fieldnames)


def run(args: argparse.Namespace) -> int:
    run_dir = args.run_dir
    model_dir, review_dir = run_dir / "model_outputs", run_dir / "human_review"
    raw_path = model_dir / "annotations.jsonl"
    error_path = model_dir / "errors.jsonl"
    manifest_path = model_dir / "run_manifest.json"
    review_path = review_dir / "band_features.csv"

    if args.overwrite:
        for path in (raw_path, error_path, manifest_path, review_path):
            if path.exists():
                path.unlink()

    essays = read_csv(args.essays)
    join = {r["record_id"]: r for r in read_csv(args.join)}
    levels = read_csv(args.levels)
    descriptors = read_csv(args.descriptors)
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    guideline = load_llm_guideline(args.guideline)
    system_template = args.system_prompt.read_text(encoding="utf-8")
    user_template = args.user_prompt.read_text(encoding="utf-8")

    records, tr_ok = select_records(essays, join, args)
    lookup = {r["record_id"]: r for r in records}
    # The review sheet is rebuilt from EVERY successful annotation in the run, not
    # only from the records this invocation selected. A targeted re-run such as
    # `--ids CHI_3` must never shrink the sheet to the records it touched, which
    # is exactly what happened on 2026-09-15 before this lookup existed.
    if args.ids or args.pilot or args.limit:
        every_record, _ = select_records(
            essays, join, argparse.Namespace(**{**vars(args), "ids": None, "pilot": False, "limit": None}))
        sheet_lookup = {r["record_id"]: r for r in every_record}
    else:
        sheet_lookup = lookup
    work = [(record, criterion) for record in records for criterion in args.criteria
            if criterion != "task_response" or record["record_id"] in tr_ok]
    if not work:
        print("Nothing to annotate.", file=sys.stderr)
        return 1

    done = {(r["record_id"], r["criterion"]) for r in read_jsonl(raw_path) if r.get("status") == "ok"}
    pending = [item for item in work if (item[0]["record_id"], item[1]) not in done]

    skipped_tr = sorted({r["record_id"] for r in records} - tr_ok)
    print(f"essays: {len(records)}  criteria: {len(args.criteria)}  "
          f"records: {len(work)}  already done: {len(done)}  pending: {len(pending)}")
    if skipped_tr and "task_response" in args.criteria:
        print(f"task_response skipped for {len(skipped_tr)} off-topic essays "
              f"(tr_eligible=False): {', '.join(skipped_tr)}")

    system_prompts = {
        criterion: build_system_prompt(system_template, criterion, guideline, descriptors, levels)
        for criterion in args.criteria
    }

    key_set = bool(os.getenv(args.api_key_env))
    config_line = (f"config: provider={args.provider} model={args.model!r} "
                   f"effort={args.reasoning_effort} concurrency={max(1, args.concurrency)} "
                   f"base_url={args.base_url or '(default)'} "
                   f"api_key ${args.api_key_env}={'set' if key_set else 'NOT SET'}")

    if args.dry_run:
        print(config_line)
        for record, criterion in pending:
            assert_record_is_score_free(record)
            user_prompt = build_user_prompt(user_template, criterion, record)
            assert_no_score_leak(user_prompt, record["record_id"])
        if not pending:
            print("dry run OK — nothing pending; every selected record is already annotated.")
            print("Use --overwrite to rebuild this run from scratch.")
            return 0
        sample_record, sample_criterion = pending[0]
        print(f"dry run OK — {len(pending)} requests built, no score leak detected")
        print(f"  system prompt ({sample_criterion}): "
              f"{len(system_prompts[sample_criterion])} chars")
        print(f"  user prompt ({sample_record['record_id']}): "
              f"{len(build_user_prompt(user_template, sample_criterion, sample_record))} chars")
        if not args.model or not key_set:
            print("\nA real run would fail: model or API key is unresolved. "
                  "Check .env, or pass --model / --api-key-env.", file=sys.stderr)
            return 1
        return 0

    if not pending:
        print("Nothing pending; every selected record is already annotated.")
        return 0

    if not args.model:
        raise RuntimeError("No model configured. Set ANNOTATION_MODEL or pass --model.")
    api_key = resolve_api_key(args)
    if not api_key:
        raise RuntimeError(f"No API key found in ${args.api_key_env}.")
    client = create_client(args, api_key)

    with exclusive_run_lock(manifest_path):
        atomic_write_json(manifest_path, {
            "protocol_version": PROTOCOL_VERSION,
            "annotation_prompt_version": ANNOTATION_PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "annotation_unit": "essay_x_criterion",
            "provider": args.provider, "model": args.model,
            "base_url": args.base_url or "",
            "reasoning_effort": args.reasoning_effort,
            "concurrency": max(1, args.concurrency),
            "essays": len(records), "criteria": args.criteria, "records": len(work),
            "selected_record_ids": [r["record_id"] for r in records],
            "essays_source": {"path": str(args.essays), "sha256": sha256(args.essays)},
            "join": {"path": str(args.join), "sha256": sha256(args.join)},
            "schema": {"path": str(args.schema), "sha256": sha256(args.schema)},
            "levels": {"path": str(args.levels), "sha256": sha256(args.levels)},
            "descriptors": {"path": str(args.descriptors), "sha256": sha256(args.descriptors)},
            "guideline": {"path": str(args.guideline), "sha256": sha256(args.guideline)},
            "system_prompt": {"path": str(args.system_prompt), "sha256": sha256(args.system_prompt)},
            "user_prompt": {"path": str(args.user_prompt), "sha256": sha256(args.user_prompt)},
            "api_key_env": args.api_key_env, "api_key_stored": False,
            "runner": {"path": str(Path(__file__).relative_to(ROOT)),
                       "sha256": sha256(Path(__file__)), "argv": sys.argv[1:]},
        })

        # Every (record, criterion) request is independent: same system prompt for the
        # criterion, same model, same reasoning effort, no state carried between calls.
        # Running them concurrently changes wall-clock and the line order in
        # annotations.jsonl, and nothing else. The review sheet is sorted before writing.
        progress = {"done": 0, "failures": 0}
        counter_lock = threading.Lock()
        total = len(pending)

        def annotate_one(item: tuple[dict[str, str], str]) -> None:
            record, criterion = item
            sub_schema = schema["$defs"][criterion]
            assert_record_is_score_free(record)
            user_prompt = build_user_prompt(user_template, criterion, record)
            assert_no_score_leak(user_prompt, record["record_id"])

            for attempt in range(1, args.max_retries + 1):
                try:
                    annotation, response_id, usage = call_model(
                        client, args, system_prompts[criterion], user_prompt, sub_schema, criterion)
                    validate_annotation(annotation, record, criterion, sub_schema)
                except Exception as exc:  # nothesis/qa: BLE001 - recorded, then retried
                    append_jsonl(error_path, {
                        "status": "error", "record_id": record["record_id"],
                        "criterion": criterion, "model": args.model, "attempt": attempt,
                        "retryable": attempt < args.max_retries,
                        "error_type": type(exc).__name__, "error": str(exc),
                        "occurred_at": datetime.now(timezone.utc).isoformat(),
                    })
                    if attempt == args.max_retries:
                        with counter_lock:
                            progress["failures"] += 1
                            progress["done"] += 1
                            index = progress["done"]
                        print(f"  [{index}/{total}] {record['record_id']} "
                              f"{criterion}: FAILED — {exc}", file=sys.stderr)
                        return
                    # Exponential backoff with jitter. Concurrency makes rate-limit
                    # replies likely, and un-jittered retries would resynchronise the
                    # workers into a thundering herd against the same limit.
                    time.sleep(args.sleep * (2 ** (attempt - 1)) * (1 + random.random()))
                    continue

                append_jsonl(raw_path, {
                    "status": "ok", "record_id": record["record_id"], "criterion": criterion,
                    "annotation": annotation, "provider": args.provider, "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "protocol_version": PROTOCOL_VERSION,
                    "annotation_prompt_version": ANNOTATION_PROMPT_VERSION,
                    "schema_version": SCHEMA_VERSION, "response_id": response_id,
                    "annotated_at": datetime.now(timezone.utc).isoformat(),
                    "retry_count": attempt - 1, "usage": usage_to_json(usage),
                })
                with counter_lock:
                    progress["done"] += 1
                    index = progress["done"]
                print(f"  [{index}/{total}] {record['record_id']} {criterion}: ok")
                if args.concurrency == 1:
                    time.sleep(args.sleep)
                return

        workers = max(1, args.concurrency)
        if workers == 1:
            for item in pending:
                annotate_one(item)
        else:
            print(f"running {workers} requests in flight")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(annotate_one, pending))
        failures = progress["failures"]

        successes = [r for r in read_jsonl(raw_path) if r.get("status") == "ok"]
        merged = [{"record_id": r["record_id"], "criterion": r["criterion"],
                   "annotation": r["annotation"], "model": r["model"],
                   "response_id": r["response_id"], "annotated_at": r["annotated_at"]}
                  for r in successes if r["record_id"] in sheet_lookup]
        write_review_csv(review_path, merged, levels, sheet_lookup)
        print(f"\nwrote {len(merged)} rows to {review_path}")
        if failures:
            print(f"{failures} records failed after {args.max_retries} attempts.", file=sys.stderr)
            return 1
    return 0


def main() -> int:
    # The .env must be loaded before parse_args, because several argument
    # defaults are read from the environment at the moment the parser is built.
    try:
        load_project_environment()
        return run(parse_args())
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
