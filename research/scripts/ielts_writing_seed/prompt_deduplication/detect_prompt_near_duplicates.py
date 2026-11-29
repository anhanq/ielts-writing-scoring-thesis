#!/usr/bin/env python3
"""Generate auditable near-duplicate candidates for frozen IELTS prompts.

This script never merges, edits, or deletes prompts. It compares every prompt
pair using deterministic text and task-instruction signals, writes a pair-level
review table, connected candidate groups, and a provenance manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import (
    atomic_write_csv,
    atomic_write_json,
    read_csv,
    sha256_file as sha256,
)

DEFAULT_INPUT = (
    ROOT
    / "data/ielts_writing_seed/corpus/frozen/v1/collected_prompt_variants.csv"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/prompt_deduplication/review_v1"
DEFAULT_CANDIDATES = DEFAULT_OUTPUT_DIR / "candidate_pairs.csv"
DEFAULT_GROUPS = DEFAULT_OUTPUT_DIR / "candidate_groups.csv"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "detection_manifest.json"

METHOD_VERSION = "1.0.0"
DEFAULT_CHAR_THRESHOLD = 0.84
DEFAULT_TOKEN_SORT_THRESHOLD = 0.90
DEFAULT_TOKEN_JACCARD_THRESHOLD = 0.78
DEFAULT_BODY_THRESHOLD = 0.90
DEFAULT_BODY_FULL_FLOOR = 0.75

TASK_TAIL_PATTERNS = [
    re.compile(
        r"\bdiscus{1,2}\s+both\s+(?:these\s+|the\s+)?(?:views|sides)"
        r"(?:\s+and\s+give\s+(?:your|you)\s+(?:own\s+)?opinion)?[.?!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdiscus{1,2}\s+(?:the\s+)?advantages?\s+and\s+disadvantages?"
        r"(?:\s+of\s+this)?[.?!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"\bto\s+what\s+extent\b.*$", re.IGNORECASE),
    re.compile(r"\bdo\s+(?:you|the\s+advantages|advantages)\b.*$", re.IGNORECASE),
]

CANDIDATE_COLUMNS = [
    "pair_id",
    "prompt_id_a",
    "prompt_id_b",
    "source_codes_a",
    "source_codes_b",
    "prompt_a",
    "prompt_b",
    "normalized_exact",
    "char_similarity",
    "token_sort_similarity",
    "token_jaccard",
    "body_similarity",
    "max_similarity",
    "task_signature_a",
    "task_signature_b",
    "task_signature_conflict",
    "candidate_reason",
    "review_priority",
    "review_decision",
    "selected_canonical_prompt_id",
    "source_verification_required",
    "review_notes",
    "reviewer",
    "reviewed_at",
]

GROUP_COLUMNS = [
    "candidate_group_id",
    "member_count",
    "prompt_ids",
    "pair_count",
    "highest_similarity",
    "lowest_similarity",
    "contains_task_signature_conflict",
    "review_status",
    "group_notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--candidates-output", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--groups-output", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--char-threshold", type=float, default=DEFAULT_CHAR_THRESHOLD)
    parser.add_argument(
        "--token-sort-threshold",
        type=float,
        default=DEFAULT_TOKEN_SORT_THRESHOLD,
    )
    parser.add_argument(
        "--token-jaccard-threshold",
        type=float,
        default=DEFAULT_TOKEN_JACCARD_THRESHOLD,
    )
    parser.add_argument("--body-threshold", type=float, default=DEFAULT_BODY_THRESHOLD)
    parser.add_argument(
        "--body-full-floor", type=float, default=DEFAULT_BODY_FULL_FLOOR
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing detection outputs."
    )
    return parser.parse_args()


def normalize_prompt(text: str) -> str:
    """Normalize transport/typographic variation without correcting wording."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    replacements = {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def prompt_body(text: str) -> str:
    """Remove only a recognized final task directive for an auxiliary score."""
    body = unicodedata.normalize("NFKC", text or "").strip()
    for pattern in TASK_TAIL_PATTERNS:
        updated = pattern.sub("", body).strip(" .?!")
        if updated != body.strip(" .?!"):
            body = updated
            break
    return normalize_prompt(body)


def ratio(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def token_sort_ratio(left: str, right: str) -> float:
    return ratio(" ".join(sorted(left.split())), " ".join(sorted(right.split())))


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 0.0


def task_signature(text: str) -> str:
    """Detect response structure independently of lexical similarity."""
    value = normalize_prompt(text)
    has_discuss_both = bool(
        re.search(r"\bdiscus{1,2} both (?:these |the )?(?:views|sides)\b", value)
    )
    has_opinion = bool(
        re.search(r"\bgive (?:your|you) (?:own )?opinion\b", value)
    )
    if has_discuss_both and has_opinion:
        return "discussion_opinion"
    if has_discuss_both:
        return "discussion_only_source_check"
    if "outweigh" in value and "advantage" in value and "disadvantage" in value:
        return "advantages_outweigh_disadvantages"
    if re.search(r"\bdiscus{1,2} (?:the )?advantages? and disadvantages?\b", value):
        return "advantages_disadvantages"
    if "positive or negative" in value:
        return "positive_negative_development"
    if "to what extent" in value or "agree or disagree" in value:
        return "opinion"
    causal = bool(re.search(r"\b(?:cause|causes|reason|reasons|problem|problems)\b", value))
    solution = bool(
        re.search(r"\b(?:solution|solutions|solve|measure|measures|action|actions)\b", value)
    )
    if causal and solution:
        return "causes_solutions"
    if (text or "").count("?") >= 2:
        return "two_part_question"
    if re.search(r"\b(?:do you think|what is your opinion|which|should)\b", value):
        return "direct_opinion_or_question"
    return "other_explicit_task"


def validate_source(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Input prompt table is empty.")
    required = {"prompt_id", "prompt", "source_codes"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    ids = [row["prompt_id"].strip() for row in rows]
    if any(not value for value in ids):
        raise ValueError("One or more prompt IDs are empty.")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt_id values exist in the input table.")
    if any(not row["prompt"].strip() for row in rows):
        raise ValueError("One or more prompt texts are empty.")


def pair_metrics(left: dict[str, str], right: dict[str, str]) -> dict[str, Any]:
    norm_left = normalize_prompt(left["prompt"])
    norm_right = normalize_prompt(right["prompt"])
    signature_left = task_signature(left["prompt"])
    signature_right = task_signature(right["prompt"])
    char_score = ratio(norm_left, norm_right)
    token_sort_score = token_sort_ratio(norm_left, norm_right)
    jaccard_score = token_jaccard(norm_left, norm_right)
    body_score = ratio(prompt_body(left["prompt"]), prompt_body(right["prompt"]))
    return {
        "normalized_exact": norm_left == norm_right,
        "char_similarity": char_score,
        "token_sort_similarity": token_sort_score,
        "token_jaccard": jaccard_score,
        "body_similarity": body_score,
        "max_similarity": max(char_score, token_sort_score, body_score),
        "task_signature_a": signature_left,
        "task_signature_b": signature_right,
        "task_signature_conflict": signature_left != signature_right,
    }


def candidate_reasons(
    metrics: dict[str, Any],
    char_threshold: float,
    token_sort_threshold: float,
    token_jaccard_threshold: float,
    body_threshold: float,
    body_full_floor: float,
) -> list[str]:
    reasons: list[str] = []
    if metrics["normalized_exact"]:
        reasons.append("normalized_exact")
    if metrics["char_similarity"] >= char_threshold:
        reasons.append("char_similarity")
    if (
        metrics["token_sort_similarity"] >= token_sort_threshold
        and metrics["token_jaccard"] >= token_jaccard_threshold
    ):
        reasons.append("token_similarity")
    if (
        metrics["body_similarity"] >= body_threshold
        and metrics["char_similarity"] >= body_full_floor
    ):
        reasons.append("body_similarity")
    return reasons


def review_priority(metrics: dict[str, Any]) -> str:
    if metrics["task_signature_conflict"]:
        return "critical_task_conflict"
    if metrics["normalized_exact"] or metrics["max_similarity"] >= 0.97:
        return "high"
    return "medium"


def build_candidates(
    rows: list[dict[str, str]],
    *,
    char_threshold: float = DEFAULT_CHAR_THRESHOLD,
    token_sort_threshold: float = DEFAULT_TOKEN_SORT_THRESHOLD,
    token_jaccard_threshold: float = DEFAULT_TOKEN_JACCARD_THRESHOLD,
    body_threshold: float = DEFAULT_BODY_THRESHOLD,
    body_full_floor: float = DEFAULT_BODY_FULL_FLOOR,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for left, right in combinations(rows, 2):
        metrics = pair_metrics(left, right)
        reasons = candidate_reasons(
            metrics,
            char_threshold,
            token_sort_threshold,
            token_jaccard_threshold,
            body_threshold,
            body_full_floor,
        )
        if not reasons:
            continue
        prompt_id_a, prompt_id_b = sorted([left["prompt_id"], right["prompt_id"]])
        if prompt_id_a != left["prompt_id"]:
            left, right = right, left
            metrics["task_signature_a"], metrics["task_signature_b"] = (
                metrics["task_signature_b"],
                metrics["task_signature_a"],
            )
        pair_key = f"{prompt_id_a}|{prompt_id_b}"
        candidates.append(
            {
                "pair_id": "DP_" + hashlib.sha256(pair_key.encode()).hexdigest()[:12],
                "prompt_id_a": prompt_id_a,
                "prompt_id_b": prompt_id_b,
                "source_codes_a": left["source_codes"],
                "source_codes_b": right["source_codes"],
                "prompt_a": left["prompt"],
                "prompt_b": right["prompt"],
                "normalized_exact": str(metrics["normalized_exact"]).lower(),
                "char_similarity": f"{metrics['char_similarity']:.6f}",
                "token_sort_similarity": f"{metrics['token_sort_similarity']:.6f}",
                "token_jaccard": f"{metrics['token_jaccard']:.6f}",
                "body_similarity": f"{metrics['body_similarity']:.6f}",
                "max_similarity": f"{metrics['max_similarity']:.6f}",
                "task_signature_a": metrics["task_signature_a"],
                "task_signature_b": metrics["task_signature_b"],
                "task_signature_conflict": str(
                    metrics["task_signature_conflict"]
                ).lower(),
                "candidate_reason": ";".join(reasons),
                "review_priority": review_priority(metrics),
                "review_decision": "",
                "selected_canonical_prompt_id": "",
                "source_verification_required": "",
                "review_notes": "",
                "reviewer": "",
                "reviewed_at": "",
            }
        )
    priority_rank = {"critical_task_conflict": 0, "high": 1, "medium": 2}
    return sorted(
        candidates,
        key=lambda row: (
            priority_rank[row["review_priority"]],
            -float(row["max_similarity"]),
            row["prompt_id_a"],
            row["prompt_id_b"],
        ),
    )


class UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[max(root_left, root_right)] = min(root_left, root_right)


def build_groups(
    rows: list[dict[str, str]], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    union_find = UnionFind([row["prompt_id"] for row in rows])
    for candidate in candidates:
        union_find.union(candidate["prompt_id_a"], candidate["prompt_id_b"])
    members: dict[str, list[str]] = {}
    for row in rows:
        root = union_find.find(row["prompt_id"])
        members.setdefault(root, []).append(row["prompt_id"])
    groups: list[dict[str, Any]] = []
    for prompt_ids in sorted(
        (sorted(values) for values in members.values() if len(values) > 1),
        key=lambda values: values[0],
    ):
        prompt_set = set(prompt_ids)
        group_pairs = [
            row
            for row in candidates
            if row["prompt_id_a"] in prompt_set and row["prompt_id_b"] in prompt_set
        ]
        similarities = [float(row["max_similarity"]) for row in group_pairs]
        group_key = "|".join(prompt_ids)
        groups.append(
            {
                "candidate_group_id": "DG_"
                + hashlib.sha256(group_key.encode()).hexdigest()[:12],
                "member_count": len(prompt_ids),
                "prompt_ids": ";".join(prompt_ids),
                "pair_count": len(group_pairs),
                "highest_similarity": f"{max(similarities):.6f}",
                "lowest_similarity": f"{min(similarities):.6f}",
                "contains_task_signature_conflict": str(
                    any(
                        row["task_signature_conflict"] == "true"
                        for row in group_pairs
                    )
                ).lower(),
                "review_status": "pending",
                "group_notes": "",
            }
        )
    return groups


def ensure_writable_targets(paths: list[Path], overwrite: bool) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing outputs; use --overwrite: "
            + ", ".join(existing)
        )


def validate_threshold(value: float, name: str) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def main() -> int:
    args = parse_args()
    try:
        for name in (
            "char_threshold",
            "token_sort_threshold",
            "token_jaccard_threshold",
            "body_threshold",
            "body_full_floor",
        ):
            validate_threshold(getattr(args, name), name)
        ensure_writable_targets(
            [args.candidates_output, args.groups_output, args.manifest],
            args.overwrite,
        )
        rows = read_csv(args.input)
        validate_source(rows)
        candidates = build_candidates(
            rows,
            char_threshold=args.char_threshold,
            token_sort_threshold=args.token_sort_threshold,
            token_jaccard_threshold=args.token_jaccard_threshold,
            body_threshold=args.body_threshold,
            body_full_floor=args.body_full_floor,
        )
        groups = build_groups(rows, candidates)
        atomic_write_csv(args.candidates_output, candidates, CANDIDATE_COLUMNS)
        atomic_write_csv(args.groups_output, groups, GROUP_COLUMNS)
        priorities = Counter(row["review_priority"] for row in candidates)
        manifest = {
            "method": "prompt_near_duplicate_candidate_detection",
            "method_version": METHOD_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input": {
                "path": str(args.input),
                "sha256": sha256(args.input),
                "records": len(rows),
            },
            "script": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256(Path(__file__).resolve()),
            },
            "thresholds": {
                "char_similarity": args.char_threshold,
                "token_sort_similarity": args.token_sort_threshold,
                "token_jaccard": args.token_jaccard_threshold,
                "body_similarity": args.body_threshold,
                "body_full_floor": args.body_full_floor,
            },
            "statistics": {
                "all_pairs_compared": len(rows) * (len(rows) - 1) // 2,
                "candidate_pairs": len(candidates),
                "candidate_groups": len(groups),
                "prompts_in_candidate_groups": len(
                    {
                        prompt_id
                        for group in groups
                        for prompt_id in group["prompt_ids"].split(";")
                    }
                ),
                "review_priorities": dict(sorted(priorities.items())),
            },
            "outputs": {
                "candidates": str(args.candidates_output),
                "groups": str(args.groups_output),
            },
            "decision_policy": (
                "Candidate generation only. No pair or group is a confirmed duplicate "
                "until manually adjudicated against source evidence."
            ),
        }
        atomic_write_json(args.manifest, manifest)
        print(json.dumps(manifest["statistics"], indent=2))
        return 0
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
