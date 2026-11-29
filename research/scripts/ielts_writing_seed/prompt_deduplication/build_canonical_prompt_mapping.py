#!/usr/bin/env python3
"""Build a reproducible prompt-to-canonical mapping from manual pair review.

For each confirmed ``same_prompt`` pair, the non-selected prompt points to the
pair-level ``selected_canonical_prompt_id``. The final group canonical is the unique
sink reached by following these pairwise winner relations transitively.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import read_csv, sha256_file as sha256

DEFAULT_PROMPTS = (
    ROOT
    / "data/ielts_writing_seed/corpus/frozen/v1/collected_prompt_variants.csv"
)
DEFAULT_PAIRS = (
    ROOT
    / "experiments/prompt_deduplication/review_v1/candidate_pairs.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "experiments/prompt_deduplication/canonical_mapping_v1"
)
DEFAULT_MAPPING = DEFAULT_OUTPUT_DIR / "canonical_prompt_mapping.csv"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "mapping_manifest.json"

VALID_DECISIONS = {
    "same_prompt",
    "different_prompt",
    "needs_source_verification",
}
MAPPING_FIELDS = [
    "prompt_id",
    "canonical_prompt_id",
    "mapping_status",
    "duplicate_group_id",
    "group_size",
    "mapping_basis",
]


class MappingValidationError(ValueError):
    """Raised when manual review cannot define an unambiguous mapping."""


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


@dataclass(frozen=True)
class MappingBuild:
    rows: list[dict[str, str]]
    statistics: dict[str, object]
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--output", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-review-notes", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def stable_group_id(members: Iterable[str]) -> str:
    payload = "|".join(sorted(members)).encode("utf-8")
    return "CG_" + hashlib.sha256(payload).hexdigest()[:12]


def validate_timestamp(value: str) -> bool:
    if not value:
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate_final_mapping(
    mapping_rows: list[dict[str, str]],
    expected_prompt_ids: set[str],
) -> None:
    """Validate that the materialized mapping is complete and fully resolved."""
    mapped_prompt_ids = [row["prompt_id"] for row in mapping_rows]
    duplicate_mapping_ids = sorted(
        prompt_id
        for prompt_id, count in Counter(mapped_prompt_ids).items()
        if count > 1
    )
    if duplicate_mapping_ids:
        raise MappingValidationError(
            f"Duplicate prompt_id values in final mapping: {duplicate_mapping_ids}"
        )

    mapped_prompt_id_set = set(mapped_prompt_ids)
    missing_ids = sorted(expected_prompt_ids - mapped_prompt_id_set)
    unknown_ids = sorted(mapped_prompt_id_set - expected_prompt_ids)
    if missing_ids or unknown_ids:
        raise MappingValidationError(
            "Final mapping does not cover the prompt corpus exactly: "
            f"missing={missing_ids}, unknown={unknown_ids}."
        )

    canonical_by_prompt = {
        row["prompt_id"]: row["canonical_prompt_id"] for row in mapping_rows
    }
    unknown_canonical_ids = sorted(
        set(canonical_by_prompt.values()) - expected_prompt_ids
    )
    if unknown_canonical_ids:
        raise MappingValidationError(
            "Final mapping references unknown canonical prompt IDs: "
            f"{unknown_canonical_ids}"
        )

    unresolved = sorted(
        (prompt_id, canonical_id, canonical_by_prompt[canonical_id])
        for prompt_id, canonical_id in canonical_by_prompt.items()
        if canonical_by_prompt[canonical_id] != canonical_id
    )
    if unresolved:
        raise MappingValidationError(
            "Final mapping still contains unresolved canonical chains: "
            f"{unresolved}"
        )


def build_mapping(
    prompt_rows: list[dict[str, str]],
    pair_rows: list[dict[str, str]],
    *,
    require_review_notes: bool = False,
) -> MappingBuild:
    errors: list[str] = []
    warnings: list[str] = []

    prompt_ids = [row.get("prompt_id", "").strip() for row in prompt_rows]
    if any(not prompt_id for prompt_id in prompt_ids):
        errors.append("The prompt table contains a blank prompt_id.")
    duplicate_prompt_ids = sorted(
        prompt_id for prompt_id, count in Counter(prompt_ids).items() if count > 1
    )
    if duplicate_prompt_ids:
        errors.append(f"Duplicate prompt_id values: {duplicate_prompt_ids}")

    prompt_id_set = set(prompt_ids)
    union_find = UnionFind(prompt_ids)
    seen_pairs: set[tuple[str, str]] = set()
    same_pairs: list[tuple[str, str, str, str]] = []
    different_pairs: list[tuple[str, str, str]] = []
    decision_counts: Counter[str] = Counter()
    missing_notes = 0

    for row_number, row in enumerate(pair_rows, start=2):
        pair_id = row.get("pair_id", "").strip() or f"row_{row_number}"
        left = row.get("prompt_id_a", "").strip()
        right = row.get("prompt_id_b", "").strip()
        decision = row.get("review_decision", "").strip()
        selected = row.get("selected_canonical_prompt_id", "").strip()
        verification = row.get("source_verification_required", "").strip().lower()

        if left not in prompt_id_set or right not in prompt_id_set:
            errors.append(f"{pair_id}: pair contains an unknown prompt_id.")
            continue
        if left == right:
            errors.append(f"{pair_id}: self-pair is not allowed.")
        pair_key = tuple(sorted((left, right)))
        if pair_key in seen_pairs:
            errors.append(f"{pair_id}: duplicate unordered pair {pair_key}.")
        seen_pairs.add(pair_key)

        if decision not in VALID_DECISIONS:
            errors.append(f"{pair_id}: invalid or missing review_decision {decision!r}.")
            continue
        decision_counts[decision] += 1

        if not row.get("reviewer", "").strip():
            errors.append(f"{pair_id}: reviewer is required.")
        if not validate_timestamp(row.get("reviewed_at", "").strip()):
            errors.append(f"{pair_id}: reviewed_at must be a valid ISO timestamp.")
        if not row.get("review_notes", "").strip():
            missing_notes += 1

        if decision == "same_prompt":
            if selected not in {left, right}:
                errors.append(
                    f"{pair_id}: selected canonical {selected!r} must be one of the pair endpoints."
                )
            if verification != "false":
                errors.append(f"{pair_id}: confirmed same_prompt must have verification=false.")
            same_pairs.append((pair_id, left, right, selected))
            union_find.union(left, right)
        elif decision == "different_prompt":
            if selected:
                errors.append(f"{pair_id}: different_prompt must not select a canonical.")
            if verification != "false":
                errors.append(f"{pair_id}: different_prompt must have verification=false.")
            different_pairs.append((pair_id, left, right))
        else:
            errors.append(
                f"{pair_id}: unresolved source verification blocks canonical mapping."
            )
            if selected:
                errors.append(f"{pair_id}: unresolved pair must not select a canonical.")
            if verification != "true":
                errors.append(f"{pair_id}: unresolved pair must have verification=true.")

    if missing_notes:
        message = f"{missing_notes} reviewed pairs have blank review_notes."
        if require_review_notes:
            errors.append(message)
        else:
            warnings.append(message)

    if errors:
        raise MappingValidationError("\n".join(errors))

    components: dict[str, set[str]] = defaultdict(set)
    for prompt_id in prompt_ids:
        components[union_find.find(prompt_id)].add(prompt_id)

    duplicate_components = [members for members in components.values() if len(members) > 1]
    winners_by_loser: dict[str, set[str]] = defaultdict(set)
    for _pair_id, left, right, selected in same_pairs:
        loser = right if selected == left else left
        winners_by_loser[loser].add(selected)

    for pair_id, left, right in different_pairs:
        if union_find.find(left) == union_find.find(right):
            raise MappingValidationError(
                f"{pair_id}: different_prompt conflicts with transitive same_prompt relations."
            )

    def reaches(start: str, target: str, visiting: set[str]) -> bool:
        if start == target:
            return True
        if start in visiting:
            return False
        next_visiting = visiting | {start}
        return any(
            reaches(winner, target, next_visiting)
            for winner in winners_by_loser.get(start, set())
        )

    final_canonical: dict[str, str] = {}
    group_ids: dict[str, str] = {}
    group_sizes: dict[str, int] = {}

    for members in duplicate_components:
        sinks = sorted(member for member in members if not winners_by_loser.get(member))
        valid_sinks = [
            sink for sink in sinks if all(reaches(member, sink, set()) for member in members)
        ]
        if len(valid_sinks) != 1:
            raise MappingValidationError(
                "Duplicate component has no unique transitive winner: "
                f"members={sorted(members)}, sinks={sinks}, valid_sinks={valid_sinks}."
            )
        canonical = valid_sinks[0]
        group_id = stable_group_id(members)
        for member in members:
            final_canonical[member] = canonical
            group_ids[member] = group_id
            group_sizes[member] = len(members)

    mapping_rows: list[dict[str, str]] = []
    for prompt_id in prompt_ids:
        canonical = final_canonical.get(prompt_id, prompt_id)
        if prompt_id not in final_canonical:
            status = "singleton"
            group_id = ""
            group_size = 1
            basis = "self_no_confirmed_duplicate"
        elif prompt_id == canonical:
            status = "canonical"
            group_id = group_ids[prompt_id]
            group_size = group_sizes[prompt_id]
            basis = "manual_pairwise_transitive_winner"
        else:
            status = "duplicate_variant"
            group_id = group_ids[prompt_id]
            group_size = group_sizes[prompt_id]
            basis = "manual_pairwise_transitive_winner"
        mapping_rows.append(
            {
                "prompt_id": prompt_id,
                "canonical_prompt_id": canonical,
                "mapping_status": status,
                "duplicate_group_id": group_id,
                "group_size": str(group_size),
                "mapping_basis": basis,
            }
        )

    validate_final_mapping(mapping_rows, prompt_id_set)

    unique_canonical_ids = {row["canonical_prompt_id"] for row in mapping_rows}
    statistics: dict[str, object] = {
        "input_prompt_variants": len(prompt_ids),
        "reviewed_candidate_pairs": len(pair_rows),
        "review_decisions": dict(sorted(decision_counts.items())),
        "duplicate_groups": len(duplicate_components),
        "prompts_in_duplicate_groups": sum(len(group) for group in duplicate_components),
        "duplicate_variants_collapsed": sum(len(group) - 1 for group in duplicate_components),
        "canonical_prompts": len(unique_canonical_ids),
        "singletons": sum(row["mapping_status"] == "singleton" for row in mapping_rows),
    }
    return MappingBuild(mapping_rows, statistics, warnings)


def write_mapping(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MAPPING_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    prompt_rows = read_csv(args.prompts)
    pair_rows = read_csv(args.pairs)
    try:
        result = build_mapping(
            prompt_rows,
            pair_rows,
            require_review_notes=args.require_review_notes,
        )
    except MappingValidationError as exc:
        print(json.dumps({"valid": False, "errors": str(exc).splitlines()}, indent=2))
        return 1

    summary = {
        "valid": True,
        "statistics": result.statistics,
        "warnings": result.warnings,
    }
    if args.validate_only:
        print(json.dumps(summary, indent=2))
        return 0

    existing = [path for path in (args.output, args.manifest) if path.exists()]
    if existing and not args.overwrite:
        print(
            json.dumps(
                {
                    "valid": False,
                    "errors": [
                        "Output exists; use --overwrite intentionally: "
                        + ", ".join(str(path) for path in existing)
                    ],
                },
                indent=2,
            )
        )
        return 1

    write_mapping(args.output, result.rows)
    manifest = {
        "artefact": "canonical_prompt_mapping",
        "version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "manual_pairwise_transitive_winner",
        "inputs": {
            "prompt_variants": {
                "path": str(args.prompts.relative_to(ROOT)),
                "sha256": sha256(args.prompts),
            },
            "reviewed_candidate_pairs": {
                "path": str(args.pairs.relative_to(ROOT)),
                "sha256": sha256(args.pairs),
            },
        },
        "script": {
            "path": str(Path(__file__).relative_to(ROOT)),
            "sha256": sha256(Path(__file__)),
        },
        "output": {
            "path": str(args.output.relative_to(ROOT)),
            "sha256": sha256(args.output),
        },
        "statistics": result.statistics,
        "warnings": result.warnings,
        "validation_policy": {
            "all_pairs_reviewed": True,
            "unresolved_pairs_allowed": False,
            "pair_canonical_must_be_endpoint": True,
            "unique_transitive_winner_per_duplicate_group": True,
            "review_notes_required": args.require_review_notes,
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary.update(
        {
            "mapping": str(args.output),
            "manifest": str(args.manifest),
        }
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
