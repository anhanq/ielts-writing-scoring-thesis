"""Resolve recorded artifact paths without rewriting frozen research files."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "docs/organization/path_mapping_2026-10-08.json"
RECEIPT = ROOT / "docs/organization/relocation_2026-10-08.json"
SYNTHETIC_RECEIPT = ROOT / "docs/organization/synthetic_generation_relocation_2026-10-08.json"


@lru_cache(maxsize=1)
def _moves() -> tuple[tuple[str, str], ...]:
    moves = json.loads(MAPPING.read_text(encoding="utf-8"))["moves"]
    if SYNTHETIC_RECEIPT.is_file():
        moves.update(json.loads(SYNTHETIC_RECEIPT.read_text(encoding="utf-8"))["moves"])
    return tuple(sorted(moves.items(), key=lambda pair: len(pair[0]), reverse=True))


def resolve_project_path(value: str | Path) -> Path:
    """Return the current absolute location; external paths stay external."""
    path = Path(value)
    absolute = (ROOT / path).resolve()
    try:
        relative = absolute.relative_to(ROOT).as_posix()
    except ValueError:
        return absolute
    for old, new in _moves():
        if relative == old or relative.startswith(old + "/"):
            return ROOT / (new + relative[len(old):])
    return absolute


def _accepted_script_transitions(script: Path) -> set[tuple[str, str]]:
    """Accept only archived, explicitly recorded transitions to this exact file."""
    script = script.resolve()
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    accepted = set()
    for receipt in (RECEIPT, SYNTHETIC_RECEIPT):
        if not receipt.is_file():
            continue
        for entry in json.loads(receipt.read_text(encoding="utf-8"))["files"]:
            if resolve_project_path(entry["new_path"]) != script:
                continue
            backup = ROOT / entry["backup_path"]
            if (digest == entry["sha256_after"] and backup.is_file()
                    and hashlib.sha256(backup.read_bytes()).hexdigest() == entry["sha256_before"]):
                accepted.add((entry["sha256_before"], entry["sha256_after"]))
    return accepted


def same_run_configuration(saved: Any, current: Any, script: Path) -> bool:
    """Allow only recorded relocation changes; retain all other resume checks.

    Old manifests remain byte-for-byte intact. A script digest transition is
    accepted only for the exact before/after pair recorded by this migration,
    with the archived original and current script both verified on disk.
    """
    accepted = _accepted_script_transitions(script)
    helpers = set()
    if script.resolve() == ROOT / "scripts/synthetic_generation/generate_reference_pilot.py":
        helpers = _accepted_script_transitions(ROOT / "scripts/synthetic_generation/generate_target_baselines.py")

    def equal(left: Any, right: Any, key: str = "") -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equal(left[k], right[k], k) for k in left)
        if isinstance(left, list):
            return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        if left == right:
            return True
        if isinstance(left, str):
            if key in {"script_sha256", "sha256"} and (left, right) in accepted:
                return True
            if key == "generation_helpers_sha256" and (left, right) in helpers:
                return True
            if key in {"path", "source_run"}:
                return resolve_project_path(left) == resolve_project_path(right)
        return False

    return equal(saved, current)
