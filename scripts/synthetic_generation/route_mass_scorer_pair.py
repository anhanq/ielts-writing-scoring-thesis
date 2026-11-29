"""Prepare neutral Claude GUI inputs and route paired mass scores offline."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import file_io, run_state
from scripts.synthetic_generation import score_mass_production_gemini as gemini

core = gemini.graders.claude_core
CRITERIA = gemini.graders.CRITERIA


def compare_scores(claude_scores, gemini_scores):
    _, claude_overall = core.task2_scores(claude_scores)
    _, gemini_overall = core.task2_scores(gemini_scores)
    differences = {"overall": abs(claude_overall - gemini_overall)}
    differences.update({c: abs(claude_scores[c] - gemini_scores[c]) for c in CRITERIA})
    reasons = [field for field, difference in differences.items() if difference >= 1.0]
    return {"claude": {**claude_scores, "overall": claude_overall},
            "gemini": {**gemini_scores, "overall": gemini_overall},
            "absolute_differences": differences, "referral_fields": reasons}


def prepare_handoff(folder, packet):
    handoff = folder / "claude_handoff"
    files = {"TASK2_SCORING_PROTOCOL.txt": packet["prompt"]}
    rows = packet["rows"]
    for start in range(0, len(rows), 20):
        batch = rows[start:start + 20]
        name = f"{batch[0]['review_id']}-{batch[-1]['review_id']}.json"
        files[name] = json.dumps(batch, ensure_ascii=False, indent=2) + "\n"
    for name, content in files.items():
        path = handoff / name
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Claude handoff differs from verified inputs: {path}")
        if not path.exists():
            file_io.atomic_write_text(path, content)
    (folder / "claude_returns").mkdir(exist_ok=True)


def read_claude_returns(folder, rows):
    by_id = {r["review_id"]: r for r in rows}
    scores = {}
    hashes = {}
    for path in sorted((folder / "claude_returns").glob("*.jsonl")):
        digest = file_io.sha256_file(path)
        for record in core.read_jsonl(path):
            rid = record.get("review_id") if isinstance(record, dict) else None
            if not isinstance(rid, str) or rid not in by_id or rid in scores:
                raise ValueError(f"Unknown or duplicate review ID {rid!r} in {path.name}")
            gemini.graders.claude_protocol.validate_label(record, rid, by_id[rid]["essay"])
            scores[rid] = {c: record["criteria"][c]["band"] for c in CRITERIA}
        if file_io.sha256_file(path) != digest:
            raise ValueError(f"Claude submission changed during reading: {path.name}")
        hashes[path.name] = digest
    return scores, hashes


def run(args):
    packet = gemini.load_packet(args.run)
    if packet["config"]["model"] != gemini.MODEL or packet["config"]["thinking_level"] != "high":
        raise ValueError("Expected the Gemini Neon high condition")
    folder = args.run / "paired_mass"
    with run_state.exclusive_run_lock(folder / "paired_review"):
        prepare_handoff(folder, packet)
        if args.action == "prepare":
            print(f"Claude GUI inputs ready in {folder / 'claude_handoff'}")
            return
        labels, _ = gemini.verified_labels(args.run, packet)
        rows = packet["rows"]
        scores, hashes = read_claude_returns(folder, rows)
        complete = set(labels) & set(scores)
        print(f"Essays: {len(rows)}. Gemini: {len(labels)}. Claude: {len(scores)}. Complete pairs: {len(complete)}.")
        if args.action == "status":
            return
        if len(complete) != len(rows):
            raise ValueError(f"{len(rows) - len(complete)} incomplete pairs; the referral queue is pending.")
        comparisons = {}
        blind = []
        for row in rows:
            rid = row["review_id"]
            pair = compare_scores(scores[rid], labels[rid]["scores"])
            comparisons[rid] = pair
            if pair["referral_fields"]:
                blind.append(row)
        report = {"rule": "absolute gap >= 1.0 on rounded Task 2 overall or any criterion",
                  "packet_sha256": gemini.stable_hash(packet["manifest"]),
                  "gemini_model_versions": sorted({r["model_version"] for r in labels.values()}),
                  "claude_return_sha256": hashes, "comparisons": comparisons}
        outputs = {folder / "paired_review_PRIVATE.json": report,
                   folder / "examiner_BLIND" / "referred_essays.json": blind}
        for path, value in outputs.items():
            if path.exists() and file_io.read_json(path) != value:
                raise ValueError(f"Inputs or decisions differ from existing output: {path}")
        for path, value in outputs.items():
            if not path.exists():
                file_io.atomic_write_json(path, value)
        print(f"Refer {len(blind)}/{len(rows)} essays. Blind question/essay list: {folder / 'examiner_BLIND'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "route"))
    parser.add_argument("--run", type=Path, default=gemini.DEFAULT_RUN)
    run(parser.parse_args())
