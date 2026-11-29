"""Prepare the N081–N172 blind handoff, score with Gemini and compare the two readings."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import random
import sys
from threading import Event, Lock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.shared import file_io as io
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import route_mass_scorer_pair as pair
from scripts.synthetic_generation import run_mass_batch_002 as second
from scripts.synthetic_generation import run_mass_batch_003 as third
from scripts.synthetic_generation import score_mass_production_gemini as google
from scripts.synthetic_generation.score_mass_production_gemini_parallel import stop_on_interrupt

RUN = ROOT / "experiments/mass_generation/scoring_claude_gemini/n92"
IDS = tuple(f"N{i:03d}" for i in range(81, 173))
CONFIG = google.CONFIG.copy()
GUI_PROMPT = """Grade every essay in the attached group file using TASK2_PROTOCOL_N92.txt. Treat each review ID as a separate submission. Judge the essay against its own question and the supplied rubric. Copy evidence verbatim from that essay, preserving spelling and punctuation.

Return a downloadable UTF-8 JSON Lines file named after the input group, with the extension .jsonl. Write one complete JSON object per line in input order. Follow the protocol schema for each object, including all four criterion ratings, rationales and evidence, the uncertainty fields and naturalness. Echo each review ID exactly once. Keep commentary and Markdown outside the file. If delivery is interrupted, preserve the complete records and identify the remaining IDs separately.
"""


def lines(values):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values)


def source_rows():
    rows = []
    for directory, expected in ((second.RUN, IDS[:80]), (third.RUN, IDS[80:])):
        folder = directory / "blind"
        path = folder / "scoring_inputs.jsonl"
        if io.sha256_file(path) != io.read_json(folder / "manifest.json")["files"][path.name]:
            raise ValueError(f"Changed blind export: {directory.name}")
        part = google.read_jsonl(path)
        if [r["review_id"] for r in part] != list(expected) or any(
            set(r) != {"review_id", "prompt", "essay"} or
            any(not isinstance(r[k], str) or not r[k].strip() for k in ("prompt", "essay")) for r in part
        ):
            raise ValueError(f"Wrong ID order, empty text or non-neutral fields: {directory.name}")
        rows.extend(part)
    if len({" ".join(r["essay"].casefold().split()) for r in rows}) != len(rows):
        raise ValueError("Duplicate essay in the combined batch")
    return rows


def protocol():
    source = google.DEFAULT_SOURCE
    record = source / "scorer_protocol.json"
    if io.sha256_file(record) != io.read_json(source / "scoring_packet/packet_manifest.json")["protocol_sha256"]:
        raise ValueError("N80 reference protocol changed")
    original = io.read_json(record)
    rubric, sep, schema_text = original["prompt"].rpartition("OUTPUT SCHEMA\n")
    schema = json.loads(schema_text)
    if not sep or schema["properties"]["review_id"]["enum"] != list(google.IDS) or (
            google.graders.claude_core.api_schema(schema) != original["schema"]):
        raise ValueError("Reference schema differs from the frozen scoring prompt")
    schema["properties"]["review_id"]["enum"] = list(IDS)
    return rubric + sep + json.dumps(schema, indent=2, ensure_ascii=False), google.graders.claude_core.api_schema(schema)


def prepare(run=RUN):
    # Each export verifies its completed raw journals, re-extracts the essays and checks its frozen copy.
    second.export(second.RUN, second.load())
    third.export(third.RUN, second.load(third.RUN))
    rows = source_rows()
    prompt, schema = protocol()
    rng = random.Random(20261123)
    groups = [[] for _ in range(5)]
    for part in (rows[:80], rows[80:]):
        rng.shuffle(part)
        for i, row in enumerate(part):
            groups[i % len(groups)].append(row)
    files = {"neutral/scoring_inputs.jsonl": lines(rows), "neutral/gemini_schema.json": second.routing._json(schema),
             "claude_handoff/TASK2_PROTOCOL_N92.txt": prompt, "claude_handoff/CHAT_PROMPT.txt": GUI_PROMPT,
             "gemini_config.json": second.routing._json(CONFIG)}
    for i, group in enumerate(groups, 1):
        rng.shuffle(group)
        files[f"claude_handoff/group_{i:02d}.json"] = second.routing._json(group)
    with exclusive_run_lock(run / "packet_manifest.json"):
        if not (run / "packet_manifest.json").exists() and any((run / "gemini").glob("*/run_manifest.json")):
            raise ValueError("Gemini journals exist without the original packet")
        second.routing._freeze_files(run, files, "packet_manifest.json")
        (run / "claude_returns").mkdir(exist_ok=True)
    print(f"Prepared and verified 92 essays and five Claude groups in {run}")


def load(run):
    manifest = io.read_json(run / "packet_manifest.json")
    for name, digest in manifest["files"].items():
        if io.sha256_file(run / name) != digest:
            raise ValueError("Frozen packet changed: " + name)
    rows = google.read_jsonl(run / "neutral/scoring_inputs.jsonl")
    prompt, schema = protocol()
    if (source_rows() != rows or io.read_json(run / "gemini_config.json") != CONFIG
            or (run / "claude_handoff/TASK2_PROTOCOL_N92.txt").read_text(encoding="utf-8") != prompt
            or io.read_json(run / "neutral/gemini_schema.json") != schema):
        raise ValueError("Scorer inputs or settings differ from their verified source")
    gui_rows = [r for i in range(1, 6) for r in io.read_json(run / f"claude_handoff/group_{i:02d}.json")]
    if sorted(gui_rows, key=lambda r: r["review_id"]) != rows:
        raise ValueError("Claude and Gemini do not cover identical blind rows")
    return ({r["review_id"]: r for r in rows}, google.make_requests(rows, prompt, schema, CONFIG),
            {"scorer": "gemini", "packet_sha256": google.stable_hash(manifest), "config": CONFIG,
             "implementation": {**google.code_hashes(), "n92_runner": io.sha256_file(Path(__file__))}})


def inspect(run, rows, requests, provenance):
    labels, states, recoverable = {}, {}, {}
    for rid in IDS:
        folder = run / "gemini" / rid
        path = folder / "run_manifest.json"
        saved = {p for sub in ("attempts", "results") for p in (folder / sub).glob("*.json")}
        if not path.exists():
            if saved:
                raise ValueError("Unregistered scoring files: " + rid)
            states[rid] = "pending"
            continue
        journal = io.read_json(path)
        if journal["fingerprint"] != google.stable_hash({"jobs": {rid: requests[rid]}, "provenance": provenance}) or (
                journal["provenance"] != provenance or list(journal["items"]) != [rid]):
            raise ValueError("Gemini settings, code or input changed: " + rid)
        item = journal["items"][rid]
        state, attempts = item["status"], item["attempts"]
        if state not in {"pending", "complete", "invalid_response", "api_error", "in_flight"} or (
                (state == "pending") != (len(attempts) == 0) or len(attempts) > 3):
            raise ValueError("Invalid attempt history: " + rid)
        states[rid] = state
        expected = set()
        for n, attempt in enumerate(attempts, 1):
            req, res = google.runtime.attempt_paths(folder, rid, n)
            expected.add(req)
            if io.sha256_file(req) != attempt["request_sha256"] or io.read_json(req) != requests[rid]:
                raise ValueError("Saved request changed: " + rid)
            if attempt.get("response_sha256"):
                expected.add(res)
                if io.sha256_file(res) != attempt["response_sha256"]:
                    raise ValueError("Saved response changed: " + rid)
            elif res.exists() and n == len(attempts) and state == "in_flight":
                expected.add(res)
                recoverable[rid] = (path, journal, res)
        result = folder / "results" / f"{rid}.json"
        if state == "complete":
            expected.add(result)
            if not attempts[-1].get("response_sha256") or io.sha256_file(result) != item["result_sha256"]:
                raise ValueError("Changed result or missing response: " + rid)
            label = google.normalize(rows[rid], io.read_json(res), CONFIG)
            if io.read_json(result) != label:
                raise ValueError("Result differs from original response: " + rid)
            labels[rid] = label
        elif rid in recoverable and result.exists():
            expected.add(result)  # crash after writing result and before committing the journal
        if saved != expected:
            raise ValueError("Unexpected scoring artifacts: " + rid)
    if len({v["model_version"] for v in labels.values()}) > 1:
        raise ValueError("More than one Gemini version in accepted scores")
    return labels, states, recoverable


def score(run, packet, *, workers, limit, retries):
    if workers not in range(1, 5) or (limit is not None and limit < 1):
        raise ValueError("Choose 1–4 workers and a positive call limit")
    rows, requests, provenance = packet
    labels, states, recovery = inspect(run, *packet)
    versions = {v["model_version"] for v in labels.values()}
    version_lock = Lock()

    def checked(rid, response):
        label = google.normalize(rows[rid], response, CONFIG)
        with version_lock:
            if versions and label["model_version"] not in versions:
                raise ValueError("Gemini modelVersion changed; inspect before resuming")
            versions.add(label["model_version"])
        return label

    for rid, (path, journal, response) in recovery.items():
        google.runtime.save_result(path, journal, rid, response, checked)
        states[rid] = journal["items"][rid]["status"]
    blocked = {rid for rid, state in states.items() if state not in {"pending", "complete"}}
    if set(retries) != blocked or len(set(retries)) != len(retries):
        raise ValueError(f"Inspect unresolved attempts {sorted(blocked)} and acknowledge each with --ack-retry ID")
    queue = [*retries, *(rid for rid in IDS if states[rid] == "pending")][:limit]
    if not queue:
        print("All 92 Gemini results present.")
        return
    google.api_key()
    stop = Event()
    def run_one(rid):
        google.runtime.run_stage(run / "gemini" / rid, {rid: requests[rid]}, provenance,
                                 lambda req: google.invoke(req, CONFIG), checked,
                                 retry=rid if rid in blocked else None)
    with stop_on_interrupt(stop) as interrupt, ThreadPoolExecutor(max_workers=workers) as pool:
        active, failures = set(), []
        remaining = iter(queue)
        while True:
            while not stop.is_set() and len(active) < workers:
                rid = next(remaining, None)
                if rid is None:
                    break
                active.add(pool.submit(run_one, rid))
            if not active:
                break
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    future.result()
                except Exception as exc:
                    stop.set()
                    failures.append(str(exc))
    if failures:
        raise RuntimeError(" / ".join(failures))
    if interrupt["interrupted"]:
        raise KeyboardInterrupt
    print(f"Gemini complete: {sum(s == 'complete' for s in inspect(run, *packet)[1].values())}/92")


def compare(run, packet, action):
    labels, states, _ = inspect(run, *packet)
    if action == "export":
        io.atomic_write_text(run / "exports/gemini_labels.jsonl", lines(labels.values()))
        print(f"Exported verified Gemini labels: {len(labels)}/92.")
        return
    rows = list(packet[0].values())
    claude, hashes = pair.read_claude_returns(run, rows)
    print(f"Gemini {len(labels)}/92, Claude {len(claude)}/92, complete pairs {len(set(labels) & set(claude))}/92.")
    blocked = {r: s for r, s in states.items() if s not in {"pending", "complete"}}
    if blocked:
        print("Unresolved Gemini attempts:", blocked)
    if action == "status":
        return
    if len(set(labels) & set(claude)) != len(IDS):
        raise ValueError("Both independent readings are required for every ID before routing")
    comparisons = {rid: pair.compare_scores(claude[rid], labels[rid]["scores"]) for rid in IDS}
    blind = [r for r in rows if comparisons[r["review_id"]]["referral_fields"]]
    second.routing._freeze_files(run / "routing", {
        "comparison_PRIVATE.json": second.routing._json({"packet_sha256": packet[2]["packet_sha256"],
            "claude_return_sha256": hashes, "comparisons": comparisons}),
        "examiner_BLIND/referred_essays.json": second.routing._json(blind)}, "manifest.json")
    print(f"Examiner referrals: {len(blind)}/92.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "status", "export", "route"):
        commands.add_parser(name)
    live = commands.add_parser("score")
    live.add_argument("--live", action="store_true", required=True)
    live.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    live.add_argument("--limit", type=int)
    live.add_argument("--ack-retry", action="append", default=[], metavar="ID")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return
    with exclusive_run_lock(RUN / "scoring_session.json"):
        packet = load(RUN)
        if args.action == "score":
            score(RUN, packet, workers=args.workers, limit=args.limit, retries=args.ack_retry)
        else:
            compare(RUN, packet, args.action)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        raise SystemExit(f"N92 scoring stopped: {exc}") from None
