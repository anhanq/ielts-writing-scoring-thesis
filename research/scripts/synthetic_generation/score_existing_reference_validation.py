#!/usr/bin/env python3
"""Score the frozen 24-essay neutral validation packet with Gemini, offline by default.

The runner never opens mappings, examiner labels or historical scorer outputs.
The coordinator alone writes the journal; workers save distinct response files.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.synthetic_generation import score_mass_production_gemini as google

file_io, run_state, runtime = google.file_io, google.run_state, google.runtime
read_json, read_jsonl = google.read_json, google.read_jsonl
stable_hash, sha256_file = google.stable_hash, google.sha256_file
DEFAULT_RUN = ROOT / "experiments/scorer_validation/claude_gemini_existing24/v1"
VERSION = "existing24_gemini_validation_v1"
IDS = tuple(f"CV{i:03d}" for i in range(1, 25))
PACKET_FILES = google.PACKET_FILES
MAX_WORKERS = 4
MAX_ATTEMPTS = 3
STATES = {"pending", "in_flight", "complete", "invalid_response", "api_error"}


def code_hashes():
    """Execution implementation only: freezing this does not read reference labels."""
    return {**google.code_hashes(), str(Path(__file__).relative_to(ROOT)): sha256_file(Path(__file__))}


def load_packet(run=DEFAULT_RUN):
    folder = Path(run).resolve() / "neutral_packet"
    manifest = read_json(folder / "packet_manifest.json")
    if (manifest.get("version") != VERSION or manifest.get("count") != len(IDS)
            or manifest.get("ids") != list(IDS) or manifest.get("config") != google.CONFIG
            or set(manifest.get("files", {})) != set(PACKET_FILES)
            or manifest.get("code_sha256") != code_hashes()):
        raise ValueError("Frozen packet version, IDs, config or implementation changed")
    for name, digest in manifest["files"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Frozen packet checksum differs: {name}")
    rows = read_jsonl(folder / "scoring_inputs.jsonl")
    if len(rows) != len(IDS):
        raise ValueError("Expected exactly 24 neutral inputs")
    for rid, row in zip(IDS, rows):
        if (not isinstance(row, dict) or set(row) != {"review_id", "prompt", "essay"}
                or row["review_id"] != rid
                or any(not isinstance(row[k], str) or not row[k].strip() for k in ("prompt", "essay"))):
            raise ValueError(f"Non-neutral, empty or misordered input: {rid}")
    prompt = (folder / "scoring_prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("Empty scoring system prompt")
    schema = read_json(folder / "scoring_schema.json")
    expected = google.graders.claude_protocol.expected_schema()
    expected["properties"]["review_id"]["enum"] = list(IDS)
    if schema not in (expected, google.graders.claude_core.api_schema(expected)):
        raise ValueError("Scoring schema differs from the strict criterion/naturalness protocol")
    requests = google.make_requests(rows, prompt, schema, manifest["config"])
    if read_jsonl(folder / "scoring_requests.jsonl") != [
            {"review_id": rid, "request": request} for rid, request in requests.items()]:
        raise ValueError("Frozen requests differ from neutral inputs, system prompt or schema")
    # Catch a packet edit concurrent with parsing, before credentials or dispatch.
    if any(sha256_file(folder / name) != digest for name, digest in manifest["files"].items()):
        raise ValueError("Packet changed while being read")
    return {"manifest": manifest, "rows": rows, "prompt": prompt, "schema": schema,
            "requests": requests, "config": manifest["config"]}


def provenance(packet):
    return {"version": VERSION, "scorer": "gemini", "packet_sha256": stable_hash(packet["manifest"])}


def new_journal(packet):
    return {"fingerprint": stable_hash({"jobs": packet["requests"], "provenance": provenance(packet)}),
            "provenance": provenance(packet), "created_at": runtime.utc_now(),
            "items": {rid: {"status": "pending", "attempts": []} for rid in IDS}}


def _saved_artifacts(folder):
    return {p.resolve() for dirname in ("attempts", "results")
            for p in (folder / dirname).rglob("*") if p.is_file()}


def verified_labels(run, packet):
    """Read-only audit, including orphan traces and uncommitted recovery files."""
    folder = Path(run).resolve() / "gemini"
    path = folder / "run_manifest.json"
    if not path.exists():
        if _saved_artifacts(folder):
            raise ValueError("Unregistered attempt/result files exist without a journal")
        return {}, None
    journal = read_json(path)
    expected = new_journal(packet)
    if (journal.get("fingerprint") != expected["fingerprint"]
            or journal.get("provenance") != expected["provenance"]
            or list(journal.get("items", {})) != list(IDS)):
        raise ValueError("Saved journal differs from the frozen request inventory")
    rows = {r["review_id"]: r for r in packet["rows"]}
    labels, allowed_paths = {}, set()
    for rid, item in journal["items"].items():
        state, attempts = item.get("status"), item.get("attempts")
        if (state not in STATES or not isinstance(attempts, list) or len(attempts) > MAX_ATTEMPTS
                or (state == "pending") != (len(attempts) == 0)):
            raise ValueError(f"Invalid journal state/attempt count: {rid}")
        for number, attempt in enumerate(attempts, 1):
            request_path, response_path = runtime.attempt_paths(folder, rid, number)
            allowed_paths.update((request_path.resolve(), response_path.resolve()))
            if (not isinstance(attempt, dict) or not request_path.is_file()
                    or sha256_file(request_path) != attempt.get("request_sha256")
                    or read_json(request_path) != packet["requests"][rid]
                    or attempt.get("retry_acknowledged") is not (number > 1)):
                raise ValueError(f"Saved request/acknowledgment changed: {rid}/{number}")
            execution = attempt.get("execution", {})
            if (set(execution) != {"workers", "session_started_at_utc"}
                    or type(execution.get("workers")) is not int
                    or not 1 <= execution["workers"] <= MAX_WORKERS
                    or not isinstance(execution.get("session_started_at_utc"), str)
                    or not execution["session_started_at_utc"]):
                raise ValueError(f"Invalid saved execution metadata: {rid}/{number}")
            if "response_sha256" in attempt:
                if not response_path.is_file() or sha256_file(response_path) != attempt["response_sha256"]:
                    raise ValueError(f"Saved response changed: {rid}/{number}")
            elif response_path.exists() and not (number == len(attempts) and state == "in_flight"):
                raise ValueError(f"Unregistered response file: {rid}/{number}")
            if number < len(attempts) and "response_sha256" not in attempt and "error_type" not in attempt:
                # A prior ambiguous in-flight request can be explicitly acknowledged.
                if attempt.get("acknowledged_ambiguous") is not True:
                    raise ValueError(f"Prior unfinished attempt has no explicit acknowledgment: {rid}/{number}")
        result_path = folder / "results" / f"{rid}.json"
        if state == "complete":
            allowed_paths.add(result_path.resolve())
            if not result_path.is_file() or sha256_file(result_path) != item.get("result_sha256"):
                raise ValueError(f"Saved result changed: {rid}")
            _, response_path = runtime.attempt_paths(folder, rid, len(attempts))
            if not attempts[-1].get("response_sha256"):
                raise ValueError(f"Complete result has no committed response: {rid}")
            result = read_json(result_path)
            if google.normalize(rows[rid], read_json(response_path), packet["config"]) != result:
                raise ValueError(f"Saved result cannot be reproduced: {rid}")
            labels[rid] = result
        elif state == "in_flight" and result_path.exists():
            # Crash after result persistence but before journal commit: verify, then
            # leave recovery to score; status must never mutate the run.
            allowed_paths.add(result_path.resolve())
            _, response_path = runtime.attempt_paths(folder, rid, len(attempts))
            if not response_path.exists() or google.normalize(rows[rid], read_json(response_path), packet["config"]) != read_json(result_path):
                raise ValueError(f"Uncommitted result cannot be recovered: {rid}")
    if _saved_artifacts(folder) - allowed_paths:
        raise ValueError("Unregistered attempt/result artifact; inspect before continuing")
    if len({r["model_version"] for r in labels.values()}) > 1:
        raise ValueError("Actual Gemini modelVersion changed within this run")
    return labels, journal


@contextmanager
def stop_on_interrupt(stop):
    """Ctrl-C stops dispatch; already paid requests drain and save their traces."""
    state = {"interrupted": False}
    installed = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGINT) if installed else None
    if installed:
        def handler(_signum, _frame):
            state["interrupted"] = True
            stop.set()
            print("Stopping dispatch; saving responses already in progress...", flush=True)
        signal.signal(signal.SIGINT, handler)
    try:
        yield state
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous)


def invoke_and_save(request, config, path, stop):
    try:
        response = google.invoke(request, config)
        file_io.atomic_write_json(path, response)
        if not isinstance(response, dict) or response.get("http_status") != 200:
            stop.set()
        return response
    except BaseException:
        stop.set()
        raise


def score(run=DEFAULT_RUN, *, workers=2, limit=None, retries=None, live=False):
    if not live:
        raise ValueError("No API calls made. Add --live to score.")
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError("--workers must be an integer from 1 to 4")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("--limit must be a positive integer")
    retries = [] if retries is None else list(retries)
    if len(set(retries)) != len(retries) or any(rid not in IDS for rid in retries):
        raise ValueError("Retry IDs must be unique CV001–CV024 IDs")
    folder = Path(run).resolve() / "gemini"
    # No process may dispatch while another holds the writer lease.
    with run_state.exclusive_run_lock(folder / "scoring_session.json"):
        with run_state.exclusive_run_lock(folder / "run_manifest.json"):
            return _score_locked(run, workers=workers, limit=limit, retries=retries)


def _score_locked(run, *, workers, limit, retries):
    packet = load_packet(run)
    labels, journal = verified_labels(run, packet)
    journal = journal if journal is not None else new_journal(packet)
    folder = Path(run).resolve() / "gemini"
    journal_path = folder / "run_manifest.json"
    items = journal["items"]
    rows = {r["review_id"]: r for r in packet["rows"]}
    versions = {label["model_version"] for label in labels.values()}

    def checked(rid, response):
        label = google.normalize(rows[rid], response, packet["config"])
        if versions and label["model_version"] not in versions:
            raise ValueError("Actual Gemini modelVersion changed; inspect before further scoring")
        versions.add(label["model_version"])
        return label

    # Recover a persisted response without a new network request or credentials.
    for rid, item in items.items():
        if item["status"] == "in_flight":
            _, response_path = runtime.attempt_paths(folder, rid, len(item["attempts"]))
            if response_path.exists():
                runtime.save_result(journal_path, journal, rid, response_path, checked)
    blocked = {rid for rid, item in items.items() if item["status"] not in {"pending", "complete"}}
    if set(retries) != blocked:
        raise ValueError(f"Unresolved attempts: {sorted(blocked)}. Inspect logs and acknowledge each with --ack-retry ID; never acknowledge completed IDs.")
    pending = [rid for rid, item in items.items() if item["status"] != "complete"]
    if not pending:
        print("Gemini: 24/24 complete; no API call needed")
        return {"complete": len(IDS), "new_requests": 0}
    for rid in pending:
        number = len(items[rid]["attempts"]) + 1
        if number > MAX_ATTEMPTS:
            raise ValueError(f"{rid}: three technical attempts already recorded")
        if any(p.exists() for p in runtime.attempt_paths(folder, rid, number)):
            raise ValueError(f"Unregistered next-attempt files for {rid}")
    google.api_key()
    queue = deque([rid for rid in IDS if rid in retries] + [rid for rid in pending if rid not in retries])
    stop, active, failures = threading.Event(), {}, []
    calls = 0
    session_started = runtime.utc_now()
    file_io.atomic_write_json(journal_path, journal)

    def consume(future):
        rid, response_path = active.pop(future)
        item = items[rid]
        try:
            future.result()
        except BaseException as exc:
            item["status"] = "api_error"
            item["attempts"][-1].update(error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
            file_io.atomic_write_json(journal_path, journal)
            failures.append(f"{rid}: {type(exc).__name__}")
            stop.set()
            return
        try:
            runtime.save_result(journal_path, journal, rid, response_path, checked)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failures.append(f"{rid}: local processing {type(exc).__name__}")
            stop.set()
            return
        if item["status"] != "complete":
            failures.append(f"{rid}: invalid response")
            stop.set()
        print(f"Gemini: {rid} {item['status']}; {sum(i['status'] == 'complete' for i in items.values())}/24 complete", flush=True)

    with stop_on_interrupt(stop) as interruption:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="validation-gemini") as pool:
            while active or (queue and not stop.is_set() and (limit is None or calls < limit)):
                try:
                    for future in [f for f in active if f.done()]:
                        consume(future)
                    if (queue and not stop.is_set() and len(active) < workers
                            and (limit is None or calls < limit)):
                        rid = queue.popleft()
                        item = items[rid]
                        number = len(item["attempts"]) + 1
                        request_path, response_path = runtime.attempt_paths(folder, rid, number)
                        file_io.atomic_write_json(request_path, packet["requests"][rid])
                        if item["status"] == "in_flight":
                            item["attempts"][-1]["acknowledged_ambiguous"] = True
                        item["attempts"].append({
                            "at": runtime.utc_now(), "request_sha256": sha256_file(request_path),
                            "retry_acknowledged": rid in retries,
                            "execution": {"workers": workers, "session_started_at_utc": session_started}})
                        item["status"] = "in_flight"
                        file_io.atomic_write_json(journal_path, journal)
                        print(f"Gemini: {rid}, attempt {number}; workers={workers}", flush=True)
                        future = pool.submit(invoke_and_save, packet["requests"][rid], packet["config"], response_path, stop)
                        active[future] = rid, response_path
                        calls += 1
                        continue
                    if active:
                        wait(active, timeout=0.2, return_when=FIRST_COMPLETED)
                except KeyboardInterrupt:
                    interruption["interrupted"] = True
                    stop.set()
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    failures.append(f"Coordinator: {type(exc).__name__}")
                    stop.set()
    verified_labels(run, packet)
    complete = sum(i["status"] == "complete" for i in items.values())
    print(f"Gemini validation: {complete}/24 complete; {calls} new request(s)", flush=True)
    if failures:
        raise RuntimeError("; ".join(failures) + "; inspect before --ack-retry")
    if interruption["interrupted"]:
        raise KeyboardInterrupt
    return {"complete": complete, "new_requests": calls}


def status(run=DEFAULT_RUN):
    packet = load_packet(run)
    labels, journal = verified_labels(run, packet)
    items = journal["items"] if journal else new_journal(packet)["items"]
    result = {"planned": len(IDS), "complete": len(labels), "remaining": len(IDS) - len(labels),
              "model": packet["config"]["model"], "thinking_level": packet["config"]["thinking_level"],
              "states": dict(Counter(i["status"] for i in items.values())),
              "unresolved_ids": [rid for rid, item in items.items() if item["status"] not in {"pending", "complete"}],
              "recoverable_response_ids": [rid for rid, item in items.items() if item["status"] == "in_flight"
                  and runtime.attempt_paths(Path(run).resolve() / "gemini", rid, len(item["attempts"]))[1].exists()],
              "actual_model_versions": sorted({l["model_version"] for l in labels.values()}),
              "automatic_retries": 0, "maximum_workers": MAX_WORKERS}
    print(json.dumps(result, indent=2))
    return result


def export_results(run=DEFAULT_RUN):
    packet = load_packet(run)
    labels, journal = verified_labels(run, packet)
    ordered = [labels[rid] for rid in IDS if rid in labels]
    folder = Path(run).resolve() / "exports"
    file_io.atomic_write_text(folder / "gemini_labels.jsonl", "".join(json.dumps(l, ensure_ascii=False) + "\n" for l in ordered))
    fields = ["review_id", *google.graders.CRITERIA, "mean", "naturalness", "needs_adjudication", "model_version"]
    file_io.atomic_write_csv(folder / "gemini_scores.csv", [
        {"review_id": l["review_id"], **l["scores"], "mean": l["task2_mean_raw"],
         "naturalness": l["naturalness"], "needs_adjudication": l["needs_adjudication"],
         "model_version": l["model_version"]} for l in ordered], fields)
    summary = {"planned": len(IDS), "complete": len(ordered), "partial": len(ordered) != len(IDS),
               "missing_ids": [rid for rid in IDS if rid not in labels], "packet_sha256": stable_hash(packet["manifest"]),
               "attempts": sum(len(i["attempts"]) for i in journal["items"].values()) if journal else 0,
               "label_status": "provisional_automated_scores_pending_examiner_validation",
               "exported_at_utc": runtime.utc_now()}
    file_io.atomic_write_json(folder / "gemini_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Validate packet and saved traces, read-only/offline")
    commands.add_parser("status", help="Report verified progress, read-only/offline")
    live = commands.add_parser("score", help="Run or resume bounded concurrent requests")
    live.add_argument("--live", action="store_true")
    live.add_argument("--workers", type=int, default=2)
    live.add_argument("--limit", type=int)
    live.add_argument("--ack-retry", action="append", default=[], metavar="CV_ID")
    commands.add_parser("export", help="Export verified labels offline; incomplete exports marked partial")
    args = parser.parse_args(argv)
    try:
        if args.command in {"check", "status"}:
            status(args.run)
        elif args.command == "score":
            score(args.run, workers=args.workers, limit=args.limit, retries=args.ack_retry, live=args.live)
        else:
            export_results(args.run)
    except KeyboardInterrupt:
        print("Gemini validation stopped after saving running responses. Repeat the command to continue.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"Gemini validation stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
