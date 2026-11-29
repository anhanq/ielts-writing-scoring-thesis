#!/usr/bin/env python3
"""Run disjoint Gemini essay batches concurrently, preserving the frozen N80 run."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.synthetic_generation import score_mass_production_gemini as base

DEFAULT_RUN = base.DEFAULT_RUN
VERSION = "n80_gemini_parallel_execution_v1"


def partition(batches):
    if type(batches) is not int or not 1 <= batches <= 8:
        raise ValueError("--batches must be an integer from 1 to 8")
    width, extra = divmod(len(base.IDS), batches)
    result, start = {}, 0
    for index in range(batches):
        end = start + width + (index < extra)
        result[f"B{index + 1:02d}"] = list(base.IDS[start:end])
        start = end
    return result


def execution_hashes():
    return {**base.code_hashes(), str(Path(__file__).relative_to(ROOT)): base.sha256_file(Path(__file__))}


def plan_fields(packet, batches):
    return {
        "version": VERSION, "packet_sha256": base.stable_hash(packet["manifest"]),
        "code_sha256": execution_hashes(), "batches": partition(batches),
        "request_mode": "one unchanged stateless request per essay",
        "maximum_workers": 8, "automatic_retries": 0,
    }


def load_plan(run, packet=None):
    packet = packet if packet is not None else base.load_packet(run)
    plan = base.read_json(Path(run) / "gemini" / "parallel_plan.json")
    groups = plan.get("batches")
    if not isinstance(groups, dict):
        raise ValueError("Invalid parallel batch plan")
    expected = plan_fields(packet, len(groups))
    if (set(plan) != {*expected, "prepared_at_utc"}
            or any(plan.get(key) != value for key, value in expected.items())):
        raise ValueError("Frozen parallel plan, implementation or source packet changed")
    verify_execution_metadata(run, plan)
    return plan


def verify_execution_metadata(run, plan):
    path = Path(run) / "gemini" / "run_manifest.json"
    if not path.exists():
        return
    journal = base.read_json(path)
    plan_hash = base.stable_hash(plan)
    required = {"mode", "batch", "workers", "request_interval_seconds", "plan_sha256", "session_started_at_utc"}
    for rid, item in journal["items"].items():
        for attempt in item["attempts"]:
            if "execution" not in attempt:  # Historical sequential attempts have no execution extension.
                continue
            execution = attempt["execution"]
            if not isinstance(execution, dict) or set(execution) != required:
                raise ValueError(f"Invalid parallel execution metadata: {rid}")
            workers = execution["workers"]
            interval = execution["request_interval_seconds"]
            if (execution["mode"] != "parallel" or execution["plan_sha256"] != plan_hash
                    or rid not in plan["batches"].get(execution["batch"], [])
                    or type(workers) is not int or not 1 <= workers <= min(8, len(plan["batches"]))
                    or isinstance(interval, bool) or not isinstance(interval, (int, float))
                    or not math.isfinite(interval) or interval < 0
                    or not isinstance(execution["session_started_at_utc"], str)
                    or not execution["session_started_at_utc"].strip()):
                raise ValueError(f"Parallel execution metadata differs from frozen plan: {rid}")


def prepare(run=DEFAULT_RUN, *, batches=4):
    partition(batches)
    run = Path(run)
    folder = run / "gemini"
    with base.run_state.exclusive_run_lock(folder / "scoring_session.json"):
        with base.run_state.exclusive_run_lock(folder / "run_manifest.json"):
            packet = base.load_packet(run)
            base.verified_labels(run, packet)
            path = folder / "parallel_plan.json"
            if path.exists():
                plan = load_plan(run, packet)
                if len(plan["batches"]) != batches:
                    raise ValueError("Existing parallel plan has a different batch partition")
            else:
                plan = {**plan_fields(packet, batches), "prepared_at_utc": base.runtime.utc_now()}
                base.file_io.atomic_write_json(path, plan)
    print(f"Prepared {batches} disjoint batches for 80 essays. No API calls made.")
    return plan


@contextmanager
def stop_on_interrupt(stop):
    """Stop submitting on Ctrl-C, keeping current responses and locks until drained."""
    state = {"interrupted": False}
    previous = None
    installed = threading.current_thread() is threading.main_thread()
    if installed:
        previous = signal.getsignal(signal.SIGINT)
        def handler(signum, frame):
            state["interrupted"] = True
            stop.set()
            print("Stopping new requests; waiting for running requests to save their responses...", flush=True)
        signal.signal(signal.SIGINT, handler)
    try:
        yield state
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous)


def invoke_and_save(request, config, response_path, stop):
    """Workers write distinct raw-response files; they never modify the journal."""
    try:
        response = base.invoke(request, config)
        base.file_io.atomic_write_json(response_path, response)
        if not isinstance(response, dict) or response.get("http_status") != 200:
            stop.set()
        return response
    except BaseException:
        stop.set()
        raise


def score(run=DEFAULT_RUN, *, workers=4, limit=None, retries=None, request_interval=2.0):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("--workers must be an integer from 1 to 8")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("--limit must be a positive integer")
    if (isinstance(request_interval, bool) or not isinstance(request_interval, (int, float))
            or not math.isfinite(request_interval) or request_interval < 0):
        raise ValueError("--request-interval must be a finite non-negative number")
    retries = [] if retries is None else list(retries)
    if len(retries) != len(set(retries)) or any(rid not in base.IDS for rid in retries):
        raise ValueError("Retry IDs must be unique valid N001–N080 IDs")
    run = Path(run)
    folder = run / "gemini"
    with base.run_state.exclusive_run_lock(folder / "scoring_session.json"):
        with base.run_state.exclusive_run_lock(folder / "run_manifest.json"):
            return score_locked(run, workers=workers, limit=limit, retries=retries,
                                request_interval=float(request_interval))


def score_locked(run, *, workers, limit, retries, request_interval):
    packet = base.load_packet(run)
    plan = load_plan(run, packet)
    if workers > len(plan["batches"]):
        raise ValueError("--workers cannot exceed the prepared batch count")
    labels, journal = base.verified_labels(run, packet)
    folder = run / "gemini"
    journal_path = folder / "run_manifest.json"
    if journal is None:
        journal = {
            "fingerprint": base.stable_hash({"jobs": packet["requests"], "provenance": base.provenance(packet)}),
            "provenance": base.provenance(packet), "created_at": base.runtime.utc_now(),
            "items": {rid: {"status": "pending", "attempts": []} for rid in base.IDS},
        }
    items = journal["items"]
    versions = {label["model_version"] for label in labels.values()}
    rows = {row["review_id"]: row for row in packet["rows"]}
    def checked(rid, response):
        label = base.normalize(rows[rid], response, packet["config"])
        if versions and label["model_version"] not in versions:
            raise ValueError("Gemini modelVersion changed; inspect before further scoring")
        versions.add(label["model_version"])
        return label

    # A response persisted by a prior worker is recovered without a paid call.
    for rid, item in items.items():
        if item["status"] == "in_flight" and item["attempts"]:
            _, response_path = base.runtime.attempt_paths(folder, rid, len(item["attempts"]))
            if response_path.exists():
                base.runtime.save_result(journal_path, journal, rid, response_path, checked)
    blocked = {rid for rid, item in items.items() if item["status"] not in {"pending", "complete"}}
    if set(retries) != blocked:
        raise ValueError(f"Unresolved attempts: {sorted(blocked)}. Inspect logs and acknowledge each with --ack-retry ID; do not acknowledge completed IDs.")
    pending = [rid for rid, item in items.items() if item["status"] != "complete"]
    if not pending:
        print("Gemini: 80/80 complete; no API call needed")
        return
    # Check the complete intended queue before any request, including orphan files.
    for rid in pending:
        number = len(items[rid]["attempts"]) + 1
        if number > 3:
            raise ValueError(f"{rid}: three technical attempts already recorded")
        if any(path.exists() for path in base.runtime.attempt_paths(folder, rid, number)):
            raise ValueError(f"Unregistered attempt file for {rid}/{number}")
    base.api_key()
    queues = {batch: deque([rid for rid in ids if rid in retries]
                           + [rid for rid in ids if rid in pending and rid not in retries])
              for batch, ids in plan["batches"].items()}
    batch_order = deque(queues)
    active, busy, failures = {}, set(), []
    stop = threading.Event()
    calls, next_launch = 0, 0.0
    plan_hash = base.stable_hash(plan)
    session_started = base.runtime.utc_now()
    base.file_io.atomic_write_json(journal_path, journal)

    def consume(future):
        rid, batch, response_path = active.pop(future)
        busy.remove(batch)
        item = items[rid]
        try:
            future.result()
        except BaseException as exc:
            # Keep exception messages out of the journal because they may contain credentials.
            item["status"] = "api_error"
            item["attempts"][-1].update(error_type=type(exc).__name__,
                                         http_status=getattr(exc, "status_code", None))
            base.file_io.atomic_write_json(journal_path, journal)
            failures.append(f"{rid}: {type(exc).__name__}")
            stop.set()
            return
        try:
            base.runtime.save_result(journal_path, journal, rid, response_path, checked)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            # The raw response remains recoverable if local persistence failed.
            failures.append(f"{rid}: local processing {type(exc).__name__}")
            stop.set()
            return
        if item["status"] != "complete":
            failures.append(f"{rid}: invalid response")
            stop.set()
        completed = sum(item["status"] == "complete" for item in items.values())
        print(f"{batch}: {rid} {item['status']}; total {completed}/80", flush=True)

    with stop_on_interrupt(stop) as interruption:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gemini-batch") as pool:
            while active or (not stop.is_set() and any(queues.values()) and (limit is None or calls < limit)):
                try:
                    # Process every ready response before deciding to spend on another request.
                    for future in [future for future in active if future.done()]:
                        consume(future)
                    can_submit = (not stop.is_set() and len(active) < workers
                                  and (limit is None or calls < limit) and time.monotonic() >= next_launch)
                    chosen = None
                    if can_submit:
                        retry_waiting = any(rid in retries for queue in queues.values() for rid in queue)
                        for _ in range(len(batch_order)):
                            batch = batch_order[0]
                            batch_order.rotate(-1)
                            if (queues[batch] and batch not in busy
                                    and (not retry_waiting or queues[batch][0] in retries)):
                                chosen = batch
                                break
                    if chosen is not None:
                        rid = queues[chosen].popleft()
                        item = items[rid]
                        number = len(item["attempts"]) + 1
                        request_path, response_path = base.runtime.attempt_paths(folder, rid, number)
                        base.file_io.atomic_write_json(request_path, packet["requests"][rid])
                        item["attempts"].append({
                            "at": base.runtime.utc_now(), "request_sha256": base.sha256_file(request_path),
                            "retry_acknowledged": rid in retries,
                            "execution": {"mode": "parallel", "batch": chosen, "workers": workers,
                                          "request_interval_seconds": request_interval,
                                          "plan_sha256": plan_hash, "session_started_at_utc": session_started},
                        })
                        item["status"] = "in_flight"
                        base.file_io.atomic_write_json(journal_path, journal)
                        print(f"{chosen}: {rid}, attempt {number}; workers={workers}", flush=True)
                        future = pool.submit(invoke_and_save, packet["requests"][rid], packet["config"], response_path, stop)
                        active[future] = (rid, chosen, response_path)
                        busy.add(chosen)
                        calls += 1
                        next_launch = time.monotonic() + request_interval
                        continue
                    if active:
                        timeout = 0.2
                        if not stop.is_set() and len(active) < workers:
                            timeout = min(timeout, max(0.001, next_launch - time.monotonic()))
                        wait(active, timeout=timeout, return_when=FIRST_COMPLETED)
                    elif not stop.is_set() and any(queues.values()) and (limit is None or calls < limit):
                        stop.wait(min(0.2, max(0.001, next_launch - time.monotonic())))
                except KeyboardInterrupt:
                    interruption["interrupted"] = True
                    stop.set()
                    print("Stopping new requests; saving responses already in progress...", flush=True)
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    failures.append(f"Coordinator: {type(exc).__name__}")
                    stop.set()
            # Executor exit waits for workers even after an unexpected coordinator error.
    base.verified_labels(run, packet)
    complete = sum(item["status"] == "complete" for item in items.values())
    print(f"Gemini parallel: {complete}/80 complete; {calls} new request(s)", flush=True)
    if failures:
        raise RuntimeError("; ".join(failures) + "; inspect before --ack-retry")
    if interruption["interrupted"]:
        raise KeyboardInterrupt


def status(run=DEFAULT_RUN):
    packet = base.load_packet(run)
    plan = load_plan(run, packet)
    labels, journal = base.verified_labels(run, packet)
    items = journal["items"] if journal else {rid: {"status": "pending"} for rid in base.IDS}
    result = {
        "planned": len(base.IDS), "complete": len(labels), "remaining": len(base.IDS) - len(labels),
        "model": packet["config"]["model"], "thinking_level": packet["config"]["thinking_level"],
        "states": dict(Counter(item["status"] for item in items.values())),
        "unresolved_ids": [rid for rid, item in items.items() if item["status"] not in {"pending", "complete"}],
        "batches": {batch: {"ids": ids, "planned": len(ids),
                             "complete": sum(items[rid]["status"] == "complete" for rid in ids),
                             "states": dict(Counter(items[rid]["status"] for rid in ids))}
                    for batch, ids in plan["batches"].items()},
    }
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Freeze disjoint batch assignment offline")
    prep.add_argument("--batches", type=int, default=4)
    live = commands.add_parser("score", help="Run or continue bounded concurrent requests")
    live.add_argument("--live", action="store_true")
    live.add_argument("--workers", type=int, default=4)
    live.add_argument("--limit", type=int)
    live.add_argument("--ack-retry", action="append", default=[], metavar="ID")
    live.add_argument("--request-interval", type=float, default=2.0)
    commands.add_parser("status", help="Show shared and per-batch progress offline")
    commands.add_parser("export", help="Export through the original verified scoring protocol")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.run, batches=args.batches)
        elif args.command == "score":
            if not args.live:
                raise ValueError("No API calls made. Add --live to run scoring.")
            score(args.run, workers=args.workers, limit=args.limit, retries=args.ack_retry,
                  request_interval=args.request_interval)
        elif args.command == "status":
            status(args.run)
        else:
            load_plan(args.run)
            base.export_results(args.run)
    except KeyboardInterrupt:
        print("Gemini parallel stopped after saving running responses. Run the same command to continue.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"Gemini parallel stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
