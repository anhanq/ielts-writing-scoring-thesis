#!/usr/bin/env python3
"""Run the 150 neutral TN14 essays at medium effort only.

Live grading requires --score. Offline checking never loads API credentials.
The existing frozen single-effort grader is reused without prompt changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.synthetic_generation import score_tn14_essays as grader

EFFORTS = ("medium", "high")
DEFAULT_EFFORTS = ("medium",)
DEFAULT_MEDIUM = grader.DEFAULT_OUTPUT
DEFAULT_HIGH = grader.protocol.BASE / "scoring_high_run_01"
DEFAULT_RETRY_LOG_DIR = grader.protocol.BASE / "technical_retry_sessions"
QUOTE_ERRORS = {f"{criterion} evidence is not an exact essay excerpt" for criterion in grader.CRITERIA}
QUOTE_ERRORS.add("Naturalness evidence is not 1–3 exact essay excerpts")


def retry_groups(values: list[str]) -> dict[str, tuple[str, ...]]:
    groups = {effort: [] for effort in EFFORTS}
    for value in values:
        parts = value.split(":")
        if len(parts) != 2 or parts[0] not in EFFORTS or parts[1] not in grader.IDS:
            raise ValueError("Use --retry-in-flight medium:Z001 or high:Z001 with the actual in-flight ID")
        effort, rid = parts
        if rid in groups[effort]:
            raise ValueError("Duplicate in-flight retry acknowledgment")
        groups[effort].append(rid)
    return {key: tuple(ids) for key, ids in groups.items()}


def selected_efforts(efforts: tuple[str, ...]) -> tuple[str, ...]:
    """Keep historical paired orchestration explicit; live CLI uses medium only."""
    efforts = tuple(efforts)
    if not efforts or len(set(efforts)) != len(efforts) or any(e not in EFFORTS for e in efforts):
        raise ValueError("Efforts must be a nonempty, unique selection of medium/high")
    return efforts


def preflight(packet: Path, directories: dict[str, Path], *, resume: bool,
              retries: dict[str, tuple[str, ...]],
              efforts: tuple[str, ...] = DEFAULT_EFFORTS) -> dict:
    """Validate selected arms without reading inactive run manifests."""
    efforts = selected_efforts(efforts)
    if any(ids for effort, ids in retries.items() if effort not in efforts):
        raise ValueError("In-flight retries must belong to an active effort; current CLI uses medium only")
    packet = packet.resolve()
    directories = {k: v.resolve() for k, v in directories.items()}
    medium, high = (directories[k] for k in EFFORTS)
    if medium.is_relative_to(high) or high.is_relative_to(medium):
        raise ValueError("Medium and high runs must be separate, non-nested directories")
    for out in directories.values():
        if out.is_relative_to(packet) or packet.is_relative_to(out):
            raise ValueError("Scoring outputs must be separate from the frozen packet")
    requests, schema = grader.load_packet(packet)
    arms = []
    for effort in efforts:
        out = directories[effort]
        options = grader.settings(grader.MODEL, grader.MAX_TOKENS, effort)
        config = grader.frozen_config(packet, options)
        manifest_path = out / "run_manifest.json"
        complete = 0
        manifest = None
        if manifest_path.exists():
            if not resume:
                raise ValueError(f"{effort} run exists; use --score --resume after inspecting its status")
            manifest = grader.read_json(manifest_path)
            if manifest.get("config") != config:
                raise ValueError(f"{effort} run configuration differs; use a separately versioned run")
            labels = grader.verify_saved(out, manifest, requests, schema)
            complete = len(labels)
            for rid in retries[effort]:
                if manifest["items"][rid]["status"] != "in_flight":
                    raise ValueError(f"{effort}:{rid} is not in_flight")
            unresolved = [rid for rid, item in manifest["items"].items()
                          if item["status"] == "in_flight" and rid not in retries[effort]]
            if unresolved:
                raise ValueError(f"Inspect interrupted {effort} calls before explicitly acknowledging a retry: {', '.join(unresolved)}")
        else:
            if retries[effort]:
                raise ValueError(f"Cannot acknowledge an interrupted call in an absent {effort} run")
            if out.exists() and any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError(f"Nonempty untracked {effort} directory; choose a clean destination")
        arms.append({"effort": effort, "out_dir": out, "options": options,
                     "config": config, "manifest": manifest,
                     "existing_manifest": manifest_path.exists(), "completed_labels": complete})
    return {"packet": packet, "arms": arms, "requests": requests,
            "request_count_per_effort": len(requests)}


def run_both(packet: Path, medium: Path, high: Path, *, resume: bool = False,
             retry_in_flight: list[str] | None = None, client_factory=None,
             efforts: tuple[str, ...] = DEFAULT_EFFORTS) -> dict:
    """Run selected efforts; the default and current CLI policy are medium only."""
    efforts = selected_efforts(efforts)
    retries = retry_groups(retry_in_flight or [])
    if any(retries.values()) and not resume:
        raise ValueError("In-flight retry acknowledgment requires --resume")
    plan = preflight(packet, {"medium": medium, "high": high}, resume=resume,
                     retries=retries, efforts=efforts)
    results = {}
    for arm in plan["arms"]:
        effort = arm["effort"]
        print(f"TN14 {effort}: {arm['completed_labels']}/150 already completed", flush=True)
        results[effort] = grader.score(
            plan["packet"], arm["out_dir"], resume=arm["existing_manifest"], options=arm["options"],
            client_factory=client_factory or grader.create_client, retry_in_flight=retries[effort])
    return results


def quote_retry_settings(packet: Path, medium: Path, high: Path, *, resume: bool,
                         max_quote_attempts: int, retry_log_dir: Path) -> Path:
    """Check the opt-in policy without making directories or loading credentials."""
    if not resume:
        raise ValueError("--retry-invalid-quotes requires --resume")
    if type(max_quote_attempts) is not int or max_quote_attempts < 2:
        raise ValueError("--max-quote-attempts must be at least 2 when quote retries are enabled")
    log_dir = Path(retry_log_dir).resolve()
    for protected in (packet, medium, high):
        protected = Path(protected).resolve()
        if log_dir.is_relative_to(protected) or protected.is_relative_to(log_dir):
            raise ValueError("Quote retry logs must be separate from the packet and both scoring directories")
    return log_dir


def _quote_only_failure(response: dict, rid: str, essay: str) -> bool:
    """Audit format and exact excerpts only; never select on a score's magnitude.

    These structural checks mirror the frozen validators so an earlier bad quote
    cannot hide another invalid field. Nothing in the response is repaired, and
    the frozen validator must independently report an exact-excerpt failure.
    """
    if (not isinstance(response, dict) or response.get("stop_reason") != "end_turn"
            or not isinstance(response.get("text_blocks"), list)
            or len(response["text_blocks"]) != 1
            or not isinstance(response["text_blocks"][0], str)
            or "refusal" in response.get("content_block_types", [])):
        return False
    try:
        value = grader.strict_json(response["text_blocks"][0])
    except (ValueError, TypeError):
        return False
    required = {"review_id", "criteria", "needs_adjudication", "uncertainty_note", "naturalness"}
    if (not isinstance(value, dict) or set(value) != required or value["review_id"] != rid
            or not isinstance(value["criteria"], dict)
            or set(value["criteria"]) != set(grader.CRITERIA)
            or type(value["needs_adjudication"]) is not bool
            or not isinstance(value["uncertainty_note"], str)
            or bool(value["uncertainty_note"].strip()) != value["needs_adjudication"]):
        return False
    quotes = []
    for criterion in grader.CRITERIA:
        record = value["criteria"][criterion]
        if not isinstance(record, dict) or set(record) != {"band", "rationale", "evidence"}:
            return False
        try:
            # Format validity only: no threshold, comparison, aggregation or logging.
            grader.scoring_helper.validate_band(record["band"])
        except ValueError:
            return False
        if not isinstance(record["rationale"], str) or not record["rationale"].strip():
            return False
        quotes.append(record["evidence"])
    natural = value["naturalness"]
    if (not isinstance(natural, dict) or set(natural) != {"category", "rationale", "evidence"}
            or natural["category"] not in grader.protocol.NATURALNESS
            or not isinstance(natural["rationale"], str) or not natural["rationale"].strip()):
        return False
    quotes.append(natural["evidence"])
    if any(not isinstance(group, list) or not 1 <= len(group) <= 3
           or any(not isinstance(q, str) or not q.strip() for q in group) for group in quotes):
        return False
    if not any(q not in essay for group in quotes for q in group):
        return False
    try:
        grader.response_value(response, rid, essay)
    except ValueError as exc:
        return str(exc) in QUOTE_ERRORS
    return False


def _progress(plan: dict) -> list[dict]:
    """Record only operational state, never labels or score values."""
    progress = []
    for arm in plan["arms"]:
        state = {"effort": arm["effort"], "completed_items": arm["completed_labels"]}
        manifest = arm["manifest"]
        for request in plan["requests"]:
            rid = request["review_id"]
            item = manifest["items"][rid] if manifest is not None else {"status": "pending", "attempts": []}
            if item["status"] != "completed":
                attempts = item.get("attempts", [])
                state.update(review_id=rid, status=item["status"], attempts_used=len(attempts))
                if attempts:
                    state["latest_response_sha256"] = attempts[-1].get("response_sha256")
                break
        else:
            state["status"] = "completed"
        progress.append(state)
    return progress


def _check_retry_candidates(plan: dict, max_quote_attempts: int,
                            retries: dict[str, tuple[str, ...]], events: list[dict]) -> None:
    for arm, state in zip(plan["arms"], _progress(plan)):
        status = state["status"]
        if status in {"pending", "completed"}:
            continue
        rid, effort = state["review_id"], arm["effort"]
        if status == "in_flight" and rid in retries[effort]:
            continue  # Separately and explicitly acknowledged by the user.
        if status != "invalid_response":
            raise RuntimeError(f"{effort}:{rid}: {status} is not eligible for automatic quote retry")
        item = arm["manifest"]["items"][rid]
        attempts = item.get("attempts", [])
        if (not attempts or any(a.get("number") != i for i, a in enumerate(attempts, 1))
                or attempts[-1].get("status") != "invalid_response"
                or not {"response_path", "response_sha256"}.issubset(attempts[-1])):
            raise RuntimeError(f"{effort}:{rid}: no verified latest invalid response for quote retry")
        if len(attempts) >= max_quote_attempts:
            events.append({"action": "attempt_cap_reached", **state})
            raise RuntimeError(f"{effort}:{rid}: quote retry cap reached ({len(attempts)}/{max_quote_attempts} total attempts)")
        response = grader.read_json(arm["out_dir"] / attempts[-1]["response_path"])
        request = next(r for r in plan["requests"] if r["review_id"] == rid)
        essay = grader.strict_json(request["user_message"])["essay"]
        if not _quote_only_failure(response, rid, essay):
            events.append({"action": "ineligible_invalid_response", **state})
            raise RuntimeError(f"{effort}:{rid}: invalid response is not solely an exact-excerpt failure")
        events.append({"action": "quote_retry_ready", **state,
                       "next_attempt": len(attempts) + 1})


def run_with_quote_retries(packet: Path, medium: Path, high: Path, *, resume: bool = False,
                           retry_in_flight: list[str] | None = None, client_factory=None,
                           max_quote_attempts: int = 3,
                           retry_log_dir: Path = DEFAULT_RETRY_LOG_DIR,
                           efforts: tuple[str, ...] = DEFAULT_EFFORTS) -> dict:
    """Resume the unchanged grader only after a bounded, verified quote failure."""
    efforts = selected_efforts(efforts)
    log_dir = quote_retry_settings(packet, medium, high, resume=resume,
                                   max_quote_attempts=max_quote_attempts, retry_log_dir=retry_log_dir)
    directories = {"medium": medium, "high": high}
    retries = retry_groups(retry_in_flight or [])
    plan = preflight(packet, directories, resume=resume, retries=retries, efforts=efforts)
    session_path = log_dir / f"quote_retry_{uuid4().hex}.json"
    session = {"created_at": grader.utc_now(), "status": "verified",
               "policy": {"retry_invalid_quotes": True, "max_quote_attempts": max_quote_attempts,
                          "attempt_limit_scope": "total_attempts_per_essay_per_effort",
                          "eligible_failure": "exact_excerpt_only", "completed_items": "never_regraded"},
               "packet_dir": str(plan["packet"]),
               "arms": [{"effort": arm["effort"], "out_dir": str(arm["out_dir"]),
                         "frozen_config": arm["config"]} for arm in plan["arms"]],
               "progress": _progress(plan), "events": []}
    grader.atomic_write_json(session_path, session)
    print(f"Bounded quote retry session: {session_path}", flush=True)
    try:
        # At most one newly failed attempt per pass, with a finite total budget.
        for _ in range(len(plan["requests"]) * len(efforts) * max_quote_attempts + 1):
            _check_retry_candidates(plan, max_quote_attempts, retries, session["events"])
            before = _progress(plan)
            session.update(status="scoring", progress=before)
            grader.atomic_write_json(session_path, session)
            try:
                results = run_both(packet, medium, high, resume=True,
                                   retry_in_flight=[f"{effort}:{rid}" for effort in efforts for rid in retries[effort]],
                                   client_factory=client_factory, efforts=efforts)
            except RuntimeError as exc:
                # Acknowledgments remain valid until that particular interrupted call is retried.
                for effort in efforts:
                    if retries[effort]:
                        manifest = grader.read_json(Path(directories[effort]) / "run_manifest.json")
                        retries[effort] = tuple(rid for rid in retries[effort]
                                                if manifest["items"][rid]["status"] == "in_flight")
                # This checks frozen hashes/config and every completed label before any repeat.
                plan = preflight(packet, directories, resume=True, retries=retries, efforts=efforts)
                after = _progress(plan)
                session.update(progress=after)
                failures = [(old, new) for old, new in zip(before, after)
                            if new["status"] == "invalid_response"
                            and str(exc) == f"{new['review_id']}: invalid or incomplete response; inspect before --resume"]
                if not failures:
                    raise
                if all(old == new for old, new in failures):
                    session["events"].append({"action": "no_progress", "progress": after})
                    raise RuntimeError("Quote retry stopped: no new verified failed attempt") from exc
                session["events"].append({"action": "grading_stopped_on_invalid_response", "progress": after})
                continue
            plan = preflight(packet, directories, resume=True, retries=retry_groups([]), efforts=efforts)
            session.update(status="completed", progress=_progress(plan), finished_at=grader.utc_now())
            grader.atomic_write_json(session_path, session)
            return results
        raise RuntimeError("Quote retry stopped: finite session attempt budget exhausted")
    except BaseException as exc:
        session.update(status="stopped", error_type=type(exc).__name__, finished_at=grader.utc_now())
        grader.atomic_write_json(session_path, session)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path, default=grader.DEFAULT_PACKET)
    parser.add_argument("--medium-dir", type=Path, default=DEFAULT_MEDIUM)
    parser.add_argument("--high-dir", type=Path, default=DEFAULT_HIGH,
                        help="Reserved historical high directory, protected from overlap; never scored by this CLI")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check the packet and medium run offline")
    mode.add_argument("--score", action="store_true",
                      help="Grade 150 medium-effort primary responses, plus explicitly enabled technical retries")
    mode.add_argument("--verify", action="store_true", help="Verify the completed medium run offline")
    parser.add_argument("--resume", action="store_true", help="Continue the medium run; start it normally if absent")
    parser.add_argument("--retry-in-flight", nargs="+", default=[], metavar="EFFORT:Z_ID")
    parser.add_argument("--retry-invalid-quotes", action="store_true",
                        help="With --resume, retry only verified exact-excerpt failures, within a total attempt cap")
    parser.add_argument("--max-quote-attempts", type=int, default=3,
                        help="Maximum TOTAL attempts per essay per effort when quote retries are enabled (default: 3)")
    parser.add_argument("--retry-log-dir", type=Path, default=DEFAULT_RETRY_LOG_DIR,
                        help="Operational quote retry session logs, outside both scoring directories")
    args = parser.parse_args(argv)
    try:
        if args.retry_in_flight and not (args.score and args.resume):
            raise ValueError("In-flight retry acknowledgment requires --score --resume")
        if args.retry_invalid_quotes:
            if args.verify:
                raise ValueError("--retry-invalid-quotes applies only to --score or --check with --resume")
            quote_retry_settings(args.packet_dir, args.medium_dir, args.high_dir, resume=args.resume,
                                 max_quote_attempts=args.max_quote_attempts, retry_log_dir=args.retry_log_dir)
        if args.verify:
            if args.resume:
                raise ValueError("--verify does not use --resume")
            preflight(args.packet_dir, {"medium": args.medium_dir, "high": args.high_dir},
                      resume=True, retries=retry_groups([]))
            grader.load_completed_labels(args.medium_dir)
            print("Medium 150-label run verified offline; API calls: 0")
        elif args.check:
            plan = preflight(args.packet_dir, {"medium": args.medium_dir, "high": args.high_dir},
                             resume=args.resume, retries=retry_groups([]))
            print(f"Prepared: {plan['request_count_per_effort']} responses × medium only; API calls: 0")
            for arm in plan["arms"]:
                print(f"{arm['effort']}: {arm['out_dir']}")
            if args.retry_invalid_quotes:
                _check_retry_candidates(plan, args.max_quote_attempts, retry_groups([]), [])
                print(f"Quote retry policy: exact-excerpt failures only; {args.max_quote_attempts} total attempts per essay per effort")
        else:
            runner = run_with_quote_retries if args.retry_invalid_quotes else run_both
            retry_options = ({"max_quote_attempts": args.max_quote_attempts,
                              "retry_log_dir": args.retry_log_dir} if args.retry_invalid_quotes else {})
            runner(args.packet_dir, args.medium_dir, args.high_dir, resume=args.resume,
                   retry_in_flight=args.retry_in_flight, **retry_options)
            print("Medium effort complete. Labels are provisional; compare against the finalized examiner reference offline.")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(2, f"TN14 medium grading stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
