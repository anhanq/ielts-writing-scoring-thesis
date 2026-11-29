#!/usr/bin/env python3
"""Prepare and run a blinded 12-response low-band prompt-polishing pilot."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import copy
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, read_csv, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import generate_profile_qualification_pool as profile
from scripts.synthetic_generation import generate_upper_band_model_comparison as upper
from scripts.synthetic_generation import mass_pilot_runtime as runtime
from scripts.synthetic_generation import run_generator_routing_pilot as routing

STUDY = ROOT / "experiments/low_band_prompt_polish/v1"
DEFAULT_RUN = STUDY / "runs/run_01"
NR02_SOURCE = ROOT / "experiments/score_spectrum_qualification/v1/profile_diagnostic_01/draft_realisation/draft_realisation.json"
DONORS = routing.DONORS
CONDITIONS = {"C00": ("original", "fixed"), "C10": ("NR02", "fixed"),
              "C01": ("original", "flexible"), "C11": ("NR02", "flexible")}
SCORE_FIELDS = ["review_id", "TR", "CC", "LR", "GRA", "naturalness", "score_confidence",
                "naturalness_confidence", "integrity", "decision", "reason"]
digest = upper.canonical_digest
_json, _csv_text = routing._json, routing._csv_text


def _code_hashes():
    # Include reused functions and their imported implementation dependencies.
    paths = [Path(__file__), ROOT / "scripts/synthetic_generation/analyze_low_band_prompt_polish.py"]
    return {**routing._code_hashes(), **{routing._relative(p): sha256_file(p) for p in paths}}


def build_plan():
    """Build every request offline from frozen seed data; no client or credentials."""
    design = read_json(STUDY / "design.json")
    settings = read_json(STUDY / "runtime_config.json")
    questions = read_json(STUDY / "questions.json")
    variants = read_json(STUDY / "prompt_variants.json")
    private_card = read_json(STUDY / "target_card_PRIVATE.json")
    source = ROOT / questions["source_file"]
    if sha256_file(source) != questions["source_file_sha256"]:
        raise ValueError("Question source changed")
    if sha256_file(ROOT / questions["metadata_snapshot_file"]) != questions["metadata_snapshot_sha256"]:
        raise ValueError("Question metadata snapshot changed")
    originals = {r["id"]: r for r in read_csv(source)}
    qs = questions["records"]
    if ([q["question_id"] for q in qs] != list(DONORS)
            or [q["source_prompt_id"] for q in qs] != ["OQ_1", "OQ_32", "OQ_34"]):
        raise ValueError("Expected the three predeclared development questions")
    for q in qs:
        o = originals[q["source_prompt_id"]]
        if (q["prompt_text"], q["source_label"], q["source_url"]) != (o["question"], o["source"], o["link"]):
            raise ValueError("Questions must remain verbatim from the supplied CSV")
    conditions = design["conditions"]
    if ({c["condition_id"]: (c["notes_mode"], c["form_mode"]) for c in conditions} != CONDITIONS
            or len(conditions) != 4 or design["planned_generation_calls"] != 12
            or settings["max_attempts_per_item"] != 3 or design["draws_per_question_condition"] != 1
            or design["target_anchor"] != 4.5 or design["profile_record_id"] != "CHI_12"
            or design["focal_donors"] != DONORS or settings["focal_donors"] != DONORS):
        raise ValueError("Expected the frozen 2 x 2 design and three-attempt ceiling")
    inherited = read_json(ROOT / settings["model_settings_reference"])["providers"]["gpt"]
    providers = {"gpt": copy.deepcopy(inherited)}
    if (inherited["model"], inherited["reasoning_effort"], inherited["max_output_tokens"]) != ("gpt-6.1-sol", "high", 8192):
        raise ValueError("Generator settings differ from the agreed high-effort GPT baseline")
    for document in (design, settings):
        if any(document[k] != inherited[k] for k in ("model", "reasoning_effort", "max_output_tokens")):
            raise ValueError("Design/runtime descriptions disagree with inherited generator settings")
    bundle = profile.load_bundle()
    original_components = bundle["documents"]["prompt_components.json"]
    source_profile = next(p for p in bundle["documents"]["profiles_PRIVATE.json"]["items"]
                          if p["source_profile_record_id"] == "CHI_12")
    if (private_card["source_profile"] != source_profile
            or sha256_file(ROOT / private_card["source_file"]) != private_card["source_sha256"]
            or sha256_file(ROOT / variants["source_components"]) != variants["source_components_sha256"]
            or sha256_file(NR02_SOURCE) != variants["source_draft_sha256"]):
        raise ValueError("Private target card or prompt provenance differs from frozen sources")
    original_notes = original_components["clarified_realisation"]["CHI_12"]
    draft = read_json(NR02_SOURCE)
    nr02 = next(x for x in draft["items"] if x["draft_note_id"] == "NR02")
    # Historical draft remains immutable; this experiment tests its wording prospectively.
    nr02_notes = nr02.get("draft_realisation", nr02.get("notes", nr02.get("realisation_notes")))
    if nr02_notes is None:
        nr02_notes = {c: nr02[c] for c in profile.CRITERIA}
    if (variants["original_notes"] != original_notes or variants["NR02_notes"] != nr02_notes
            or variants["original_format"] != original_components["format"]
            or not isinstance(variants["flexible_format"], str) or not variants["flexible_format"].strip()
            or variants["flexible_format"] == variants["original_format"]
            or design["flexible_format"] != variants["flexible_format"]
            or design["original_format"] != variants["original_format"]):
        raise ValueError("Prompt variants do not match the inherited notes and frozen NR02 draft")
    labels = profile.gen.load_level_labels(profile.CONFIG.parent / "feature_levels.csv")
    jobs = []
    target_cards = []
    for q in qs:
        donor = DONORS[q["question_id"]]
        card = copy.deepcopy(next(c for c in bundle["cards"].values()
                                  if c["prompt_id"] == donor and c["desired_overall_band"] == 4.5))
        if card["source_profile_record_id"] != "CHI_12":
            raise ValueError("Expected the unchanged CHI_12 profile")
        card["prompt_text"] = q["prompt_text"]
        target_cards.append({**card, "question_id": q["question_id"], "focal_donor": donor})
        originals_for_question = profile.assemble_request(card, original_components, labels)["input"]
        messages_by_arm = {}
        for c in conditions:
            components = copy.deepcopy(original_components)
            if c["notes_mode"] == "NR02":
                components["clarified_realisation"]["CHI_12"] = copy.deepcopy(nr02_notes)
            if c["form_mode"] == "flexible":
                components["format"] = variants["flexible_format"]
            reverted = copy.deepcopy(components)
            reverted["clarified_realisation"]["CHI_12"] = original_notes
            reverted["format"] = original_components["format"]
            if reverted != original_components:
                raise ValueError("Unintended prompt-component mutation")
            messages = profile.assemble_request(card, components, labels)["input"]
            messages_by_arm[c["condition_id"]] = messages
            request = upper.provider_request("gpt", copy.deepcopy(messages), {"providers": providers})
            jobs.append({"provider": "gpt", "target": 4.5, "condition_id": c["condition_id"],
                         "notes_mode": c["notes_mode"], "form_mode": c["form_mode"],
                         "question_id": q["question_id"], "source_prompt_id": q["source_prompt_id"],
                         "question": q["prompt_text"], "pair_id": q["question_id"], "draw": 1,
                         "origin": {"source_card_id": card["card_id"], "source_profile_record_id": "CHI_12",
                                    "focal_donor": donor, "error_profile_id": card["error_profile_id"]},
                         "target_levels": card["target_levels"],
                         "stored_component_reference": card["stored_component_reference"],
                         "request": request, "request_sha256": digest(request), "messages_sha256": digest(messages)})
        if messages_by_arm["C00"] != originals_for_question:
            raise ValueError("C00 must exactly reproduce the inherited baseline request messages")
        # Replacing only the four notes and/or one format line must recover the baseline byte-for-byte.
        for condition, messages in messages_by_arm.items():
            restored = copy.deepcopy(messages)
            if CONDITIONS[condition][0] == "NR02":
                for criterion in profile.CRITERIA:
                    if restored[1]["content"].count(nr02_notes[criterion]) != 1:
                        raise ValueError("NR02 note does not occur exactly once")
                    restored[1]["content"] = restored[1]["content"].replace(nr02_notes[criterion], original_notes[criterion])
            if CONDITIONS[condition][1] == "flexible":
                if restored[1]["content"].count(variants["flexible_format"]) != 1:
                    raise ValueError("Flexible format does not occur exactly once")
                restored[1]["content"] = restored[1]["content"].replace(variants["flexible_format"], variants["original_format"])
            if restored != originals_for_question:
                raise ValueError("Factorial invariants failed: unintended prompt difference")
    # The review ordering is independent of condition execution order and separates same-question neighbours.
    rng = random.Random(settings["review_seed"])
    for _ in range(10000):
        rng.shuffle(jobs)
        if all(a["question_id"] != b["question_id"] for a, b in zip(jobs, jobs[1:])):
            break
    else:
        raise ValueError("Could not construct a separated blind review order")
    for i, job in enumerate(jobs, 1):
        job["review_id"] = f"LP{i:03d}"
    lookup = {(j["question_id"], j["condition_id"]): j for j in jobs}
    batches, execution = {}, []
    batch_records = design["batches"]
    if len(batch_records) != 3 or {b["question_id"] for b in batch_records} != set(DONORS):
        raise ValueError("Expected three disjoint question batches")
    for b in batch_records:
        if len(b["condition_order"]) != 4 or set(b["condition_order"]) != set(CONDITIONS) or b["batch_id"] in batches:
            raise ValueError("Every batch must contain all four arms once")
        group = [lookup[b["question_id"], c] for c in b["condition_order"]]
        batches[b["batch_id"]] = [j["review_id"] for j in group]
        for j in group:
            j["batch_id"] = b["batch_id"]
        execution.extend(group)
    if len({j["request_sha256"] for j in execution}) != 12:
        raise ValueError("Duplicate planned generation requests")
    extra = {STUDY / n for n in ("design.json", "runtime_config.json", "questions.json", "prompt_variants.json", "target_card_PRIVATE.json")}
    extra.update((source, ROOT / questions["metadata_snapshot_file"], ROOT / settings["model_settings_reference"], NR02_SOURCE))
    extra.update(p for p in STUDY.glob("*.md"))
    return {"study_id": "low_band_prompt_polish_v1", "design": design, "settings": settings,
            "providers": providers, "jobs": execution, "batches": batches, "target_cards": target_cards,
            "private_profile": private_card, "source_sha256": routing._source_hashes((bundle,), extra),
            "code_sha256": _code_hashes()}


def prepare(run=DEFAULT_RUN):
    run = Path(run)
    plan = build_plan()
    checks = {"responses": 12, "questions": 3, "conditions": 4, "fresh_draws_per_cell": 1,
              "baseline_equals_inherited_messages": True, "only_four_notes_and_format_vary": True,
              "feature_vector_developer_focal_suffix_unchanged": True, "batches": plan["batches"],
              "review_order": sorted(j["review_id"] for j in plan["jobs"]),
              "request_sha256": {j["review_id"]: j["request_sha256"] for j in plan["jobs"]}}
    archive = ["# Private frozen requests", "", "Do not send to the examiner.", ""]
    for j in plan["jobs"]:
        archive += [f"## {j['review_id']} | {j['condition_id']} | {j['question_id']}", "", "```json",
                    json.dumps(j["request"], ensure_ascii=False, indent=2), "```", ""]
    mapping = {"researcher_only": True, "items": [{k: j[k] for k in
               ("review_id", "condition_id", "notes_mode", "form_mode", "question_id", "source_prompt_id", "target", "batch_id")}
               for j in sorted(plan["jobs"], key=lambda x: x["review_id"])]}
    with exclusive_run_lock(run / "operation.json"):
        if not (run / "prepare_manifest.json").exists() and (run / "generation").exists():
            raise ValueError("Generation exists without preparation")
        routing._freeze_files(run, {"plan_PRIVATE.json": _json(plan), "request_checks.json": _json(checks),
                             "prompts_PRIVATE_EN.md": "\n".join(archive),
                             "target_cards_PRIVATE.json": _json(plan["target_cards"]),
                             "id_mapping_PRIVATE.json": _json(mapping)}, "prepare_manifest.json")
    print(f"Prepared 12 requests in three batches. No API calls made.\n{run}")
    return plan


def load_plan(run=DEFAULT_RUN):
    run = Path(run)
    manifest = read_json(run / "prepare_manifest.json")
    for name, expected in manifest["files"].items():
        if sha256_file(run / name) != expected:
            raise ValueError("Frozen preparation changed: " + name)
    plan = read_json(run / "plan_PRIVATE.json")
    for field in ("source_sha256", "code_sha256"):
        for name, expected in plan[field].items():
            if sha256_file(ROOT / name) != expected:
                raise ValueError("Frozen source/code changed: " + name)
    if plan != build_plan():
        raise ValueError("Frozen plan differs from canonical assembly")
    return plan


def _jobs(plan):
    return {j["review_id"]: j["request"] for j in plan["jobs"]}


def _provenance(plan):
    return {"plan_sha256": digest(plan), "study_id": plan["study_id"]}


def _attempt_cost(attempt, response, job, settings):
    reservation = upper.reserve_cost(job["request"], settings)
    if attempt.get("response_sha256"):
        envelope = read_json(response)
        raw = envelope.get("raw_response", {}) if isinstance(envelope, dict) else {}
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if (not isinstance(usage, dict)
                or any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("input_tokens", "output_tokens"))):
            return reservation
        return upper.usage_cost(usage, settings, reservation)
    return reservation


def verify(run=DEFAULT_RUN, plan=None):
    """Verify all paid-attempt provenance and results without modifying or calling APIs."""
    run = Path(run)
    current = load_plan(run)
    if plan is not None and plan != current:
        raise ValueError("Supplied plan differs from frozen plan")
    plan = current
    packet = run / "examiner_packet/packet_manifest.json"
    if packet.exists():
        for name, expected in read_json(packet)["files"].items():
            if sha256_file(packet.parent / name) != expected:
                raise ValueError("Frozen examiner packet changed: " + name)
    folder = run / "generation"
    path = folder / "run_manifest.json"
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    items = {rid: {"status": "pending", "attempts": []} for rid in jobs}
    spent, expected_paths = 0.0, set()
    if path.exists():
        journal = read_json(path)
        if (journal["fingerprint"] != digest({"jobs": _jobs(plan), "provenance": _provenance(plan)})
                or journal["provenance"] != _provenance(plan) or list(journal["items"]) != list(jobs)):
            raise ValueError("Journal inventory or provenance changed")
        items = journal["items"]
        for rid, item in items.items():
            if (item["status"] not in {"pending", "in_flight", "api_error", "invalid_response", "complete"}
                    or len(item["attempts"]) > 3 or bool(item["attempts"]) == (item["status"] == "pending")):
                raise ValueError("Invalid journal state: " + rid)
            for n, attempt in enumerate(item["attempts"], 1):
                request, response = runtime.attempt_paths(folder, rid, n)
                expected_paths.add(request)
                if sha256_file(request) != attempt["request_sha256"] or read_json(request) != jobs[rid]["request"]:
                    raise ValueError(f"Saved request changed: {rid}/{n}")
                execution = attempt.get("execution", {})
                if (execution.get("plan_sha256") != digest(plan)
                        or execution.get("batch") != jobs[rid]["batch_id"]
                        or type(execution.get("workers")) is not int or not 1 <= execution["workers"] <= 3
                        or not isinstance(execution.get("request_interval_seconds"), (int, float))
                        or isinstance(execution.get("request_interval_seconds"), bool)
                        or not math.isfinite(execution["request_interval_seconds"])
                        or execution["request_interval_seconds"] < 0
                        or execution.get("mode") != "bounded_parallel"
                        or not execution.get("session_started_at_utc")):
                    raise ValueError("Invalid execution metadata: " + rid)
                if attempt.get("response_sha256"):
                    if sha256_file(response) != attempt["response_sha256"]:
                        raise ValueError(f"Saved response changed: {rid}/{n}")
                    expected_paths.add(response)
                elif response.exists() and item["status"] == "in_flight" and n == len(item["attempts"]):
                    expected_paths.add(response)
                spent += _attempt_cost(attempt, response, jobs[rid], plan["providers"]["gpt"])
            if item["status"] == "complete":
                result = folder / "results" / f"{rid}.json"
                if sha256_file(result) != item["result_sha256"]:
                    raise ValueError("Saved result changed: " + rid)
                _, response = runtime.attempt_paths(folder, rid, len(item["attempts"]))
                if read_json(result) != routing._normalize(jobs[rid], read_json(response), plan["providers"]["gpt"]):
                    raise ValueError("Saved result differs from raw response: " + rid)
    if set((folder / "attempts").glob("*.json")) != expected_paths:
        raise ValueError("Unregistered/missing attempt files; inspect before another paid call")
    complete = sum(i["status"] == "complete" for i in items.values())
    return {"completed": complete, "planned": 12, "remaining": 12 - complete,
            "attempts": sum(len(i["attempts"]) for i in items.values()), "estimated_spend_usd": round(spent, 8),
            "statuses": dict(Counter(i["status"] for i in items.values())),
            "unresolved_ids": [rid for rid, i in items.items() if i["status"] not in {"pending", "complete"}],
            "batches": {b: {"ids": ids, "completed": sum(items[rid]["status"] == "complete" for rid in ids),
                             "statuses": dict(Counter(items[rid]["status"] for rid in ids))}
                        for b, ids in plan["batches"].items()}}


@contextmanager
def stop_on_interrupt(stop):
    state = {"interrupted": False}
    installed = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGINT) if installed else None
    if installed:
        def handler(signum, frame):
            state["interrupted"] = True
            stop.set()
            print("Stopping new requests; waiting for running responses to be saved...", flush=True)
        signal.signal(signal.SIGINT, handler)
    try:
        yield state
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous)


def invoke_and_save(client, request, response_path, stop):
    try:
        response = client.responses.create(**request)
        raw = response.model_dump(mode="json")
        # Save the provider response first, even if local detail extraction fails.
        envelope = {"details": {}, "raw_response": raw}
        atomic_write_json(response_path, envelope)
        try:
            envelope["details"] = upper.response_details(response)
        except (AttributeError, ValueError, TypeError, KeyError):
            stop.set()
        else:
            atomic_write_json(response_path, envelope)
        if not isinstance(raw, dict) or raw.get("status") != "completed":
            stop.set()
        return envelope
    except BaseException:
        stop.set()
        raise


def generate(run=DEFAULT_RUN, plan=None, *, workers=3, limit=None, retries=None,
             budget_usd=None, request_interval=2.0):
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("--workers must be an integer from 1 to 3")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("--limit must be a positive integer")
    if (isinstance(request_interval, bool) or not isinstance(request_interval, (int, float))
            or not math.isfinite(request_interval) or request_interval < 0):
        raise ValueError("--request-interval must be finite and non-negative")
    retries = [] if retries is None else list(retries)
    run = Path(run)
    with exclusive_run_lock(run / "operation.json"):
        # Check preparation before creating generation/ so a mistaken early invocation is reversible.
        current = load_plan(run)
        if plan is not None and plan != current:
            raise ValueError("Supplied plan differs from frozen plan")
        with exclusive_run_lock(run / "generation/run_manifest.json"):
            return _generate_locked(run, current, workers=workers, limit=limit, retries=retries,
                                    budget_usd=budget_usd, request_interval=float(request_interval))


def _generate_locked(run, plan, *, workers, limit, retries, budget_usd, request_interval):
    summary = verify(run, plan)
    budget = plan["settings"]["default_estimated_budget_usd"] if budget_usd is None else budget_usd
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("--budget-usd must be finite and positive")
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    if len(retries) != len(set(retries)) or any(rid not in jobs for rid in retries):
        raise ValueError("Retry IDs must be unique valid LP001-LP012 IDs")
    folder = run / "generation"
    path = folder / "run_manifest.json"
    journal = read_json(path) if path.exists() else {
        "fingerprint": digest({"jobs": _jobs(plan), "provenance": _provenance(plan)}),
        "provenance": _provenance(plan), "created_at": runtime.utc_now(),
        "items": {rid: {"status": "pending", "attempts": []} for rid in jobs}}
    items = journal["items"]
    def normalize(rid, response):
        return routing._normalize(jobs[rid], response, plan["providers"]["gpt"])
    for rid, item in items.items():
        if item["status"] == "in_flight":
            _, response = runtime.attempt_paths(folder, rid, len(item["attempts"]))
            if response.exists():
                runtime.save_result(path, journal, rid, response, normalize)
    blocked = {rid for rid, i in items.items() if i["status"] not in {"pending", "complete"}}
    if set(retries) != blocked:
        raise ValueError(f"Unresolved attempts: {sorted(blocked)}. Inspect logs and acknowledge each with --ack-retry ID.")
    pending = [rid for rid, i in items.items() if i["status"] != "complete"]
    if not pending:
        print("12/12 complete; no API call needed")
        return verify(run, plan)
    for rid in pending:
        n = len(items[rid]["attempts"]) + 1
        if n > 3:
            raise ValueError(f"{rid}: three technical attempts already recorded")
        if any(p.exists() for p in runtime.attempt_paths(folder, rid, n)):
            raise ValueError("Unregistered attempt file: " + rid)
    if path.exists():
        summary = verify(run, plan)
    spent = summary["estimated_spend_usd"]
    minimum = min(upper.reserve_cost(jobs[rid]["request"], plan["providers"]["gpt"]) for rid in pending)
    if spent + minimum > budget:
        raise ValueError(f"Estimated-budget guard stopped before calls; accounted ${spent:.4f}.")
    load_project_environment()
    key_env = plan["providers"]["gpt"]["api_key_env"]
    if not os.getenv(key_env, "").strip():
        raise ValueError("Missing API key environment variable: " + key_env)
    client = upper.client_for("gpt", plan["providers"]["gpt"])
    queues = {b: deque([rid for rid in ids if rid in retries] +
                       [rid for rid in ids if rid in pending and rid not in retries]) for b, ids in plan["batches"].items()}
    batch_order = deque(queues)
    active, busy, failures = {}, set(), []
    stop = threading.Event()
    calls, next_launch = 0, 0.0
    session = runtime.utc_now()
    budget_stopped = False
    atomic_write_json(path, journal)

    def consume(future):
        nonlocal spent
        rid, batch, response_path, reservation = active.pop(future)
        busy.remove(batch)
        item = items[rid]
        try:
            future.result()
        except BaseException as exc:
            item["status"] = "api_error"
            item["attempts"][-1].update(error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
            atomic_write_json(path, journal)
            failures.append(f"{rid}: {type(exc).__name__}")
            stop.set()
            return
        try:
            runtime.save_result(path, journal, rid, response_path, normalize)
            actual = _attempt_cost(item["attempts"][-1], response_path, jobs[rid], plan["providers"]["gpt"])
            spent += actual - reservation
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failures.append(f"{rid}: local processing {type(exc).__name__}")
            stop.set()
            return
        if item["status"] != "complete":
            failures.append(f"{rid}: invalid response")
            stop.set()
        print(f"{batch}: {rid} {item['status']}; total {sum(i['status'] == 'complete' for i in items.values())}/12", flush=True)

    with stop_on_interrupt(stop) as interruption:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="low-band") as pool:
            while active or (not stop.is_set() and any(queues.values()) and (limit is None or calls < limit)):
                try:
                    for future in [f for f in active if f.done()]:
                        consume(future)
                    chosen = None
                    if not stop.is_set() and len(active) < workers and (limit is None or calls < limit) and time.monotonic() >= next_launch:
                        retry_waiting = any(rid in retries for q in queues.values() for rid in q)
                        for _ in range(len(batch_order)):
                            batch = batch_order[0]
                            batch_order.rotate(-1)
                            if queues[batch] and batch not in busy and (not retry_waiting or queues[batch][0] in retries):
                                chosen = batch
                                break
                    if chosen is not None:
                        rid = queues[chosen][0]
                        reservation = upper.reserve_cost(jobs[rid]["request"], plan["providers"]["gpt"])
                        # Historical ambiguous calls and current in-flight reservations are included in spent.
                        if spent + reservation > budget:
                            if active:
                                wait(active, timeout=0.2, return_when=FIRST_COMPLETED)
                                continue
                            budget_stopped = True
                            stop.set()
                            continue
                        queues[chosen].popleft()
                        item = items[rid]
                        n = len(item["attempts"]) + 1
                        request_path, response_path = runtime.attempt_paths(folder, rid, n)
                        atomic_write_json(request_path, jobs[rid]["request"])
                        item["attempts"].append({"at": runtime.utc_now(), "request_sha256": sha256_file(request_path),
                            "retry_acknowledged": rid in retries,
                            "execution": {"mode": "bounded_parallel", "batch": chosen, "workers": workers,
                                          "request_interval_seconds": request_interval, "plan_sha256": digest(plan),
                                          "session_started_at_utc": session}})
                        item["status"] = "in_flight"
                        atomic_write_json(path, journal)
                        spent += reservation
                        print(f"{chosen}: {rid}, attempt {n}; workers={workers}", flush=True)
                        future = pool.submit(invoke_and_save, client, jobs[rid]["request"], response_path, stop)
                        active[future] = (rid, chosen, response_path, reservation)
                        busy.add(chosen)
                        calls += 1
                        next_launch = time.monotonic() + request_interval
                        continue
                    if active:
                        wait(active, timeout=0.2, return_when=FIRST_COMPLETED)
                    elif not stop.is_set() and any(queues.values()) and (limit is None or calls < limit):
                        stop.wait(min(0.2, max(0.001, next_launch - time.monotonic())))
                except KeyboardInterrupt:
                    interruption["interrupted"] = True
                    stop.set()
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    failures.append("Coordinator: " + type(exc).__name__)
                    stop.set()
    result = verify(run, plan)
    print(f"Verified {result['completed']}/12; {calls} new calls; estimated accounting ${result['estimated_spend_usd']:.4f} (inherited prices, not invoice).")
    if failures:
        raise RuntimeError("; ".join(failures) + "; inspect before --ack-retry")
    if interruption["interrupted"]:
        raise KeyboardInterrupt
    if budget_stopped:
        print("Budget guard paused new calls. Inspect usage before raising --budget-usd.")
    return result


def status(run=DEFAULT_RUN):
    result = verify(run)
    print(_json(result))
    return result


def prepare_examiner(run=DEFAULT_RUN, plan=None):
    run = Path(run)
    with exclusive_run_lock(run / "operation.json"):
        current = load_plan(run)
        if plan is not None and plan != current:
            raise ValueError("Supplied plan differs from frozen plan")
        plan = current
        if verify(run, plan)["completed"] != 12:
            raise ValueError("Complete all 12 responses before preparing the blinded packet")
        jobs = {j["review_id"]: j for j in plan["jobs"]}
        results = runtime.complete_results(run / "generation", jobs)
        rows = [{"review_id": rid, "prompt": jobs[rid]["question"], "essay": results[rid]["essay"]} for rid in sorted(jobs)]
        instructions = (STUDY / "EXAMINER_GUIDE_EN.md").read_text()
        lines = [instructions, "", "# Writing responses", ""]
        for row in rows:
            lines += [f"## {row['review_id']}", "", "### Question", "", row["prompt"], "", "### Essay", "", row["essay"], ""]
        blank = [{k: rid if k == "review_id" else "" for k in SCORE_FIELDS} for rid in sorted(jobs)]
        evidence_fields = ["review_id", "TR_evidence", "CC_evidence", "LR_evidence", "GRA_evidence",
                           "naturalness_evidence", "adjacent_scores", "round_b_changes", "integrity_notes"]
        metadata = {"reviewer_id": "", "review_date": "", "round_a_date": "", "round_b_date": "", "assistance": "",
                    "assisted_ids_and_roles": [], "round_a_locked_before_b": None,
                    "final_scores_locked_before_mapping": None, "unresolved_issues": ""}
        files = {"essays.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                 "Examiner_Guide_EN.md": "\n".join(lines),
                 "round_a_scores_template.csv": _csv_text(blank, SCORE_FIELDS),
                 "round_b_scores_template.csv": _csv_text(blank, SCORE_FIELDS),
                 "final_scores_template.csv": _csv_text(blank, SCORE_FIELDS),
                 "evidence_template.csv": _csv_text([{k: rid if k == "review_id" else "" for k in evidence_fields}
                                                       for rid in sorted(jobs)], evidence_fields),
                 "review_metadata_template.json": _json(metadata)}
        routing._freeze_files(run / "examiner_packet", files, "packet_manifest.json")
    print(f"Prepared complete blinded packet: {run / 'examiner_packet/Examiner_Guide_EN.md'}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--run-dir", type=Path, default=DEFAULT_RUN)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "prepare", "status", "verify", "prepare-examiner"):
        sub.add_parser(name)
    live = sub.add_parser("generate")
    live.add_argument("--live", action="store_true")
    live.add_argument("--resume", action="store_true", help="Resume is automatic; this flag is an explicit alias")
    live.add_argument("--workers", type=int, default=3)
    live.add_argument("--limit", "--max-new-calls", type=int)
    live.add_argument("--ack-retry", action="append", default=[], metavar="LP_ID")
    live.add_argument("--request-interval", type=float, default=2.0)
    live.add_argument("--budget-usd", type=float)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            plan = build_plan()
            reservation = sum(upper.reserve_cost(j["request"], plan["providers"]["gpt"]) for j in plan["jobs"])
            print(f"Checked 12 requests, three batches, exact factorial invariants. No API calls made.\nConservative first-pass reservation: ${reservation:.4f} (inherited price snapshot).")
        elif args.command == "prepare":
            prepare(args.run)
        elif args.command in ("status", "verify"):
            status(args.run)
        elif args.command == "prepare-examiner":
            prepare_examiner(args.run)
        else:
            if not args.live:
                raise ValueError("No API calls made. generate requires --live.")
            generate(args.run, workers=args.workers, limit=args.limit, retries=args.ack_retry,
                     budget_usd=args.budget_usd, request_interval=args.request_interval)
    except KeyboardInterrupt:
        print("Stopped after saving running responses; use status before continuing.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"Low-band prompt pilot stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
