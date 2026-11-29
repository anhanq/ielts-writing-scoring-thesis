#!/usr/bin/env python3
"""Score a frozen essay packet with the Gemini Batch API and the N92 rubric."""
import argparse
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import file_io as io
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import run_generator_routing_pilot as routing
from scripts.synthetic_generation import run_mass_batch_004 as source
from scripts.synthetic_generation import score_mass_n92 as n92
from scripts.synthetic_generation import score_mass_production_gemini as gemini

RUN = n92.RUN.parent / "batch_004_gemini"
IDS = tuple(f"N{i:03d}" for i in range(173, 273))
CONFIG = n92.CONFIG
BASE = "https://generativelanguage.googleapis.com/v1beta/"
CREATE = "models/" + CONFIG["model"] + ":batchGenerateContent"
TERMINAL = {"SUCCEEDED", "PARTIALLY_SUCCEEDED", "FAILED", "EXPIRED", "CANCELLED"}
NAME = re.compile(r"batches/[A-Za-z0-9_.-]+")


def checked_file(folder, manifest, name):
    path = folder / name
    if io.sha256_file(path) != manifest["files"][name]:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def packet(run, *, prepare=False, source_dir=source.RUN, ids=IDS, exported_protocol=None):
    manifest = io.read_json(n92.RUN / "packet_manifest.json")
    prompt_path = checked_file(n92.RUN, manifest, "claude_handoff/TASK2_PROTOCOL_N92.txt")
    schema_path = checked_file(n92.RUN, manifest, "neutral/gemini_schema.json")
    config_path = checked_file(n92.RUN, manifest, "gemini_config.json")
    if io.read_json(config_path) != CONFIG or CONFIG["thinking_level"] != "high":
        raise ValueError("The reference Gemini configuration differs from N92 High")
    rubric, separator, schema_text = prompt_path.read_text(encoding="utf-8").rpartition("OUTPUT SCHEMA\n")
    schema = json.loads(schema_text)
    if (not separator or schema["properties"]["review_id"]["enum"] != list(n92.IDS)
            or gemini.graders.claude_core.api_schema(schema) != io.read_json(schema_path)):
        raise ValueError("N92 prompt and response schemas differ")
    schema["properties"]["review_id"]["enum"] = list(ids)
    prompt = rubric + separator + json.dumps(schema, ensure_ascii=False, indent=2)
    api_schema = gemini.graders.claude_core.api_schema(schema)
    export = io.read_json(source_dir / "export_manifest.json")
    if exported_protocol is not None:
        frozen_protocol = checked_file(source_dir, export, exported_protocol)
        if frozen_protocol.read_text(encoding="utf-8") != prompt:
            raise ValueError("Blind export differs from the N92 rubric adapted to these IDs")
    path = checked_file(source_dir, export, "blind/scoring_inputs.jsonl")
    rows = io.read_jsonl(path)
    if ([r["review_id"] for r in rows] != list(ids)
            or any(set(r) != {"review_id", "prompt", "essay"}
                   or not all(isinstance(r[k], str) and r[k].strip() for k in ("prompt", "essay")) for r in rows)):
        raise ValueError(f"Expected {len(ids)} ordered blind rows, {ids[0]}–{ids[-1]}")
    requests = gemini.make_requests(rows, prompt, api_schema, CONFIG)
    entries = {rid: {"metadata": {"key": rid}, "request": req["body"]} for rid, req in requests.items()}
    provenance = {"model": CONFIG["model"], "thinking_level": "high", "transport": "batchGenerateContent",
                  "source_sha256": io.sha256_file(path), "n92_protocol_sha256": io.sha256_file(prompt_path),
                  "n92_schema_sha256": io.sha256_file(schema_path), "n92_config_sha256": io.sha256_file(config_path)}
    files = {"requests.jsonl": n92.lines(entries.values()), "provenance.json": routing._json(provenance)}
    if not prepare and not (run / "packet_manifest.json").exists():
        raise ValueError("Run prepare first")
    routing._freeze_files(run, files, "packet_manifest.json")
    return {r["review_id"]: r for r in rows}, entries, io.sha256_file(run / "requests.jsonl")


def encode(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def batch_payload(entries, ids, display):
    payload = {"batch": {"displayName": display, "inputConfig": {
        "requests": {"requests": [entries[rid] for rid in ids]}}}}
    if len(encode(payload)) >= 20_000_000:
        raise ValueError("Inline batch exceeds the documented 20 MB limit")
    return payload


def remote(path, key, payload=None, *, query=None):
    listing = path == "batches" and payload is None
    if not listing and (query is not None or (path != CREATE and not NAME.fullmatch(path))):
        raise ValueError("Invalid Gemini batch resource")
    url = BASE + path
    if query:
        url += "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, data=None if payload is None else encode(payload),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.build_opener(gemini.NoRedirect()).open(request, timeout=180) as response:
        return json.load(response)


def phase(operation):
    state = operation.get("metadata", {}).get("state", "")
    return state.removeprefix("BATCH_STATE_").removeprefix("JOB_STATE_") or "UNSPECIFIED"


def verify_job(operation, job, *, attach=False):
    name = operation.get("name", "")
    meta = operation.get("metadata", {})
    display = meta.get("displayName")
    model = meta.get("model")
    if (not NAME.fullmatch(name) or (job.get("name") and job["name"] != name)
            or ((attach or display is not None) and display != job["display"])
            or (model and model.removeprefix("models/") != CONFIG["model"])):
        raise ValueError("Returned batch name, display name or model does not match the submitted job")
    return name


def lookup_job(job, key, previous_jobs):
    query = {"pageSize": 10}
    tokens = set()
    names = set()
    visible_previous = set()
    known = {j["name"]: j["display"] for j in previous_jobs if j.get("name")}
    while True:
        page = remote("batches", key, query=query)
        for operation in page.get("operations", []):
            name = operation.get("name", "")
            if not NAME.fullmatch(name):
                raise ValueError("Gemini returned an invalid batch resource during lookup")
            display = operation.get("metadata", {}).get("displayName")
            if not display:
                operation = remote(name, key)
                display = operation.get("metadata", {}).get("displayName")
                if not display:
                    raise ValueError(f"No display name available for {name}; lookup is inconclusive")
            if known.get(name) == display:
                visible_previous.add(name)
            if display == job["display"]:
                names.add(verify_job(operation, job, attach=True))
        token = page.get("nextPageToken")
        if not token:
            break
        if token in tokens:
            raise ValueError("Repeated page token while listing Gemini jobs; recovery still pending")
        tokens.add(token)
        query = {"pageSize": 10, "pageToken": token}
    if len(names) != 1:
        raise ValueError(f"Found {len(names)} jobs named {job['display']}; "
                         f"{len(visible_previous)}/{len(known)} previous jobs visible. "
                         "No job attached or submitted.")
    return names.pop()


def read_results(operation, job, rows):
    """Use echoed keys when available, otherwise the documented inline request order."""
    verify_job(operation, job)
    ids = job["ids"]
    result = operation.get("response", {})
    output = result.get("inlinedResponses")
    if output is None:
        # The Gemini SDK reads metadata.output; REST operations can also expose response.
        output = operation.get("metadata", {}).get("output", {}).get("inlinedResponses")
    if isinstance(output, dict):
        output = output.get("inlinedResponses", [])
    if output is None and (operation.get("error") or phase(operation) in {"FAILED", "EXPIRED", "CANCELLED"}):
        reason = operation.get("error", {}).get("message", phase(operation))
        return {}, dict.fromkeys(ids, reason)
    if not isinstance(output, list):
        raise ValueError("Terminal response has no inline results; inspect the archived operation")
    if not all(isinstance(item, dict) for item in output):
        raise ValueError("Invalid inline result")
    keys = [item.get("metadata", {}).get("key") for item in output]
    if output and all(isinstance(k, str) for k in keys):
        if len(set(keys)) != len(keys) or not set(keys) <= set(ids):
            raise ValueError("Duplicate or unexpected batch result key")
    elif len(output) == len(ids) and all(k is None for k in keys):
        keys = ids
    else:
        raise ValueError("Cannot identify incomplete or partially keyed results")
    accepted, errors = {}, {rid: "Missing keyed result" for rid in ids if rid not in keys}
    for rid, item in zip(keys, output):
        if "error" in item:
            errors[rid] = json.dumps(item["error"], ensure_ascii=False)
            continue
        try:
            label = gemini.normalize(rows[rid], {"http_status": 200, "raw_response": item.get("response")}, CONFIG)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors[rid] = str(exc)
            continue
        accepted[rid] = {**label, "transport": "gemini_batch_api", "batch_name": job["name"]}
    return accepted, errors


def snapshot(run, rows, jobs):
    labels, errors = {}, {}
    for number, job in enumerate(jobs, 1):
        if job.get("terminal_sha256"):
            path = run / "history" / f"{number:02d}.result.json"
            if io.sha256_file(path) != job["terminal_sha256"]:
                raise ValueError("Archived terminal job changed: " + str(path))
            completed, problems = read_results(io.read_json(path), job, rows)
            if labels.keys() & completed.keys():
                raise ValueError("Two accepted results for the same essay")
            labels.update(completed)
            errors.update(problems)
            for rid in completed:
                errors.pop(rid, None)
    return labels, errors


def export(run, rows, jobs):
    labels, errors = snapshot(run, rows, jobs)
    summary = {"valid": len(labels), "expected": len(rows), "complete": len(labels) == len(rows),
               "unscored_ids": [rid for rid in rows if rid not in labels], "validation_errors": errors,
               "model_versions": sorted({r["model_version"] for r in labels.values()})}
    io.atomic_write_text(run / "exports/gemini_labels.jsonl", n92.lines(labels[r] for r in rows if r in labels))
    io.atomic_write_json(run / "exports/summary.json", summary)
    print(f"Validated {len(labels)}/{len(rows)} labels. See {run / 'exports/summary.json'}")
    if len(summary["model_versions"]) > 1:
        print("Different provider model versions were returned; see summary before pooling ratings.")
    if not summary["complete"]:
        raise ValueError("Incomplete scores: inspect exports/summary.json before submit --live --retry-failed")


def run_once(action, run=RUN, *, key=None, name=None, retry=False, confirm_absent=False, lookup=False,
             packet_loader=packet, display_prefix="ielts-b004"):
    history = run / "batch_history.json"
    with exclusive_run_lock(history):
        rows, entries, digest = packet_loader(run, prepare=action == "prepare")
        if action == "prepare":
            size = len(encode(batch_payload(entries, list(rows), f"{display_prefix}-{digest[:16]}-01")))
            print(f"Prepared {len(rows)} blind requests, {size:,} bytes, {CONFIG['model']}, HIGH.")
            return True
        record = io.read_json(history) if history.exists() else {"requests_sha256": digest, "jobs": []}
        if record["requests_sha256"] != digest:
            raise ValueError("Submission history belongs to a different packet")
        jobs = record["jobs"]
        job = jobs[-1] if jobs else None
        labels, errors = snapshot(run, rows, jobs)
        active = job and not (job.get("terminal_sha256") or job.get("submission_closed"))
        if action == "status":
            state = job.get("state") if job else "not submitted"
            print(f"{len(rows)} prepared; {len(jobs)} submission attempts; {len(labels)} valid; last state: {state}.")
            if active:
                print(job.get("name") or f"Unconfirmed submission. Match display name {job['display']}.")
            if errors:
                print("Unresolved IDs:", ", ".join(errors))
            return True
        if action == "submit":
            if active:
                raise ValueError("Submission already active: use collect or recover. No second job created")
            if len(labels) == len(rows):
                raise ValueError("All scores already present")
            if bool(jobs) != retry:
                raise ValueError("Use submit for the first job; use submit --retry-failed for a subsequent job")
            ids = [rid for rid in rows if rid not in labels]
            display = f"{display_prefix}-{digest[:16]}-{len(jobs)+1:02d}"
            payload = batch_payload(entries, ids, display)
            key = key or gemini.api_key()
            job = {"display": display, "ids": ids, "state": "submission_unconfirmed",
                   "started_at": gemini.graders.claude_core.utc_now(), "body_sha256": gemini.stable_hash(payload)}
            jobs.append(job)
            io.atomic_write_json(history, record)  # POST is not idempotent, even after a local timeout.
            try:
                operation = remote(CREATE, key, payload)
            except urllib.error.HTTPError as exc:
                if exc.code in {400, 401, 403, 404, 413, 429}:
                    job.update(submission_closed=True, state=f"HTTP {exc.code}: rejected",
                               provider_error=exc.read(8192).decode("utf-8", "replace"))
                    io.atomic_write_json(history, record)
                    raise ValueError(f"Submission rejected (HTTP {exc.code}); see {history}") from None
                raise
            io.atomic_write_json(run / "history" / f"{len(jobs):02d}.created.json", operation)
            job["name"] = verify_job(operation, job)
            job["state"] = phase(operation)
            io.atomic_write_json(history, record)
            print(f"Submitted {len(ids)} essays as {job['name']}. Run collect --live --wait.")
            return True
        if action == "recover":
            if not active or job.get("name"):
                raise ValueError("Recovery applies only to an unconfirmed submission")
            if confirm_absent:
                job.update(submission_closed=True, state="confirmed absent by operator")
            else:
                key = key or gemini.api_key()
                if lookup:
                    name = lookup_job(job, key, jobs[:-1])
                if not isinstance(name, str) or not NAME.fullmatch(name):
                    raise ValueError("Expected batches/<provider-job-id>")
                operation = remote(name, key)
                job["name"] = verify_job(operation, job, attach=True)
                job["state"] = phase(operation)
            io.atomic_write_json(history, record)
            print(job.get("name", job["state"]))
            return True
        if not job:
            raise ValueError("No job submitted")
        if not active:
            export(run, rows, jobs)
            return True
        if not job.get("name"):
            raise ValueError(f"Unconfirmed submission: run recover --lookup --live for {job['display']}")
        raw_path = run / "history" / f"{len(jobs):02d}.result.json"
        if raw_path.exists():  # A previous collect may have stopped just before the journal update.
            operation = io.read_json(raw_path)
        else:
            operation = remote(job["name"], key or gemini.api_key())
        verify_job(operation, job)
        job["state"] = phase(operation)
        if operation.get("done") or operation.get("error") or job["state"] in TERMINAL:
            io.atomic_write_json(raw_path, operation)
            job["terminal_sha256"] = io.sha256_file(raw_path)
            io.atomic_write_json(history, record)
            export(run, rows, jobs)
            return True
        io.atomic_write_json(history, record)
        print(f"{job['name']}: {job['state']}", flush=True)
        return False


def main(*, run=RUN, packet_loader=packet, display_prefix="ielts-b004", description=__doc__, argv=None, prog=None):
    cli = argparse.ArgumentParser(description=description, prog=prog)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("prepare", "status"):
        sub.add_parser(action)
    send = sub.add_parser("submit")
    send.add_argument("--live", required=True, action="store_true")
    send.add_argument("--retry-failed", action="store_true")
    collect = sub.add_parser("collect")
    collect.add_argument("--live", required=True, action="store_true")
    collect.add_argument("--wait", action="store_true", help="Poll the saved job once per minute")
    fix = sub.add_parser("recover")
    group = fix.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", metavar="batches/ID")
    group.add_argument("--lookup", action="store_true", help="Find the unique exact display name via read-only API calls")
    group.add_argument("--confirm-not-created", action="store_true")
    fix.add_argument("--live", action="store_true", help="Required when retrieving a job by name")
    args = cli.parse_args(argv)
    if args.action == "recover" and (args.name or args.lookup) and not args.live:
        cli.error("Remote recovery requires --live")
    try:
        while not run_once(args.action, run, packet_loader=packet_loader, display_prefix=display_prefix,
                           name=getattr(args, "name", None),
                           lookup=getattr(args, "lookup", False),
                           retry=getattr(args, "retry_failed", False),
                           confirm_absent=getattr(args, "confirm_not_created", False)):
            if not getattr(args, "wait", False):
                break
            time.sleep(60)
    except (OSError, RuntimeError, ValueError) as exc:
        cli.exit(1, f"Gemini batch scoring stopped: {exc}\n")


if __name__ == "__main__":
    main()
