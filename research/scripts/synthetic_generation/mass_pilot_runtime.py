"""Resumable request journal for the paired mass-generation pilot."""
from pathlib import Path

from scripts.shared.file_io import atomic_write_json, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation.compare_three_graders import stable_hash
from scripts.synthetic_generation.generate_upper_band_model_comparison import utc_now


def run_stage(folder, jobs, provenance, invoke, normalize, *, limit=None, retry=None):
    manifest_path = folder / "run_manifest.json"
    fingerprint = stable_hash({"jobs": jobs, "provenance": provenance})
    with exclusive_run_lock(manifest_path):
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest["fingerprint"] != fingerprint:
                raise ValueError(f"Frozen inputs or code changed for {folder.name}")
        else:
            manifest = {
                "fingerprint": fingerprint, "provenance": provenance, "created_at": utc_now(),
                "items": {rid: {"status": "pending", "attempts": []} for rid in jobs},
            }
            atomic_write_json(manifest_path, manifest)
        items = manifest["items"]
        if list(items) != list(jobs):
            raise ValueError("Saved request inventory changed")

        for rid, item in items.items():
            for number, attempt in enumerate(item["attempts"], 1):
                request_path, response_path = attempt_paths(folder, rid, number)
                if read_json(request_path) != jobs[rid] or sha256_file(request_path) != attempt["request_sha256"]:
                    raise ValueError(f"Saved request mismatch: {rid}/{number}")
                if attempt.get("response_sha256") and sha256_file(response_path) != attempt["response_sha256"]:
                    raise ValueError(f"Saved response mismatch: {rid}/{number}")
            if item["status"] == "in_flight":
                _, response_path = attempt_paths(folder, rid, len(item["attempts"]))
                if response_path.exists():
                    save_result(manifest_path, manifest, rid, response_path, normalize)
        blocked = [rid for rid, item in items.items() if item["status"] not in {"pending", "complete"}]
        if (retry and retry not in blocked) or any(rid != retry for rid in blocked):
            raise ValueError(f"Unresolved attempts: {blocked}. Inspect logs and use --ack-retry ID if needed.")

        calls = 0
        order = ([retry] if retry else []) + [rid for rid in jobs if rid != retry]
        for rid in order:
            item = items[rid]
            if item["status"] == "complete":
                continue
            if limit is not None and calls >= limit:
                break
            number = len(item["attempts"]) + 1
            if number > 3:
                raise ValueError(f"{rid}: three technical attempts already recorded")
            request_path, response_path = attempt_paths(folder, rid, number)
            if request_path.exists() or response_path.exists():
                raise ValueError(f"Unregistered attempt file for {rid}/{number}")
            atomic_write_json(request_path, jobs[rid])
            item["attempts"].append({"at": utc_now(), "request_sha256": sha256_file(request_path),
                                     "retry_acknowledged": retry == rid})
            item["status"] = "in_flight"
            atomic_write_json(manifest_path, manifest)
            calls += 1
            print(f"{folder.name}: {rid}, attempt {number}", flush=True)
            try:
                response = invoke(jobs[rid])
            except Exception as exc:
                item["status"] = "api_error"
                item["attempts"][-1]["error_type"] = type(exc).__name__
                item["attempts"][-1]["http_status"] = getattr(exc, "status_code", None)
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{rid}: {type(exc).__name__}; inspect before --ack-retry") from None
            atomic_write_json(response_path, response)
            save_result(manifest_path, manifest, rid, response_path, normalize)
            if item["status"] != "complete":
                raise RuntimeError(f"{rid}: invalid response; inspect before --ack-retry")
        print(f"{folder.name}: {sum(x['status'] == 'complete' for x in items.values())}/{len(jobs)} complete")


def attempt_paths(folder: Path, rid: str, number: int) -> tuple[Path, Path]:
    base = folder / "attempts" / f"{rid}_{number:02d}"
    return base.with_suffix(".request.json"), base.with_suffix(".response.json")


def save_result(path, manifest, rid, response_path, normalize):
    item = manifest["items"][rid]
    attempt = item["attempts"][-1]
    attempt["response_sha256"] = sha256_file(response_path)
    try:
        value = normalize(rid, read_json(response_path))
    except (ValueError, TypeError, KeyError) as exc:
        attempt["validation_error"] = str(exc)
        item["status"] = "invalid_response"
    else:
        atomic_write_json(path.parent / "results" / f"{rid}.json", value)
        item.update(status="complete", result_sha256=sha256_file(path.parent / "results" / f"{rid}.json"))
    atomic_write_json(path, manifest)


def complete_results(folder, ids):
    items = read_json(folder / "run_manifest.json")["items"]
    if set(items) != set(ids) or any(x["status"] != "complete" for x in items.values()):
        raise ValueError(f"Complete every planned item in {folder.name} first")
    results = {}
    for rid in ids:
        path = folder / "results" / f"{rid}.json"
        if sha256_file(path) != items[rid]["result_sha256"]:
            raise ValueError(f"Result checksum changed for {rid}")
        results[rid] = read_json(path)
    return results
