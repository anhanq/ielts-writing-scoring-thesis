"""Blinded review and auditable candidate-label export for production batches.

This module makes no provider calls. Passing the operational batch gates does
not make a final training split: public-data and held-out eligibility checks
remain separate from the candidate files written here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import csv
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import statistics

from scripts.shared.file_io import atomic_write_json, atomic_write_text, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import mass_pilot_review as pilot
from scripts.synthetic_generation.compare_three_graders import CRITERIA, half_band, stable_hash

DEFAULT_POLICY = {
    "primary_scorer": "grok",
    "scorers": ["grok", "jev", "claude"],
    "routing": {
        "target_lower_max": 4.5, "target_upper_min": 8.0,
        "score_lower_exclusive": 5.0, "score_upper_min": 8.0,
        "criterion_gap_min": 1.0, "mean_gap_exclusive": 0.5, "random_fraction": 0.2,
    },
    "gates": {
        "retention_min": 0.7, "random_exclusion_max": 0.1,
        "grok_middle_component_mae_max": 0.5, "grok_middle_mean_mae_max": 0.5,
    },
}
TOLERANCE = 1e-9


def policy_for(plan):
    """Reject silent changes to this version's predeclared routing policy."""
    configured = plan.get("protocol", {})
    for key, value in DEFAULT_POLICY.items():
        if key in configured and configured[key] != value:
            raise ValueError(f"Unsupported production protocol change: {key}; version the policy first")
    return json.loads(json.dumps(DEFAULT_POLICY))


def _csv_text(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _freeze(folder, name, snapshot, files):
    """Freeze a deterministic package; verify existing files instead of replacing them."""
    folder = Path(folder)
    snapshot = {**snapshot, "files_sha256": {
        relative: hashlib.sha256(text.encode("utf-8")).hexdigest() for relative, text in files.items()
    }}
    manifest = folder / name
    with exclusive_run_lock(manifest):
        if manifest.exists() and read_json(manifest) != snapshot:
            raise ValueError(f"A different package is already frozen: {manifest}")
        for relative, text in files.items():
            path = folder / relative
            if path.exists() and sha256_file(path) != snapshot["files_sha256"][relative]:
                raise ValueError(f"Frozen package file changed: {path}")
            if not path.exists():
                atomic_write_text(path, text)
        if not manifest.exists():
            atomic_write_json(manifest, snapshot)
    return snapshot


def _validate_rows(rows):
    if not isinstance(rows, dict) or not rows:
        raise ValueError("A nonempty neutral essay mapping is required")
    for rid, row in rows.items():
        if (set(row) != {"review_id", "prompt", "essay"} or row["review_id"] != rid
                or any(not isinstance(row[k], str) or not row[k].strip() for k in row)):
            raise ValueError(f"Invalid neutral essay: {rid}")


def _score_metadata(label):
    rating = label.get("rating", {})
    category = label.get("naturalness", rating.get("naturalness", {}).get("category"))
    flag = label.get("needs_adjudication", rating.get("needs_adjudication"))
    if category not in pilot.NATURALNESS or type(flag) is not bool:
        raise ValueError(f"Missing or invalid model naturalness/adjudication: {label.get('review_id')}")
    return category, flag


def validate_inputs(plan, rows, labels):
    _validate_rows(rows)
    policy = policy_for(plan)
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    if len(jobs) != len(plan["jobs"]) or set(jobs) != set(rows):
        raise ValueError("Plan and neutral essay inventories differ")
    if set(labels) != set(policy["scorers"]):
        raise ValueError("Complete Grok, Jev and Claude labels are required")
    for scorer in policy["scorers"]:
        if set(labels[scorer]) != set(rows):
            raise ValueError(f"Incomplete or unexpected {scorer} label inventory")
        for rid, label in labels[scorer].items():
            scores = label.get("scores", {})
            if (label.get("review_id") != rid or label.get("scorer") != scorer
                    or label.get("input_sha256") != stable_hash(rows[rid])
                    or set(scores) != set(CRITERIA)
                    or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 9
                           for v in scores.values())
                    or type(label.get("task2_mean_raw")) not in (float, int)
                    or not math.isclose(label["task2_mean_raw"], statistics.mean(scores.values()),
                                        abs_tol=TOLERANCE)):
                raise ValueError(f"Invalid or mismatched score: {scorer}/{rid}")
            if scorer != "jev":
                if any(not math.isclose(v * 2, round(v * 2), abs_tol=TOLERANCE) for v in scores.values()):
                    raise ValueError(f"Expected half-band criteria: {scorer}/{rid}")
                _score_metadata(label)
    for rid, job in jobs.items():
        if job["arm"] not in {"B", "C"} or job["question"] != rows[rid]["prompt"]:
            raise ValueError(f"Plan arm or question mismatch: {rid}")
    return jobs, policy


def write_screen(run, rows):
    _validate_rows(rows)
    folder = Path(run) / "screen_BLIND"
    instructions = (
        "Read each question and unchanged essay without model scores, generation targets or group assignments. "
        "Use Natural, Fairly natural, Slightly forced, or Clearly forced. Keep language proficiency separate "
        "from naturalness: credible learner errors do not themselves make a response artificial. Check voice "
        "consistency, error plausibility, inserted phrases, repetition, prompt copying and text integrity. "
        "Choose pass for a usable Natural/Fairly natural response, review for a case requiring closer judgment, "
        "or exclude for clearly unusable material. Record exact evidence for review/exclude. Short writing or a "
        "missing conclusion is not an automatic exclusion; review completeness and assess quality separately. "
        "Fill a copy of screen_template.csv. This is a quick screen, not a four-criterion scoring round."
    )
    _freeze(folder, "screen_manifest.json", {"neutral_sha256": stable_hash(rows)}, {
        "Screen_EN.md": pilot.packet("Naturalness screen · production batch", instructions, sorted(rows), rows),
        "screen_template.csv": _csv_text(({"review_id": rid} for rid in sorted(rows)), pilot.SCREEN_FIELDS),
    })
    print(f"Blind screen packet: {folder}")
    return folder


def _external_integrity(run, rows):
    path = Path(run) / "integrity_PRIVATE.json"
    if not path.exists():
        return {}, None
    value = read_json(path)
    if value.get("neutral_sha256") != stable_hash(rows):
        raise ValueError("Historical integrity checks belong to different essays")
    flags = value.get("flags", {})
    if (not isinstance(flags, dict) or not set(flags) <= set(rows)
            or any(not isinstance(v, list) or any(not isinstance(x, str) or not x for x in v)
                   for v in flags.values())):
        raise ValueError("Invalid historical integrity flags")
    return flags, sha256_file(path)


def select_audit(plan, rows, labels, screen, extra_flags=None):
    jobs, policy = validate_inputs(plan, rows, labels)
    if set(screen) != set(rows):
        raise ValueError("Screen inventory differs from the essays")
    rules = policy["routing"]
    flags, strata, decisions = pilot.textual_flags(rows), defaultdict(list), {}
    for rid in sorted(rows):
        reasons = list(flags[rid]) + list((extra_flags or {}).get(rid, []))
        target = jobs[rid]["target_band"]
        if target <= rules["target_lower_max"] or target >= rules["target_upper_min"]:
            reasons.append("requested_target_boundary")
        for scorer in policy["scorers"]:
            label = labels[scorer][rid]
            mean = label["task2_mean_raw"]
            if mean < rules["score_lower_exclusive"] or mean >= rules["score_upper_min"]:
                reasons.append(f"{scorer}_observed_boundary")
            if scorer != "jev":
                category, flag = _score_metadata(label)
                if flag:
                    reasons.append(f"{scorer}_adjudication")
                if category not in pilot.PLAUSIBLE:
                    reasons.append(f"{scorer}_naturalness")
        for left, right in combinations(policy["scorers"], 2):
            a, b = labels[left][rid], labels[right][rid]
            if any(abs(a["scores"][c] - b["scores"][c]) >= rules["criterion_gap_min"] - TOLERANCE
                   for c in CRITERIA):
                reasons.append(f"{left}_{right}_criterion_gap_at_least_1")
            if abs(a["task2_mean_raw"] - b["task2_mean_raw"]) > rules["mean_gap_exclusive"] + TOLERANCE:
                reasons.append(f"{left}_{right}_mean_gap_above_half")
        if screen[rid]["decision"] != "pass":
            reasons.append("human_screen_flag")
        reasons = sorted(set(reasons))
        decisions[rid] = {"reasons": reasons, "route": "required" if reasons else "unflagged"}
        if not reasons:
            mean = labels["grok"][rid]["task2_mean_raw"]
            band = "[5,6)" if mean < 6 else "[6,7)" if mean < 7 else "[7,8)"
            strata[(jobs[rid]["arm"], band)].append(rid)
    for group, ids in sorted(strata.items()):
        n = math.ceil(len(ids) * rules["random_fraction"])
        ranked = sorted(ids, key=lambda rid: stable_hash([plan["seed"], "production_audit", group, rid]))
        for rid in ranked[:n]:
            decisions[rid].update(route="random", sampling_probability=n / len(ids), stratum=list(group))
    return decisions


def write_audit(run, plan, rows, labels, screen_path):
    run = Path(run)
    screen_manifest = read_json(run / "screen_BLIND/screen_manifest.json")
    if screen_manifest["neutral_sha256"] != stable_hash(rows):
        raise ValueError("Screen packet is for different essays")
    for name, checksum in screen_manifest["files_sha256"].items():
        if sha256_file(run / "screen_BLIND" / name) != checksum:
            raise ValueError(f"Screen packet changed: {name}")
    screen = pilot.read_review(screen_path, rows)
    external, external_hash = _external_integrity(run, rows)
    decisions = select_audit(plan, rows, labels, screen, external)
    ids = sorted(rid for rid, info in decisions.items() if info["route"] != "unflagged")
    snapshot = {
        "neutral_sha256": stable_hash(rows), "labels_sha256": stable_hash(labels),
        "plan_sha256": stable_hash(plan), "screen": screen, "screen_source_sha256": sha256_file(screen_path),
        "protocol": policy_for(plan), "external_integrity_sha256": external_hash,
        "external_integrity_flags": external, "decisions": decisions,
    }
    instructions = (
        "Score TR, CC, LR and GRA independently against the official IELTS Writing Task 2 descriptors. "
        "Half-band criterion estimates are permitted by this research protocol. Read the complete question "
        "and essay; support each judgment with exact excerpts and distinguish confirmed errors from acceptable "
        "variants and style preferences. Assess naturalness separately. Accept a credible usable response or "
        "exclude an unusable one, giving specific reasons. A short response is not automatically corrupted, "
        "and word count does not imply an invented fixed IELTS deduction. Record each criterion's main score "
        "in examiner_template.csv and keep alternative scores and full evidence separately. Lock all scores "
        "before seeing generation groups/targets, routing reasons or any model scores. Record reviewer, date, "
        "tools consulted and their roles. An earlier screen exclusion is retained in the record; conflicting "
        "acceptance requires explicit resolution outside this frozen batch rather than an automatic override."
    )
    _freeze(run, "routing_PRIVATE.json", snapshot, {
        "examiner_BLIND/Examiner_Review_EN.md": pilot.packet("Examiner review · production batch", instructions, ids, rows),
        "examiner_BLIND/examiner_template.csv": _csv_text(({"review_id": rid} for rid in ids), pilot.EXAMINER_FIELDS),
    })
    print(f"Examiner packet: {len(ids)} essays; routing and targets remain private")
    return run / "examiner_BLIND"


def _review_metadata(value):
    required = ("reviewer", "review_date", "assistance")
    if (not isinstance(value, dict) or any(not isinstance(value.get(k), str) or not value[k].strip()
                                         for k in required)
            or value.get("locked_before_seeing_mapping_and_model_scores") is not True):
        raise ValueError("Supply reviewer, ISO review date, assistance ('none' if unused), and blind-lock confirmation")
    if date.fromisoformat(value["review_date"]).isoformat() != value["review_date"]:
        raise ValueError("Use YYYY-MM-DD for the review date")
    return value


def _metrics(records, scorer):
    human = [r for r in records if r["human_scores"] is not None]
    if not human:
        return {"n": 0, "mean_mae": None, "mean_bias": None, "component_mae": None,
                "criterion_mae": {}, "criterion_bias": {}}
    differences = [r["automated_scores"][scorer]["task2_mean_raw"] - statistics.mean(r["human_scores"].values())
                   for r in human]
    errors = {c: [abs(r["automated_scores"][scorer]["scores"][c] - r["human_scores"][c]) for r in human]
              for c in CRITERIA}
    return {"n": len(human), "mean_mae": statistics.mean(map(abs, differences)),
            "mean_bias": statistics.mean(differences),
            "component_mae": statistics.mean(e for es in errors.values() for e in es),
            "criterion_mae": {c: statistics.mean(v) for c, v in errors.items()},
            "criterion_bias": {c: statistics.mean(r["automated_scores"][scorer]["scores"][c] - r["human_scores"][c]
                                                  for r in human) for c in CRITERIA}}


def summarize(run, plan, rows, labels, examiner_path, review_metadata):
    run = Path(run)
    jobs, policy = validate_inputs(plan, rows, labels)
    metadata = _review_metadata(review_metadata)
    snapshot = read_json(run / "routing_PRIVATE.json")
    for name, checksum in snapshot["files_sha256"].items():
        if sha256_file(run / name) != checksum:
            raise ValueError(f"Examiner packet changed: {name}")
    for key, value in (("neutral_sha256", rows), ("labels_sha256", labels), ("plan_sha256", plan)):
        if snapshot[key] != stable_hash(value):
            raise ValueError(f"Frozen audit input changed: {key}")
    external, external_hash = _external_integrity(run, rows)
    if (snapshot["protocol"] != policy or snapshot["external_integrity_sha256"] != external_hash
            or snapshot["external_integrity_flags"] != external):
        raise ValueError("Frozen audit policy or historical integrity checks changed")
    route = select_audit(plan, rows, labels, snapshot["screen"], external)
    if snapshot["decisions"] != route:
        raise ValueError("Frozen examiner sample changed")
    ids = {rid for rid, info in route.items() if info["route"] != "unflagged"}
    examiner = pilot.read_review(examiner_path, ids, scoring=True)
    frozen_review = {"review_metadata": metadata, "scores": examiner,
                     "source_sha256": sha256_file(examiner_path), "routing_sha256": sha256_file(run / "routing_PRIVATE.json")}
    _freeze(run, "examiner_scores_PRIVATE.json", frozen_review, {})
    records = []
    for rid in sorted(rows):
        human, screen, job = examiner.get(rid), snapshot["screen"][rid], jobs[rid]
        chosen = human or screen
        exact_duplicate = any(x.startswith(("exact_duplicate:", "historical_exact_duplicate:"))
                              for x in route[rid]["reasons"])
        exclusions = []
        if screen["decision"] == "exclude":
            exclusions.append("screen_exclusion_retained")
        if chosen["decision"] not in {"pass", "accept"}:
            exclusions.append("examiner_excluded" if human else "screen_not_passed")
        if exact_duplicate:
            exclusions.append("exact_duplicate")
        scores = human["scores"] if human else labels["grok"][rid]["scores"]
        records.append({**rows[rid], "pair_id": job["pair_id"], "question_id": job["question_id"],
                        "arm": job["arm"], "generator": plan["generator"]["model"],
                        "prompt_family": job["prompt_family"], "requested_target_metadata": job["target_band"],
                        "automated_scores": {s: labels[s][rid] for s in policy["scorers"]},
                        "human_scores": human["scores"] if human else None,
                        "label_source": "examiner" if human else "grok_provisional",
                        "component_scores": scores, "task2_mean_raw": statistics.mean(scores.values()),
                        "task2_half_band": half_band(statistics.mean(scores.values())),
                        "naturalness": chosen["naturalness"], "screen": screen, "audit": route[rid],
                        "examiner_decision": human["decision"] if human else None,
                        "eligible_candidate": not exclusions, "exclusion_reasons": exclusions,
                        "word_count": len(rows[rid]["essay"].split())})
    arms = {}
    for arm in ("B", "C"):
        own = [r for r in records if r["arm"] == arm]
        kept = [r for r in own if r["eligible_candidate"]]
        arms[arm] = {"n": len(own), "eligible": len(kept), "retention": len(kept) / len(own) if own else None,
                     "naturalness": dict(Counter(r["naturalness"] for r in own)),
                     "label_sources": dict(Counter(r["label_source"] for r in kept)),
                     "achieved_half_band_counts": dict(Counter(str(r["task2_half_band"]) for r in kept))}
        human_own = [r for r in own if r["human_scores"] is not None]
        arms[arm]["requested_target_counts"] = dict(Counter(str(r["requested_target_metadata"]) for r in own))
        arms[arm]["audited_target_alignment"] = {
            "n": len(human_own),
            "mean_mae": statistics.mean(abs(statistics.mean(r["human_scores"].values()) - r["requested_target_metadata"])
                                        for r in human_own) if human_own else None,
            "mean_bias": statistics.mean(statistics.mean(r["human_scores"].values()) - r["requested_target_metadata"]
                                         for r in human_own) if human_own else None,
            "scope": "selected audited subset; separate from scorer agreement",
        }
        arms[arm]["audited_scorer_metrics"] = {s: _metrics(own, s) for s in policy["scorers"]}
    random_cases = [r for r in records if r["audit"]["route"] == "random"]
    excluded_random = sum(not r["eligible_candidate"] for r in random_cases)
    middle = [r for r in records if r["human_scores"] is not None
              and 5 <= statistics.mean(r["human_scores"].values()) < 8]
    metrics = {name: {s: _metrics(group, s) for s in policy["scorers"]}
               for name, group in (("all_audited", records), ("examiner_middle", middle),
                                   ("random_unflagged", random_cases))}
    limits = policy["gates"]
    middle_grok = metrics["examiner_middle"]["grok"]
    gates = {
        "retention": all(v["retention"] is not None and v["retention"] >= limits["retention_min"] for v in arms.values()),
        "random_exclusion": excluded_random / len(random_cases) <= limits["random_exclusion_max"] if random_cases else None,
        "grok_middle_component_mae": middle_grok["component_mae"] <= limits["grok_middle_component_mae_max"] if middle else None,
        "grok_middle_mean_mae": middle_grok["mean_mae"] <= limits["grok_middle_mean_mae_max"] if middle else None,
    }
    passed = all(value is True for value in gates.values())
    report = {"arms": arms, "scorer_metrics": metrics, "gates": gates, "gate_thresholds": limits,
              "random_audit_n": len(random_cases), "random_excluded": excluded_random,
              "audit_routes": dict(Counter(r["audit"]["route"] for r in records)),
              "operational_result": "batch_qualifies_for_next_batch_review" if passed else "hold_or_inconclusive",
              "threshold_status": "provisional_operational_checks_not_statistical_validation",
              "training_status": "candidate_only_pending_split_and_public_data_checks",
              "historical_integrity_available": external_hash is not None,
              "metric_scope": "Audited subsets are unweighted and risk-enriched; random strata have unequal inclusion probabilities. Pooled MAE gates do not certify each arm.",
              "review_metadata": metadata}
    files = {"labels_PRIVATE.jsonl": _jsonl(records),
             "production_metrics_PRIVATE.json": json.dumps(report, ensure_ascii=False, indent=2) + "\n"}
    if passed:
        exported = {}
        for arm in ("B", "C"):
            kept = [r for r in records if r["arm"] == arm and r["eligible_candidate"]]
            filename = f"training_candidates/{arm}.jsonl"
            files[filename] = _jsonl({"question": r["prompt"], "essay": r["essay"], "scores": r["component_scores"]}
                                   for r in kept)
            exported[filename] = {"count": len(kept), "review_ids_in_line_order": [r["review_id"] for r in kept],
                                  "sha256": hashlib.sha256(files[filename].encode("utf-8")).hexdigest()}
        files["training_candidates/manifest_PRIVATE.json"] = json.dumps({
            "status": "candidate_only_pending_split_and_public_data_checks", "files": exported,
            "student_input": ["question", "essay"], "student_output": list(CRITERIA),
            "selection": "eligible_candidates_not_equal_N_final_training_selection",
            "excluded_from_student_input": ["targets", "prompt_controls", "arm", "scorer_rationales", "review_metadata"],
        }, indent=2) + "\n"
    elif (run / "training_candidates").exists():
        raise ValueError("Candidate exports already exist although current batch gates do not pass")
    _freeze(run, "summary_manifest_PRIVATE.json", {
        "routing_sha256": sha256_file(run / "routing_PRIVATE.json"),
        "examiner_sha256": sha256_file(run / "examiner_scores_PRIVATE.json"),
        "labels_sha256": stable_hash(labels), "plan_sha256": stable_hash(plan),
    }, files)
    print(f"{report['operational_result']}: {run / 'production_metrics_PRIVATE.json'}")
    return report
