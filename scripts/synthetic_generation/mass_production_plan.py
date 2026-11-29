"""Offline, immutable planning for new matched B/C production batches.

Generation recipes are deliberately identical to run_mass_pilot.build_plan;
only questions, opaque identifiers and the separately versioned protocol change.
No provider SDK or network request is initialized by this module.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, read_csv, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import generate_profile_qualification_pool as profile
from scripts.synthetic_generation import generate_upper_band_model_comparison as upper

DEFAULT_CONFIG = ROOT / "experiments/mass_generation/v2/production_config.json"
CONVENTIONAL = ROOT / "experiments/band_offset_pilot/v1/prompt_components.json"
QUESTION_FIELDS = ("prompt_text", "canonical_prompt", "prompt", "question")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def normalize_question(text):
    """Strip common task instructions, not substantive question stems."""
    text = re.split(r"(?i)\b(?:to what extent|discuss both|give reasons for your answer|write at least)\b", text)[0]
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _similarity(a, b):
    a, b = normalize_question(a), normalize_question(b)
    if not a or not b:
        raise ValueError("Question lacks a comparable stem")
    ta, tb = set(a.split()), set(b.split())
    return (SequenceMatcher(None, a, b, autojunk=False).ratio(), len(ta & tb) / len(ta | tb))


def _question_records(value, location="root"):
    """Read only question fields; reference essays/labels never become prompts."""
    if isinstance(value, dict):
        for key in QUESTION_FIELDS:
            if isinstance(value.get(key), str) and len(value[key].split()) >= 8:
                qid = next((value[k] for k in ("source_prompt_id", "prompt_id", "canonical_prompt_id", "question_id")
                            if isinstance(value.get(k), str)), location)
                yield str(qid), value[key]
                break
        for key, child in value.items():
            if isinstance(child, (dict, list)):
                yield from _question_records(child, f"{location}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _question_records(child, f"{location}[{i}]")


def _question_checks(questions, config):
    settings = config["question_screening"]
    references, inventory = [], []
    for source in settings["reference_sources"]:
        path = _path(source["path"])
        value = read_csv(path) if path.suffix == ".csv" else read_json(path)
        rows = list(dict.fromkeys(_question_records(value)))
        if not rows:
            raise ValueError(f"No reference questions extracted from {path}")
        references.extend({"source": source["path"], "reference_id": qid, "question": text,
                           "role": source["role"]} for qid, text in rows)
        inventory.append({"path": source["path"], "role": source["role"], "question_records": len(rows)})
    blocked, closest, within = [], {}, []
    seq_cut, jac_cut = settings["sequence_ratio_min"], settings["token_jaccard_min"]
    for index, question in enumerate(questions):
        matches = []
        for ref in references:
            seq, jac = _similarity(question["prompt_text"], ref["question"])
            item = {"source": ref["source"], "reference_id": ref["reference_id"], "role": ref["role"],
                    "sequence_ratio": round(seq, 6), "token_jaccard": round(jac, 6)}
            matches.append(item)
            if seq >= seq_cut or jac >= jac_cut:
                blocked.append({"question_id": question["question_id"], **item})
        # Retain closest references for an inspectable semantic sanity check.
        closest[question["question_id"]] = sorted(matches, key=lambda x: (
            -max(x["sequence_ratio"] / seq_cut, x["token_jaccard"] / jac_cut),
            x["source"], x["reference_id"]))[:3]
        for earlier in questions[:index]:
            seq, jac = _similarity(question["prompt_text"], earlier["prompt_text"])
            if seq >= seq_cut or jac >= jac_cut:
                within.append({"question_id": question["question_id"], "other_id": earlier["question_id"],
                               "sequence_ratio": round(seq, 6), "token_jaccard": round(jac, 6)})
    if blocked or within:
        raise ValueError("Question leakage/duplication screen failed: " + json.dumps({
            "reference_matches": blocked, "within_batch_matches": within}, ensure_ascii=False))
    return {"status": "passed_available_reference_lexical_screen", "inventory": inventory,
            "reference_records": len(references), "new_questions": len(questions),
            "sequence_ratio_min": seq_cut, "token_jaccard_min": jac_cut,
            "blocked_matches": blocked, "within_batch_matches": within,
            "closest_references": closest, "public_K_check": settings["public_K_check"],
            "limitations": ["Lexical similarity cannot establish semantic independence or model-training novelty.",
                            "All available Cambridge questions are reserved; the final real-data split is not yet frozen.",
                            "A public K corpus/split manifest was not located; check it before final training export.",
                            "Questions are assistant-authored research materials, not official or human-verified IELTS questions."]}


def _recipes(question, target, components, labels, cards, conventional, midpoint, low_form, upper_prompt):
    # Preserve the pilot recipes verbatim: no new error control or numeric offset.
    form = components["format"] if target != 3.5 else (
        "A shorter response and fewer paragraphs are acceptable. Aim to stay at or below 330 words. "
        "Let the amount of writing and its grouping follow the writer's level.")
    baseline = [
        {"role": "developer", "content": conventional["developer"]},
        {"role": "user", "content": "\n\n".join((
            "WRITING TASK\n" + question, "FORMAT\n" + form,
            "REQUESTED WRITING LEVEL\n" + conventional["band_template"].format(requested_band=target)))},
    ]
    if target == 3.5:
        controlled = [{"role": "developer", "content": low_form["developer"]},
                      {"role": "user", "content": upper.midpoint_request_text(
                          question, target, midpoint, {**low_form, "limited_form": form})}]
        family = "descriptor_midpoint_3.5"
    elif target == 8:
        developer, user = upper.upper_request_text(question, target, upper_prompt)
        controlled = [{"role": "developer", "content": developer}, {"role": "user", "content": user}]
        baseline[1]["content"] = baseline[1]["content"].replace(
            "FORMAT\n" + form, "FORMAT\nAim for 250–330 words. Use paragraphing that serves the argument.")
        family = "revised_upper_8"
    else:
        controlled = profile.assemble_request({**cards[target], "prompt_text": question}, components, labels)["input"]
        family = "PROFILE_ONLY"
    return (("B", "direct_band", baseline), ("C", family, controlled))


def build_plan(config_path=DEFAULT_CONFIG):
    config_path = _path(config_path)
    config = read_json(config_path)
    if config["version"] != 2 or config["arms"] != ["B", "C"]:
        raise ValueError("Expected version 2 with matched B/C arms")
    counts = {float(k): v for k, v in config["target_pairs"].items()}
    if any(not isinstance(n, int) or n < 1 for n in counts.values()):
        raise ValueError("Target allocations must be positive integer pair counts")
    questions_path = _path(config["questions_path"])
    question_doc = read_json(questions_path)
    questions = question_doc["records"]
    if (len(questions) != sum(counts.values()) or len({q["question_id"] for q in questions}) != len(questions)
            or len({normalize_question(q["prompt_text"]) for q in questions}) != len(questions)):
        raise ValueError("Each matched pair requires one unique new question")
    if any(q.get("human_verified") is not False or q.get("source_kind") != "assistant_authored_research_prompt"
           or not q.get("prompt_text", "").strip() for q in questions):
        raise ValueError("New-question provenance must remain explicit and truthful")
    checks = _question_checks(questions, config)
    bundle = profile.load_bundle()
    components = bundle["documents"]["prompt_components.json"]
    labels = profile.gen.load_level_labels(profile.CONFIG.parent / "feature_levels.csv")
    cards = {c["desired_overall_band"]: c for c in bundle["cards"].values()}
    if set(counts) - (set(cards) | {3.5, 8.0}):
        raise ValueError("Target lacks a frozen pilot recipe")
    generator = read_json(upper.CONFIG_PATH)["providers"]["qwen"]
    if (generator["model"], generator["reasoning_effort"]) != ("qwen3.8-max-0902", "xhigh"):
        raise ValueError("Generator snapshot or effort changed")
    if config["generator_reference"] != {"model": generator["model"], "reasoning_effort": generator["reasoning_effort"]}:
        raise ValueError("Production config and frozen generator disagree")
    conventional = read_json(CONVENTIONAL)
    midpoint, upper_prompt = upper.MIDPOINT_PROMPTS.read_text(), upper.UPPER_PROMPTS.read_text()
    low_form = read_json(upper.LIMITED_COMPONENTS)
    rng = random.Random(config["seed"])
    targets = [target for target, n in sorted(counts.items()) for _ in range(n)]
    rng.shuffle(targets)
    by_type = defaultdict(list)
    for q in questions:
        by_type[q["question_type"]].append(q)
    buckets = []
    for key in sorted(by_type):
        rng.shuffle(by_type[key])
        buckets.append(deque(by_type[key]))
    ordered = []
    while any(buckets):
        ordered.extend(bucket.popleft() for bucket in buckets if bucket)
    jobs = []
    for index, (q, target) in enumerate(zip(ordered, targets, strict=True), 1):
        for arm, family, messages in _recipes(q["prompt_text"], target, components, labels, cards,
                                            conventional, midpoint, low_form, upper_prompt):
            jobs.append({"pair_id": f"{config['pair_id_prefix']}{index:03d}", "arm": arm, "target_band": target,
                         "question_id": q["question_id"], "question_type": q["question_type"],
                         "question": q["prompt_text"], "prompt_family": family,
                         "request": upper.provider_request("qwen", messages, {"providers": {"qwen": generator}})})
    start = config["review_id_start"]
    ids = [f"{config['review_id_prefix']}{i:03d}" for i in range(start, start + len(jobs))]
    rng.shuffle(ids)
    for rid, job in zip(ids, jobs, strict=True):
        job["review_id"] = rid
    rng.shuffle(jobs)
    sources = {config_path, questions_path, _path(config["provenance_path"]), CONVENTIONAL,
               profile.CONFIG, upper.CONFIG_PATH, upper.MIDPOINT_PROMPTS, upper.UPPER_PROMPTS, upper.LIMITED_COMPONENTS}
    sources.update(_path(s["path"]) for s in config["question_screening"]["reference_sources"])
    sources.update(_path(ref["path"]) for ref in bundle["config"]["frozen_artifacts"].values())
    for name in ("source_snapshot_PRIVATE.json", "selection_audit.json"):
        sources.update(_path(p) for p in bundle["documents"][name]["source_sha256"])
    sources.update(_path(p) for p in config["historical_essay_sources"])
    code = {Path(__file__), Path(profile.__file__), Path(profile.gen.__file__), Path(profile.common.__file__),
            Path(upper.__file__), ROOT / "scripts/shared/file_io.py", ROOT / "scripts/shared/run_state.py"}
    plan = {"version": 2, "batch_id": config["batch_id"], "seed": config["seed"],
            "config_path": _relative(config_path), "generator": generator, "jobs": jobs,
            "protocol": config["protocol"], "production_goal": config["production_goal"],
            "historical_essay_sources": config["historical_essay_sources"],
            "question_checks": checks, "final_training_export_ready": False,
            "source_sha256": {_relative(p): sha256_file(p) for p in sorted(sources)},
            "code_sha256": {_relative(p): sha256_file(p) for p in sorted(code)}}
    plan["plan_id"] = "mass-v2-" + _digest(plan)
    return plan


def _request_checks(plan):
    jobs = plan["jobs"]
    return {"version": 2, "plan_id": plan["plan_id"], "network_calls_made": False,
            "responses_planned": len(jobs), "matched_pairs": len(jobs) // 2,
            "unique_questions": len({j["question_id"] for j in jobs}),
            "target_pairs": {str(k): v for k, v in sorted(Counter(
                j["target_band"] for j in jobs if j["arm"] == "B").items())},
            "generator": {k: plan["generator"][k] for k in ("model", "reasoning_effort")},
            "question_screening_status": plan["question_checks"]["status"],
            "request_sha256": {j["review_id"]: _digest(j["request"]) for j in jobs}}


def prepare(run, config_path=DEFAULT_CONFIG):
    """Write an offline plan once, or verify an identical existing plan."""
    run = Path(run)
    plan = build_plan(config_path)
    checks = _request_checks(plan)
    with exclusive_run_lock(run / "plan_PRIVATE.json"):
        for name, value in (("plan_PRIVATE.json", plan), ("request_checks.json", checks)):
            path = run / name
            if path.exists() and read_json(path) != value:
                raise ValueError(f"Existing {name} differs from current inputs; use a new run directory")
        atomic_write_json(run / "plan_PRIVATE.json", plan)
        atomic_write_json(run / "request_checks.json", checks)
    return plan


def load_plan(run):
    """Reject source, code, inventory or prepared-check drift before resuming."""
    run = Path(run)
    saved = read_json(run / "plan_PRIVATE.json")
    expected = build_plan(saved["config_path"])
    if saved != expected:
        raise ValueError("Source inputs, planning code or request inventory changed after prepare")
    if read_json(run / "request_checks.json") != _request_checks(saved):
        raise ValueError("Prepared request checks changed")
    return saved
