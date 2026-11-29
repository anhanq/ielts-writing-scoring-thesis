#!/usr/bin/env python3
"""Prepare or run the 40-pair synthetic generation and labeling pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, read_csv, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import compare_three_graders as graders
from scripts.synthetic_generation import generate_profile_qualification_pool as profile
from scripts.synthetic_generation import generate_upper_band_model_comparison as upper
from scripts.synthetic_generation import mass_pilot_review as review
from scripts.synthetic_generation import mass_pilot_runtime as runtime


DEFAULT_RUN = ROOT / "experiments/mass_generation/v1/pilot_run_01"
COUNTS = {3.5: 4, 4.0: 4, 4.5: 5, 5.0: 5, 5.5: 5, 6.0: 5, 6.5: 4, 7.0: 4, 7.5: 2, 8.0: 2}
SEED = 20261116
QUESTIONS = ROOT / "data/external_prompts/snapshot_v1/prompt_metadata_final_v1.json"
CAMBRIDGE = ROOT / "cambridge_ielts/data/corpus/v1/prompts_and_sample_answers.csv"
CONVENTIONAL = ROOT / "experiments/band_offset_pilot/v1/prompt_components.json"

# Manual exclusions for close task variants, independent of lexical similarity.
HELD_OUT_VARIANTS = {
    "OQ_3": "C8_T4", "OQ_23": "C9_T3", "OQ_24": "C7_T4",
    "OQ_26": "C5_T4", "OQ_31": "C21_T1", "OQ_37": "C7_T1",
    "OQ_43": "C6_T1", "OQ_46": "C15_T3", "OQ_49": "C8_T1", "OQ_57": "C15_T2",
}
POOL_VARIANTS = {"OQ_8", "OQ_17", "OQ_27", "OQ_30", "OQ_42", "OQ_56", "OQ_58"}


def normalized_question(question):
    question = re.split(r"(?i)\b(?:to what extent|discuss both|give reasons for your answer|write at least)\b", question)[0]
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def near_question(a, b):
    a, b = normalized_question(a), normalized_question(b)
    if not a or not b:
        raise ValueError("Question lacks a comparable stem")
    tokens_a, tokens_b = set(a.split()), set(b.split())
    return (SequenceMatcher(None, a, b, autojunk=False).ratio() >= .79
            or len(tokens_a & tokens_b) / len(tokens_a | tokens_b) >= .68)


def question_pool():
    held_out = {row["prompt_id"]: row["prompt"] for row in read_csv(CAMBRIDGE)}
    excluded, groups, accepted = {}, defaultdict(list), []
    for row in read_json(QUESTIONS)["records"]:
        qid, text = row["source_prompt_id"], row["prompt_text"]
        held_matches = [cid for cid, prompt in held_out.items() if near_question(text, prompt)]
        if qid in HELD_OUT_VARIANTS:
            held_matches.append(HELD_OUT_VARIANTS[qid])
        if held_matches:
            excluded[qid] = {"held_out_overlap": sorted(set(held_matches))}
        elif (not row["human_verified"] or row["review_decision"] != "accept"
              or qid in POOL_VARIANTS or any(near_question(text, x["prompt_text"]) for x in accepted)):
            excluded[qid] = {"reason": "unaccepted_annotation_or_pool_variant"}
        else:
            accepted.append(row)
            groups[row["question_type"]].append(row)
    rng = random.Random(SEED)
    buckets = []
    for _, rows in sorted(groups.items()):
        rng.shuffle(rows)
        buckets.append(deque(rows))
    ordered = []
    while any(buckets):
        ordered.extend(q.popleft() for q in buckets if q)
    if len(ordered) < 20:
        raise ValueError("Fewer than 20 distinct eligible questions")
    return ordered, excluded


def build_plan():
    questions, exclusions = question_pool()
    prof = profile.load_bundle()
    components = prof["documents"]["prompt_components.json"]
    labels = profile.gen.load_level_labels(profile.CONFIG.parent / "feature_levels.csv")
    by_band = {c["desired_overall_band"]: c for c in prof["cards"].values()}
    conventional = read_json(CONVENTIONAL)
    midpoint = upper.MIDPOINT_PROMPTS.read_text(encoding="utf-8")
    low_form = read_json(upper.LIMITED_COMPONENTS)
    upper_prompt = upper.UPPER_PROMPTS.read_text(encoding="utf-8")
    generator = read_json(upper.CONFIG_PATH)["providers"]["qwen"]
    if (generator["model"], generator["reasoning_effort"]) != ("qwen3.8-max-0902", "xhigh"):
        raise ValueError("Expected the Qwen Max snapshot and effort used in the generator comparison")
    rng = random.Random(SEED)
    targets = [target for target, n in COUNTS.items() for _ in range(n)]
    rng.shuffle(targets)
    # If the scrubbed pool is smaller than 40, reuse only on a different target.
    remaining = list(questions)
    used = set()
    jobs = []
    for index, target in enumerate(targets, 1):
        eligible = [q for q in questions if (q["source_prompt_id"], target) not in used]
        q = next((q for q in remaining if q in eligible), None)
        if q is None:
            q = min(eligible, key=lambda row: sum(qid == row["source_prompt_id"] for qid, _ in used))
        else:
            remaining.remove(q)
        qid, question = q["source_prompt_id"], q["prompt_text"]
        used.add((qid, target))
        form = components["format"] if target != 3.5 else (
            "A shorter response and fewer paragraphs are acceptable. Aim to stay at or below 330 words. "
            "Let the amount of writing and its grouping follow the writer's level."
        )
        baseline = [
            {"role": "developer", "content": conventional["developer"]},
            {"role": "user", "content": "\n\n".join((
                "WRITING TASK\n" + question, "FORMAT\n" + form,
                "REQUESTED WRITING LEVEL\n" + conventional["band_template"].format(requested_band=target),
            ))},
        ]
        if target == 3.5:
            controlled = [
                {"role": "developer", "content": low_form["developer"]},
                {"role": "user", "content": upper.midpoint_request_text(
                    question, target, midpoint, {**low_form, "limited_form": form})},
            ]
            family = "descriptor_midpoint_3.5"
        elif target == 8:
            developer, user = upper.upper_request_text(question, target, upper_prompt)
            controlled = [{"role": "developer", "content": developer}, {"role": "user", "content": user}]
            # Use the upper prompt's 250–330 word guidance and flexible paragraphing in both arms.
            baseline[1]["content"] = baseline[1]["content"].replace(
                "FORMAT\n" + form, "FORMAT\nAim for 250–330 words. Use paragraphing that serves the argument.")
            family = "revised_upper_8"
        else:
            controlled = profile.assemble_request(
                {**by_band[target], "prompt_text": question}, components, labels)["input"]
            family = "PROFILE_ONLY"
        for arm, prompt_family, messages in (("B", "direct_band", baseline), ("C", family, controlled)):
            jobs.append({"pair_id": f"P{index:02d}", "arm": arm, "target_band": target,
                         "question_id": qid, "question_type": q["question_type"], "question": question,
                         "prompt_family": prompt_family,
                         "request": upper.provider_request("qwen", messages, {"providers": {"qwen": generator}})})
    ids = [f"M{i:03d}" for i in range(1, len(jobs) + 1)]
    rng.shuffle(ids)
    for rid, job in zip(ids, jobs, strict=True):
        job["review_id"] = rid
    rng.shuffle(jobs)
    sources = [QUESTIONS, CAMBRIDGE, CONVENTIONAL, profile.CONFIG, upper.CONFIG_PATH,
               upper.MIDPOINT_PROMPTS, upper.UPPER_PROMPTS, upper.LIMITED_COMPONENTS]
    return {"version": 1, "seed": SEED, "generator": generator, "jobs": jobs,
            "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
            "excluded_questions": exclusions}


def prepare(run):
    plan = build_plan()
    path = run / "plan_PRIVATE.json"
    with exclusive_run_lock(path):
        if path.exists() and read_json(path) != plan:
            raise ValueError("Existing plan differs from current inputs. Use a new run directory.")
        atomic_write_json(path, plan)
    print(f"{len(plan['jobs'])} requests on {len({j['question_id'] for j in plan['jobs']})} questions: {path}")
    print("Pairs per target:", dict(sorted(Counter(j["target_band"] for j in plan["jobs"] if j["arm"] == "B").items())))


def load_plan(run):
    saved = read_json(run / "plan_PRIVATE.json")
    if saved != build_plan():
        raise ValueError("Source inputs or request inventory changed after prepare")
    return saved


def generate(run, plan, limit, retry):
    settings = plan["generator"]
    client = upper.client_for("qwen", settings)

    def invoke(request):
        response = client.responses.create(**request)
        return {"details": upper.response_details(response), "raw_response": response.model_dump(mode="json")}

    def normalize(rid, response):
        detail = response["details"]
        if detail["technical_problems"]:
            raise ValueError(", ".join(detail["technical_problems"]))
        if detail["model"] != settings["model"]:
            raise ValueError(f"Returned model differs from pinned model: {rid}")
        return detail

    runtime.run_stage(run / "generation", {j["review_id"]: j["request"] for j in plan["jobs"]},
                      {"plan_sha256": graders.stable_hash(plan), "runtime_sha256": sha256_file(Path(runtime.__file__))},
                      invoke, normalize, limit=limit, retry=retry)


def neutral_rows(run, plan):
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    results = runtime.complete_results(run / "generation", jobs)
    return {rid: {"review_id": rid, "prompt": jobs[rid]["question"], "essay": results[rid]["essay"]}
            for rid in sorted(jobs)}


def score(run, rows, scorer, limit, retry):
    config = {"model": graders.CLAUDE_MODEL if scorer == "claude" else graders.JEV_MODEL}
    if scorer == "claude":
        rubric, _ = graders.rubric_helper.load_rubric()
        schema = graders.claude_protocol.expected_schema()
        schema["properties"]["review_id"]["enum"] = list(rows)
        system = graders.claude_protocol.make_scoring_prompt(rubric, schema)
        config.update(max_tokens=16384, effort="medium")
        requests = {rid: {
            "model": config["model"], "max_tokens": config["max_tokens"], "system": system,
            "messages": [{"role": "user", "content": json.dumps(row, ensure_ascii=False)}],
            "output_config": {"effort": config["effort"], "format": {
                "type": "json_schema", "schema": graders.claude_core.api_schema(schema)}},
        } for rid, row in rows.items()}
        invoke = graders.run_claude
    else:
        questions = graders.jev_questions()
        requests = {rid: {"model": config["model"],
                          "state": {"question": row["prompt"], "essay": row["essay"]},
                          "questions": questions} for rid, row in rows.items()}
        invoke = graders.run_jev

    def normalize(rid, response):
        if scorer == "claude" and response["model"] != config["model"]:
            raise ValueError("Claude returned a different model")
        label = graders.normalize(scorer, rows[rid], response, config)
        if label["out_of_range"]:
            raise ValueError("Score outside the rubric scale")
        return label
    runtime.run_stage(run / scorer, requests, {
        "neutral_sha256": graders.stable_hash(rows), "config": config,
        "shared_scorer_sha256": sha256_file(Path(graders.__file__)),
        "runtime_sha256": sha256_file(Path(runtime.__file__)),
    }, invoke, normalize, limit=limit, retry=retry)


def claude_audit_labels(run, rows, gui_input, gui_scores):
    folder = run / "claude"
    if gui_scores is None:
        return runtime.complete_results(folder, rows)

    inputs = graders.claude_core.read_json(gui_input)
    values = graders.claude_core.read_jsonl(gui_scores)
    gui_ids = [row["review_id"] for row in inputs]
    if (not gui_ids or len(set(gui_ids)) != len(gui_ids)
            or any(rows.get(row["review_id"]) != row for row in inputs)
            or gui_ids != [value["review_id"] for value in values]):
        raise ValueError("GUI inputs or output IDs differ from the frozen essays")

    manifest = read_json(folder / "run_manifest.json")
    provenance, items = manifest["provenance"], manifest["items"]
    config = provenance["config"]
    if (set(items) != set(rows) or provenance["neutral_sha256"] != graders.stable_hash(rows)
            or (config["model"], config["effort"]) != (graders.CLAUDE_MODEL, "medium")):
        raise ValueError("Claude API journal does not match the pilot inputs and settings")

    gui_provenance = {"channel": "gui_batch", "effort": "medium", "settings_source": "batch_protocol",
                      "input_file_sha256": sha256_file(gui_input), "scores_file_sha256": sha256_file(gui_scores)}
    labels = {}
    for rid, value in zip(gui_ids, values, strict=True):
        row = rows[rid]
        graders.claude_protocol.validate_label(value, rid, row["essay"])
        scores = {criterion: float(value["criteria"][criterion]["band"]) for criterion in graders.CRITERIA}
        mean, _ = graders.claude_core.task2_scores(scores)
        labels[rid] = {"review_id": rid, "scorer": "claude", "model": config["model"],
                       "input_sha256": graders.stable_hash(row), "scores": scores, "task2_mean_raw": mean,
                       "out_of_range": False, "naturalness": value["naturalness"]["category"],
                       "needs_adjudication": value["needs_adjudication"], "uncertainty_note": value["uncertainty_note"],
                       "provenance": gui_provenance}

    for rid in rows.keys() - labels.keys():
        path = folder / "results" / f"{rid}.json"
        item = items[rid]
        if item["status"] != "complete" or sha256_file(path) != item["result_sha256"]:
            raise ValueError(f"Missing or modified Claude API result for {rid}")
        labels[rid] = {**read_json(path), "provenance": {"channel": "api", "effort": config["effort"],
                                                       "result_sha256": item["result_sha256"]}}
    return {rid: labels[rid] for rid in rows}


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Freeze questions, pairing and exact model requests offline")
    for command in ("generate", "score"):
        live = sub.add_parser(command)
        if command == "score":
            live.add_argument("--scorer", choices=("claude", "jev"), required=True)
        live.add_argument("--live", action="store_true", required=True, help="Send live provider requests")
        live.add_argument("--limit", type=positive_int, help="Maximum new requests on this invocation")
        live.add_argument("--ack-retry", help="Explicitly retry one unresolved ID after checking its logs")
    sub.add_parser("screen", help="Create the blind naturalness packet offline")
    audit = sub.add_parser("audit", help="Use the completed screen and both scorers to select examiner cases")
    audit.add_argument("--screen", type=Path, required=True)
    final = sub.add_parser("summarize", help="Combine locked examiner ratings with the automatic scores")
    final.add_argument("--examiner", type=Path, required=True)
    final.add_argument("--reviewer", help="Examiner ID for the review record")
    final.add_argument("--review-date", help="Examiner assessment date, YYYY-MM-DD")
    final.add_argument("--assistance", help="Description of tools consulted, or 'none'")
    for offline in (audit, final):
        offline.add_argument("--claude-gui-input", type=Path, help="Archived JSON submitted in Claude GUI")
        offline.add_argument("--claude-gui-scores", type=Path, help="Original JSONL returned by Claude GUI")
    args = parser.parse_args()
    if args.command in {"audit", "summarize"} and bool(args.claude_gui_input) != bool(args.claude_gui_scores):
        parser.error("Provide both --claude-gui-input and --claude-gui-scores for a mixed Claude run")
    run = args.run.resolve()
    if args.command == "prepare":
        prepare(run)
        return
    plan = load_plan(run)
    if args.command in {"generate", "score"}:
        load_project_environment()
        key = (plan["generator"]["api_key_env"] if args.command == "generate"
               else {"claude": "ANTHROPIC_API_KEY", "jev": "TYPESAFE_API_KEY"}[args.scorer])
        if not os.getenv(key):
            parser.error(f"{key} is missing; no provider request was sent")
    if args.command == "generate":
        generate(run, plan, args.limit, args.ack_retry)
        return
    rows = neutral_rows(run, plan)
    if args.command == "score":
        score(run, rows, args.scorer, args.limit, args.ack_retry)
    elif args.command == "screen":
        review.write_screen(run, rows)
    else:
        labels = {"claude": claude_audit_labels(run, rows, args.claude_gui_input, args.claude_gui_scores),
                  "jev": runtime.complete_results(run / "jev", rows)}
        if args.command == "audit":
            review.write_audit(run, plan, rows, labels, args.screen)
        else:
            review.summarize(run, plan, rows, labels, args.examiner, {
                "reviewer": args.reviewer, "review_date": args.review_date, "assistance": args.assistance,
            })


if __name__ == "__main__":
    main()
