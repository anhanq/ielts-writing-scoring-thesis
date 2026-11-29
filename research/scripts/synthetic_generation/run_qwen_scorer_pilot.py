#!/usr/bin/env python3
"""Score the 28 examiner-reviewed Qwen essays with Grok and GPT at high effort."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text, read_json, read_jsonl, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import compare_three_graders as prior
from scripts.synthetic_generation import generate_upper_band_model_comparison as generator
from scripts.synthetic_generation import mass_pilot_runtime as runtime


DEFAULT_RUN = prior.BASE / "qwen_28_grok_gpt/run_01"
MODELS = {"grok": "grok-4.7", "gpt": "gpt-6.1-sol"}
SCORERS = ("claude", "jev", *MODELS)
COUNT = 28
VERSION = "qwen28_grok_gpt_high_v1"


def band_region(mean):
    return "below_5" if mean < 5 else "5_to_below_8" if mean < 8 else "8_or_above"


def prepare(run):
    neutral, source = prior.load_packet(prior.PACKET)
    human, mapping = prior.examiner_reference()
    ids = sorted(rid for rid, row in mapping.items() if row["provider"] == "qwen")
    rows = [row for row in neutral if row["review_id"] in ids]
    if len(ids) != COUNT or [row["review_id"] for row in rows] != ids:
        raise ValueError("Expected exactly the 28 neutral Qwen essays with examiner scores")
    baselines = {s: prior.load_labels(s, rows, prior.RUNS) for s in ("claude", "jev")}
    if any(set(values) != set(ids) for values in baselines.values()):
        raise ValueError("Missing previously validated Claude or Jev labels for selected essays")
    human_scores = {rid: {c: float(human[rid][c]) for c in prior.CRITERIA} for rid in ids}
    for scores in human_scores.values():
        for value in scores.values():
            prior.claude_core.validate_band(value)
    reference = {
        "criteria": human_scores,
        "case_metadata": {rid: {k: mapping[rid][k] for k in ("question_id", "condition")} for rid in ids},
        "prior_labels": baselines,
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in (
            prior.STUDY / "examiner_review/round_b_final_scores.csv",
            prior.STUDY / "pilot_score_reuse_PRIVATE.json",
            prior.SOURCE / "id_mapping_private.json",
            *(prior.RUNS / s / "run_manifest.json" for s in baselines),
        )},
    }
    prompt, schema = prior.claude_components()
    claude_config = read_json(prior.RUNS / "claude/run_manifest.json")["config"]
    if (prior.stable_hash(prompt) != claude_config["prompt_sha256"]
            or prior.stable_hash(schema) != claude_config["schema_sha256"]):
        raise ValueError("Rebuilt scoring instructions do not match the reference Claude run")
    settings = read_json(generator.CONFIG_PATH)["providers"]
    providers = {}
    for scorer, model in MODELS.items():
        config = settings[scorer]
        if (config["model"], config["reasoning_effort"]) != (model, "high"):
            raise ValueError(f"Unexpected source configuration for {scorer}")
        providers[scorer] = {k: config[k] for k in ("model", "reasoning_effort", "api_key_env", "base_url", "timeout_seconds")}
        providers[scorer]["max_output_tokens"] = 16_384
    packet = run / "neutral_packet"
    neutral_files = {"scoring_inputs.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                     "scoring_prompt.txt": prompt,
                     "scoring_schema.json": json.dumps(prior.claude_core.api_schema(schema), ensure_ascii=False, indent=2) + "\n"}
    manifest_path = packet / "packet_manifest.json"
    reference_path = run / "reference_PRIVATE.json"
    with exclusive_run_lock(manifest_path):
        if manifest_path.exists():
            old_rows, old, old_prompt, old_schema = load_packet(run)
            if (old_rows != rows or old["providers"] != providers or old_prompt != prompt
                    or old_schema != json.loads(neutral_files["scoring_schema.json"])
                    or old["reference_sha256"] != sha256_file(reference_path) or read_json(reference_path) != reference):
                raise ValueError("Frozen benchmark differs from current sources. Choose a new run directory.")
        else:
            for name, content in neutral_files.items():
                atomic_write_text(packet / name, content)
            atomic_write_json(reference_path, reference)
            atomic_write_json(manifest_path, {
                "version": VERSION, "ids": ids, "count": COUNT,
                "files": {name: sha256_file(packet / name) for name in neutral_files},
                "providers": providers, "reference_sha256": sha256_file(reference_path),
                "source_neutral_sha256": source["source_neutral_sha256"],
                "rubric_sha256": source["public_rubric_sha256"],
            })
    print(f"Prepared {COUNT} neutral essays for {len(MODELS) * COUNT} scorer calls at {run}")


def load_packet(run):
    packet = run / "neutral_packet"
    manifest = read_json(packet / "packet_manifest.json")
    names = ("scoring_inputs.jsonl", "scoring_prompt.txt", "scoring_schema.json")
    if (manifest["version"] != VERSION or manifest["count"] != COUNT
            or set(manifest["files"]) != set(names)
            or any(sha256_file(packet / name) != manifest["files"][name] for name in names)):
        raise ValueError("Neutral scoring packet changed")
    rows = read_jsonl(packet / names[0])
    ids = [r["review_id"] for r in rows]
    if (len(rows) != COUNT or len(set(ids)) != COUNT or ids != manifest["ids"]
            or not set(ids) <= set(prior.IDS)
            or any(set(r) != {"review_id", "prompt", "essay"}
                   or any(not isinstance(r[k], str) or not r[k].strip() for k in ("prompt", "essay")) for r in rows)):
        raise ValueError("Unexpected neutral inputs")
    return rows, manifest, (packet / names[1]).read_text(encoding="utf-8"), read_json(packet / names[2])


def requests_for(packet, scorer):
    rows, manifest, prompt, schema = packet
    config = manifest["providers"][scorer]
    if (config["model"], config["reasoning_effort"]) != (MODELS[scorer], "high"):
        raise ValueError(f"Frozen model or reasoning effort changed for {scorer}")
    requests = {r["review_id"]: {
        "model": config["model"],
        "reasoning": {"effort": "high"},
        "max_output_tokens": config["max_output_tokens"],
        "store": False,
        "input": [
            {"role": "developer", "content": prompt},
            {"role": "user", "content": json.dumps(r, ensure_ascii=False)},
        ],
        "text": {"format": {"type": "json_schema", "name": "ielts_task2_rating", "strict": True, "schema": schema}},
    } for r in rows}
    return config, requests, {"packet_sha256": prior.stable_hash(manifest),
                              "runner_sha256": sha256_file(Path(__file__)),
                              "journal_sha256": sha256_file(Path(runtime.__file__))}


def normalize(row, scorer, response):
    raw = response["raw_response"]
    if raw["status"] != "completed" or raw["model"] != MODELS[scorer]:
        raise ValueError("Unexpected model or incomplete response")
    message_parts = [part for item in raw["output"] if item.get("type") == "message"
                     for part in item.get("content", [])]
    if len(message_parts) != 1 or message_parts[0]["type"] != "output_text":
        raise ValueError("Expected one text reply with the structured score")
    value = prior.claude_core.strict_json(message_parts[0]["text"])
    prior.claude_protocol.validate_label(value, row["review_id"], row["essay"])
    scores = {c: float(value["criteria"][c]["band"]) for c in prior.CRITERIA}
    return {"review_id": row["review_id"], "scorer": scorer, "model": raw["model"], "reasoning_effort": "high",
            "input_sha256": prior.stable_hash(row), "scores": scores,
            "task2_mean_raw": statistics.mean(scores.values()), "out_of_range": False,
            "response_id": raw["id"], "usage": raw.get("usage"), "rating": value}


def score(run, packet, scorer, *, limit=None, retry=None):
    config, requests, provenance = requests_for(packet, scorer)
    client = generator.client_for(scorer, config)
    rows = {r["review_id"]: r for r in packet[0]}

    def invoke(request):
        response = client.responses.create(**request)
        return {"raw_response": response.model_dump(mode="json")}

    runtime.run_stage(run / scorer, requests, provenance, invoke,
                      lambda rid, response: normalize(rows[rid], scorer, response), limit=limit, retry=retry)


def disagreement(a, b):
    return any(abs(a[c] - b[c]) >= 1 - 1e-9 for c in prior.CRITERIA)


def compare(run, packet):
    rows, manifest, _, _ = packet
    source = run / "reference_PRIVATE.json"
    if sha256_file(source) != manifest["reference_sha256"]:
        raise ValueError("Frozen examiner or baseline labels changed")
    reference = read_json(source)
    labels = reference["prior_labels"]
    for scorer in MODELS:
        _, requests, provenance = requests_for(packet, scorer)
        observed = read_json(run / scorer / "run_manifest.json")["fingerprint"]
        if observed != prior.stable_hash({"jobs": requests, "provenance": provenance}):
            raise ValueError(f"{scorer} results belong to a different request configuration")
        labels[scorer] = runtime.complete_results(run / scorer, manifest["ids"])

    cases = []
    for row in rows:
        rid = row["review_id"]
        human = reference["criteria"][rid]
        mean = statistics.mean(human.values())
        for scorer in SCORERS:
            value = labels[scorer][rid]
            if value["scorer"] != scorer or value["input_sha256"] != prior.stable_hash(row):
                raise ValueError(f"Score is not for this neutral response: {scorer}/{rid}")
            cases.append({"review_id": rid, "scorer": scorer, "model": value["model"],
                          **reference["case_metadata"][rid], "examiner_mean": mean, "examiner_region": band_region(mean),
                          "model_mean": value["task2_mean_raw"], "out_of_range": value["out_of_range"],
                          **{f"examiner_{c}": human[c] for c in prior.CRITERIA},
                          **{f"model_{c}": value["scores"][c] for c in prior.CRITERIA}})
    metrics = {"overall": {}, "by_examiner_region": {}, "by_question_id": {}, "paired": {}}
    for scorer in SCORERS:
        own = [x for x in cases if x["scorer"] == scorer]
        metrics["overall"][scorer] = prior.aggregate(own)
        for key in ("examiner_region", "question_id"):
            for group in sorted({x[key] for x in own}):
                metrics[f"by_{key}"].setdefault(group, {})[scorer] = prior.aggregate([x for x in own if x[key] == group])
        if scorer in MODELS:
            metrics["paired"][scorer] = {}
            for baseline in ("claude", "jev"):
                old = {x["review_id"]: x for x in cases if x["scorer"] == baseline}
                diffs = [abs(x["model_mean"] - x["examiner_mean"])
                         - abs(old[x["review_id"]]["model_mean"] - x["examiner_mean"]) for x in own]
                metrics["paired"][scorer][baseline] = {"mae_difference": statistics.mean(diffs),
                    "closer": sum(x < -1e-9 for x in diffs), "tie": sum(abs(x) <= 1e-9 for x in diffs),
                    "farther": sum(x > 1e-9 for x in diffs)}

    triage = []
    for rid in manifest["ids"]:
        scores = {s: labels[s][rid]["scores"] for s in SCORERS}
        human = reference["criteria"][rid]
        claude_error = (disagreement(scores["claude"], human) or
                        abs(statistics.mean(scores["claude"].values()) - statistics.mean(human.values())) > .5)
        triage.append({"review_id": rid, "claude_material_error": claude_error,
                       **{f"{s}_flags_claude": disagreement(scores["claude"], scores[s]) for s in ("jev", *MODELS)}})
    new_flag_metrics = {}
    for scorer in MODELS:
        added = [row for row in triage if row[f"{scorer}_flags_claude"] and not row["jev_flags_claude"]]
        captured = [row["review_id"] for row in added if row["claude_material_error"]]
        new_flag_metrics[scorer] = {"extra_flags": len(added), "extra_claude_errors_found": len(captured),
                                    "extra_flags_without_material_error": len(added) - len(captured),
                                    "extra_flagged_ids": [r["review_id"] for r in added], "extra_errors_caught_ids": captured}
    metrics["triage"] = {"sample_n": COUNT, "claude_material_errors": sum(t["claude_material_error"] for t in triage),
                          "claude_jev_flags": sum(t["jev_flags_claude"] for t in triage),
                          "claude_errors_missed_by_jev": sum(t["claude_material_error"] and not t["jev_flags_claude"] for t in triage),
                          "incremental": new_flag_metrics}
    out = run / "comparison_PRIVATE"
    atomic_write_csv(out / "paired_cases.csv", cases, list(cases[0]))
    atomic_write_csv(out / "review_flags.csv", triage, list(triage[0]))
    atomic_write_json(out / "metrics.json", metrics)
    lines = ["# Grok and GPT scoring on 28 examiner-reviewed Qwen essays", "",
             "| Scorer | Study-mean MAE | Bias | Within ±0.5 | QWK |",
             "|---|---:|---:|---:|---:|"]
    for scorer, m in metrics["overall"].items():
        qwk = f"{m['qwk_half_band']:.3f}" if m["qwk_half_band"] is not None else "—"
        lines.append(f"| {scorer} | {m['study_mean_mae']:.3f} | {m['study_mean_bias']:+.3f} | {m['within_half_mean']:.1%} | {qwk} |")
    lines.extend(["", "## MAE by criterion", "",
                  "| Scorer | TR | CC | LR | GRA |", "|---|---:|---:|---:|---:|"])
    for scorer, m in metrics["overall"].items():
        lines.append(f"| {scorer} | " + " | ".join(f"{m['criterion_mae'][c]:.3f}" for c in prior.CRITERIA) + " |")
    lines.extend(["", "## Study-mean MAE by examiner band", "",
                  "| Examiner mean | n | Claude | Jev | Grok | GPT |", "|---|---:|---:|---:|---:|---:|"])
    for key, title in (("below_5", "Below 5"), ("5_to_below_8", "5 to below 8"), ("8_or_above", "8 or above")):
        group = metrics["by_examiner_region"][key]
        lines.append(f"| {title} | {group['claude']['n']} | "
                     + " | ".join(f"{group[s]['study_mean_mae']:.3f}" for s in SCORERS) + " |")
    lines.extend(["", "## Additional review flags beyond Claude–Jev", "",
                  "| Scorer | Extra referrals | Extra material Claude errors found | Extra flags without material error |",
                  "|---|---:|---:|---:|"])
    for scorer, m in new_flag_metrics.items():
        lines.append(f"| {scorer} | {m['extra_flags']} | {m['extra_claude_errors_found']} | {m['extra_flags_without_material_error']} |")
    lines.extend(["", "The triage simulation compares criterion disagreements only. A referral requires a gap of "
                  "at least one point on a criterion. A material Claude error means a gap from examiner of at "
                  "least one point on a criterion or more than half a point on the four-criterion mean. "
                  "See metrics.json for signed criterion bias and paired comparisons.", "",
                  "This selected sample is weighted toward upper bands. Grok and GPT used high and historical Claude "
                  "used medium, so the benchmark compares configured scorers. The unrounded arithmetic mean "
                  "is a study measure of Task 2.", ""])
    atomic_write_text(out / "COMPARISON_EN.md", "\n".join(lines))
    print(f"Compared four scorers against examiner scores on {COUNT} essays: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Freeze the 28 inputs and prior labels offline")
    live = commands.add_parser("score", help="Send requests with the selected scorer")
    live.add_argument("--scorer", choices=MODELS, required=True)
    live.add_argument("--live", action="store_true", required=True)
    live.add_argument("--limit", type=int, help="Maximum new calls in this invocation")
    live.add_argument("--ack-retry", help="Retry one unresolved ID after inspecting its logs")
    commands.add_parser("compare", help="Compare the four scorers against locked examiner ratings offline")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.command == "prepare":
        prepare(run)
        return
    packet = load_packet(run)
    if args.command == "compare":
        compare(run, packet)
        return
    if args.limit is not None and not 1 <= args.limit <= COUNT:
        parser.error(f"--limit must be from 1 to {COUNT}")
    if args.ack_retry and args.ack_retry not in packet[1]["ids"]:
        parser.error("--ack-retry must name an ID in the frozen packet")
    load_project_environment()
    key = packet[1]["providers"][args.scorer]["api_key_env"]
    if not os.getenv(key):
        parser.error(f"{key} is missing; no scoring request was sent")
    score(run, packet, args.scorer, limit=args.limit, retry=args.ack_retry)


if __name__ == "__main__":
    main()
