"""Neutral TN14 Claude grading protocol; no targets or examiner files are read."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.synthetic_generation import prepare_fresh_scoring as rubric_helper
from scripts.synthetic_generation import score_fresh_prompt_pilot as core

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/score_spectrum_qualification/v1"
DEFAULT_PACKET = BASE / "scoring_packet_v1"
DEFAULT_OUTPUT = BASE / "scoring_run_01"
IDS = tuple(f"Z{i:03d}" for i in range(1, 151))
PROTOCOL = "tn14_task2_halfband_naturalness_v1"
MANIFEST_FILE = "review_packet_manifest.json"
PACKET_FILES = core.PACKET_FILES
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")
CRITERIA = core.CRITERIA


def expected_schema() -> dict:
    schema = rubric_helper.output_schema()
    schema["properties"]["review_id"]["enum"] = list(IDS)
    schema["required"].append("naturalness")
    schema["properties"]["naturalness"] = {
        "type": "object", "additionalProperties": False,
        "required": ["category", "rationale", "evidence"],
        "properties": {
            "category": {"type": "string", "enum": list(NATURALNESS)},
            "rationale": {"type": "string", "minLength": 1},
            "evidence": {"type": "array", "minItems": 1, "maxItems": 3,
                         "items": {"type": "string", "minLength": 1}},
        },
    }
    return schema


def make_scoring_prompt(rubric: str, schema: dict) -> str:
    original = rubric_helper.make_scoring_prompt(rubric, schema)
    addition = """
Assess naturalness separately from the four criterion scores. This research judgment asks
whether the response has a consistent, plausible candidate voice; it is not authorship or
AI detection. Weak writing, frequent learner errors, simple wording, fluent language, and
ordinary signposting are not by themselves evidence of unnaturalness. Consider register
consistency, contextually plausible wording, and whether errors fit the surrounding control.
Use Natural for a consistent plausible voice; Fairly natural for a mostly plausible voice
with minor awkwardness; Slightly forced for noticeable inserted phrasing or local clashes;
Clearly forced for pervasive or severe artificial insertion or inconsistent voice. Give a
brief rationale and 1–3 exact essay excerpts. Do not apply an extra criterion-score penalty
because of this naturalness category. If the category is materially uncertain, still return
the best-supported category and flag the uncertainty for adjudication; it is provisional.

Assess short, incomplete, incoherent, and highly accomplished responses on the supplied
rubric, including any applicable explicit rubric provisions. Do not infer a target from
length or fluency. Do not impose a universal 250-word cutoff, automatic numerical deduction,
or paragraph-count cap invented for this study. A locally faulty structure does not by
itself establish the accuracy of all complex sentences. A correct alternative form or
style preference should not be described as a confirmed error. Quote original text without
correcting it. Return concise rating rationales, not a private reasoning transcript.
"""
    return original.replace("\nRUBRIC\n", "\n" + addition + "\nRUBRIC\n", 1)


def validate_inputs(inputs: list[dict]) -> None:
    if len(inputs) != len(IDS):
        raise ValueError("Expected exactly 150 neutral TN14 inputs")
    for rid, row in zip(IDS, inputs):
        if (not isinstance(row, dict) or set(row) != {"review_id", "prompt", "essay"}
                or row["review_id"] != rid):
            raise ValueError(f"Neutral fields/order differ from Z001–Z150: {rid}")
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ("prompt", "essay")):
            raise ValueError(f"Empty/non-text question or essay: {rid}")


def load_packet(packet_dir: Path) -> tuple[list[dict], dict]:
    """Read only the frozen neutral packet and public rubric, never the private source run."""
    packet_dir = Path(packet_dir).resolve()
    manifest = core.read_json(packet_dir / MANIFEST_FILE)
    if (manifest.get("prompt_version") != PROTOCOL
            or manifest.get("candidate_count") != 150
            or manifest.get("status") != "prepared_not_scored"
            or set(manifest.get("files", {})) != set(PACKET_FILES)):
        raise ValueError("Expected the frozen neutral 150-response TN14 scoring packet")
    for name in PACKET_FILES:
        if core.sha256_file(packet_dir / name) != manifest["files"][name]:
            raise ValueError(f"Frozen packet changed: {name}")
    if core.project_path(manifest["rubric_path"]) != rubric_helper.RUBRIC.resolve():
        raise ValueError("Use the frozen project public Task 2 rubric")
    rubric, digest = rubric_helper.load_rubric()
    if digest != manifest["rubric_sha256"]:
        raise ValueError("Frozen rubric changed")
    schema = core.read_json(packet_dir / "scoring_output.schema.json")
    prompt = (packet_dir / "scoring_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    if schema != expected_schema() or prompt != make_scoring_prompt(rubric, schema):
        raise ValueError("Prompt/schema differs from the fixed TN14 protocol")
    inputs = core.read_jsonl(packet_dir / "scoring_inputs.jsonl")
    validate_inputs(inputs)
    requests = core.read_jsonl(packet_dir / "scoring_requests.jsonl")
    if len(requests) != len(IDS):
        raise ValueError("Expected 150 independent requests")
    for rid, row, request in zip(IDS, inputs, requests):
        if (not isinstance(request, dict)
                or set(request) != {"review_id", "system_prompt", "user_message"}
                or request["review_id"] != rid or request["system_prompt"] != prompt
                or core.strict_json(request["user_message"]) != row):
            raise ValueError(f"Request differs from neutral input: {rid}")
    return requests, schema


def validate_label(value: dict, rid: str, essay: str) -> dict:
    required = {"review_id", "criteria", "needs_adjudication", "uncertainty_note", "naturalness"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Output keys do not match the TN14 schema")
    core.validate_label({k: v for k, v in value.items() if k != "naturalness"}, rid, essay)
    natural = value["naturalness"]
    if (not isinstance(natural, dict) or set(natural) != {"category", "rationale", "evidence"}
            or natural["category"] not in NATURALNESS
            or not isinstance(natural["rationale"], str) or not natural["rationale"].strip()):
        raise ValueError("Missing/invalid separate naturalness judgment")
    quotes = natural["evidence"]
    if (not isinstance(quotes, list) or not 1 <= len(quotes) <= 3
            or any(not isinstance(q, str) or not q.strip() or q not in essay for q in quotes)):
        raise ValueError("Naturalness evidence is not 1–3 exact essay excerpts")
    if not value["needs_adjudication"] and value["uncertainty_note"].strip():
        raise ValueError("A material uncertainty note must be paired with needs_adjudication=true")
    return value


def response_value(response: dict, rid: str, essay: str) -> dict:
    if response["stop_reason"] != "end_turn" or len(response["text_blocks"]) != 1:
        raise ValueError("Incomplete/refused response or unexpected text-block count")
    return validate_label(core.strict_json(response["text_blocks"][0]), rid, essay)


def make_label(value: dict, response: dict, neutral: dict, model: str = core.MODEL) -> dict:
    label = core.make_label(value, response, neutral, model)
    label["scoring_protocol"] = PROTOCOL
    return label


def teacher_document(labels: list[dict], manifest: dict) -> dict:
    if (len(labels) != len(IDS) or [x["review_id"] for x in labels] != list(IDS)
            or manifest.get("status") != "provisional_labels_complete_pending_adjudication"):
        raise ValueError("Export requires a complete, verified 150-label run")
    completed = manifest["completed_at"]
    def evidence(record):
        return record["rationale"] + " Exact excerpts: " + json.dumps(record["evidence"], ensure_ascii=False)
    return {
        "reviewer_id": "automated_claude:" + manifest["config"]["model"],
        "assessment_date": manifest["created_at"][:10] + " to " + completed[:10] + " (UTC)",
        "prior_exposure": "Independent stateless requests; neutral question/essay only; no examiner records or private targets supplied.",
        "assistance": "Automated Claude judgments with local deterministic validation and aggregation; no human score edits.",
        "locked_before_target_disclosure": True,
        "locked_at": completed,
        "scorer_model_id": manifest["config"]["model"],
        "scoring_prompt_version": PROTOCOL,
        "label_status": core.LABEL_STATUS,
        "items": [{"review_id": x["review_id"],
                   **{k: x["criteria"][k]["band"] for k in CRITERIA},
                   "overall_submitted": None,
                   "naturalness": x["naturalness"]["category"],
                   "criterion_evidence": {k: evidence(x["criteria"][k]) for k in CRITERIA},
                   "naturalness_evidence": evidence(x["naturalness"]),
                   "needs_adjudication": x["needs_adjudication"],
                   "uncertainty_note": x["uncertainty_note"],
                   "task2_mean_raw": x["task2_mean_raw"],
                   "task2_overall_provisional": x["task2_overall_provisional"],
                   "response_id": x["response_id"],
                   "neutral_input_sha256": x["neutral_input_sha256"],
                   "revision_log": []} for x in labels],
    }
