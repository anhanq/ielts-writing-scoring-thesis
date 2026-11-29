#!/usr/bin/env python3
"""Build a provenance-preserving, local-only profile library from reviewed labels.

No annotation, score conversion, control selection or synthetic generation occurs.
Run from any directory; use a new --output-dir for a new research snapshot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = Path("experiments/band_annotation/final_snapshot_v1")
PROFILE_OUTPUT = Path("experiments/profile_library/v1")
FEATURES = {
    "task_response": ["TR1", "TR2", "TR3", "TR4", "TR5"],
    "coherence_cohesion": ["CC1", "CC2", "CC3", "CC4"],
    "lexical_resource": ["LR1", "LR2", "LR3", "LR4"],
    "grammatical_range_accuracy": ["GRA1", "GRA2", "GRA3", "GRA4"],
}
BAND_FIELDS = dict(zip(FEATURES, ["tr_score", "cc_score", "lr_score", "gra_score"]))
INPUTS = {
    "labels": SNAPSHOT / "final_feature_labels.csv",
    "old_profiles": SNAPSHOT / "criterion_profile_records.csv",
    "metadata": Path("data/ielts_writing_seed/essay_prompt_metadata/v4/essay_prompt_metadata.csv"),
    "corpus": Path("data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv"),
    "schema": Path("resources/schemas/band_feature_schema/v2/feature_levels.csv"),
    "exclusions": Path("resources/schemas/prompt_quality/v1/canonical_prompt_exclusions.csv"),
    "notes": Path("experiments/reviewer_note_coding/v2/reviewer_note_final_review_1023.csv"),
    "decisions": Path("docs/research/05_THESIS_LOG_AND_DECISION_REGISTER.md"),
}
RAW_FILES = [Path(f"data/ielts_writing_seed/human_review/review_{criterion}.csv") for criterion in FEATURES]
ALL_FEATURES = [f for fs in FEATURES.values() for f in fs]
THRESHOLD = 3  # Continuity with final_snapshot_v1, not a statistical confidence bound.


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if any(not value for value in key) or key in result:
            raise ValueError(f"Missing/duplicate key {fields}: {key}")
        result[key] = row
    return result


def band(value):
    number = Decimal(value)
    if not number.is_finite() or not 0 <= number <= 9 or number * 2 != int(number * 2):
        raise ValueError(f"Invalid band: {value}")
    return format(number.normalize(), "f")


def stable_id(prefix, values):
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return prefix + hashlib.sha256(payload.encode()).hexdigest()[:16]


def evidence_status(count):
    return "observed" if count >= THRESHOLD else "observed_thin"


def profile_key(criterion, criterion_band, levels):
    return criterion, band(criterion_band), tuple(levels)


def context_key(record):
    return tuple(record[k] for k in (
        "profile_id", "prompt_question_type", "source_code", "evidence_tier", "criterion_scale"
    ))


def selection_flags(record_id, meta, excluded, missing, criterion=None):
    flags = []
    if missing:
        flags.append("incomplete_17_feature_seed")
    if meta["underlength_flag"].lower() == "true":
        flags.append("underlength_case")
    if meta["off_topic_flag"].lower() == "true":
        flags.append("off_topic_case")
    if meta["canonical_prompt_id"] in excluded:
        flags.append("excluded_prompt")
    if not all(meta[k] for k in ("canonical_prompt", "prompt_question_type", "prompt_required_tasks")):
        flags.append("missing_prompt_condition")
    if meta["feature_extraction_status"] != "eligible":
        flags.append("source_ineligible")
    if meta["authorship_type"] != "learner_essay":
        flags.append("nonlearner_reference")
    if record_id == "MS_47" and criterion in (None, "task_response"):
        flags.append("unresolved_TR5_D12")
    return flags


def load_inputs():
    data = {k: read_csv(ROOT / p) for k, p in INPUTS.items() if p.suffix == ".csv"}
    labels = indexed(data["labels"], ["record_id", "feature_id"])
    raw = []
    for path in RAW_FILES:
        raw.extend({k: (v or "").strip() for k, v in r.items()}
                   for r in read_csv(ROOT / path) if (r.get("record_id") or "").strip())
    raw_index = indexed(raw, ["record_id", "feature_id"])
    if set(raw_index) != set(labels):
        raise ValueError("Snapshot keys differ from raw human review")
    for key, row in labels.items():
        for field in row:
            if field != "source_file" and row[field].strip() != raw_index[key].get(field, ""):
                raise ValueError(f"Snapshot/raw mismatch: {key}/{field}")
    schema = indexed(data["schema"], ["feature_id", "level_ordinal"])
    for key, row in labels.items():
        if row["feature_id"] not in FEATURES.get(row["criterion"], []):
            raise ValueError(f"Invalid criterion/feature: {key}")
        if (row["feature_id"], row["final_level"]) not in schema:
            raise ValueError(f"Level outside feature-specific schema: {key}")
    notes = indexed(data["notes"], ["record_id", "feature_id"])
    for key, note in notes.items():
        if key not in labels or any(note[f] != labels[key][f] for f in (
            "criterion", "final_level", "llm_level", "reviewer_note"
        )):
            raise ValueError(f"Reviewer-note join mismatch: {key}")
    data["labels_by_key"], data["schema_by_key"], data["notes_by_key"] = labels, schema, notes
    data["meta_by_id"] = {k[0]: v for k, v in indexed(data["metadata"], ["record_id"]).items()}
    data["corpus_by_id"] = {k[0]: v for k, v in indexed(data["corpus"], ["record_id"]).items()}
    return data


def build(data):
    records, seeds, issues = [], [], []
    labels, schema, notes = (data[k] for k in ("labels_by_key", "schema_by_key", "notes_by_key"))
    excluded = {r["canonical_prompt_id"] for r in data["exclusions"] if r["exclusion_status"] == "exclude"}
    by_record = defaultdict(dict)
    for (rid, feature), row in labels.items():
        by_record[rid][feature] = row
    for rid, feature_rows in sorted(by_record.items()):
        meta, corpus = data["meta_by_id"][rid], data["corpus_by_id"][rid]
        for field in [*BAND_FIELDS.values(), "prompt_id", "word_count", "authorship_type", "evidence_tier"]:
            if meta[field] != corpus[field]:
                raise ValueError(f"Metadata/corpus mismatch: {rid}/{field}")
        missing = [f for f in ALL_FEATURES if f not in feature_rows]
        if missing and not (missing == FEATURES["task_response"] and meta["tr_eligible"].lower() == "false"):
            raise ValueError(f"Unexplained missing features: {rid}/{missing}")
        flags = selection_flags(rid, meta, excluded, missing)
        for flag in flags:
            issues.append({"record_id": rid, "issue": flag, "missing_features": ";".join(missing),
                           "action": "Preserve source; review applicability before target-card selection"})
        seed = {
            "seed_id": f"SEED_{rid}", "record_id": rid,
            "complete_17_features": not missing, "missing_features": missing,
            "selection_status": "needs_case_review" if flags else "candidate_for_target_card",
            "selection_flags": flags,
            "prompt": {k: meta[k] for k in ("prompt_id", "canonical_prompt_id", "canonical_prompt",
                       "prompt_question_type", "prompt_required_tasks", "prompt_stance_requirement",
                       "prompt_primary_topic", "prompt_review_decision")},
            "original_prompt": corpus["prompt"], "essay": corpus["essay"],
            "bands": {c: band(meta[f]) for c, f in BAND_FIELDS.items()},
            "overall_band": band(corpus["band_exact"]),
            "provenance": {k: corpus[k] for k in ("source_code", "source_file", "source_row", "authorship_type",
                           "evidence_tier", "feature_use_role", "criterion_scale", "score_source",
                           "score_verification_status", "word_count", "underlength_flag")},
            "profile_ids": {}, "final_levels": {}, "feature_evidence": {},
        }
        for feature in ALL_FEATURES:
            if feature not in feature_rows:
                continue
            row = feature_rows[feature]
            definition = schema[(feature, row["final_level"])]
            note = notes.get((rid, feature))
            seed["final_levels"][feature] = int(row["final_level"])
            seed["feature_evidence"][feature] = {
                **{k: row[k] for k in ("final_level", "llm_level", "agreement", "llm_quote", "quote_placement",
                                      "reviewer_note", "note_origin", "human_confirmed", "reviewed_at", "source_file")},
                "level_definition": {k: definition[k] for k in ("level_label", "polarity", "observable_test",
                                          "controllable_test", "descriptor_ids")},
                "quote_is_exact_substring": bool(row["llm_quote"]) and row["llm_quote"] in corpus["essay"],
                "reviewed_note_reference": None if not note else {
                    "key": [rid, feature], "source": str(INPUTS["notes"]),
                    **{k: note[k] for k in ("final_issue_code", "final_subtype", "final_taxonomy_status", "human_verified_coding")},
                },
            }
        for criterion, feature_order in FEATURES.items():
            if any(f not in feature_rows for f in feature_order):
                continue
            if criterion == "task_response" and meta["tr_eligible"].lower() != "true":
                raise ValueError(f"TR labels on ineligible record: {rid}")
            levels = [int(feature_rows[f]["final_level"]) for f in feature_order]
            key = profile_key(criterion, meta[BAND_FIELDS[criterion]], levels)
            pid = stable_id("CP_", key)
            seed["profile_ids"][criterion] = pid
            cflags = selection_flags(rid, meta, excluded, [], criterion)
            row = {
                "profile_id": pid, "record_id": rid, "criterion": criterion, "criterion_band": key[1],
                "feature_order": ";".join(feature_order), "profile_tuple": "(" + ",".join(map(str, levels)) + ")",
                "overall_band": seed["overall_band"],
                **{k: meta[k] for k in ("prompt_id", "canonical_prompt_id", "prompt_question_type", "prompt_primary_topic",
                    "prompt_required_tasks", "prompt_stance_requirement", "source_code", "authorship_type",
                    "evidence_tier", "feature_use_role", "criterion_scale", "word_count", "underlength_flag", "off_topic_flag")},
                "selection_status": "needs_case_review" if cflags else "candidate_for_target_card",
                "selection_flags": ";".join(cflags), "seed_id": seed["seed_id"],
            }
            row["context_id"] = stable_id("CTX_", context_key(row))
            records.append(row)
        seeds.append(seed)

    groups, contexts = defaultdict(list), defaultdict(list)
    for row in records:
        groups[row["profile_id"]].append(row)
        contexts[row["context_id"]].append(row)
    summaries = []
    for pid, members in sorted(groups.items()):
        first = members[0]
        summaries.append({
            **{k: first[k] for k in ("profile_id", "criterion", "criterion_band", "feature_order", "profile_tuple")},
            "record_count": len(members), "evidence_status": evidence_status(len(members)),
            "distinct_prompt_count": len({m["canonical_prompt_id"] for m in members}),
            "distinct_source_count": len({m["source_code"] for m in members}),
            "candidate_record_count": sum(m["selection_status"] == "candidate_for_target_card" for m in members),
            "record_ids": ";".join(m["record_id"] for m in members),
            **{k + "s": ";".join(sorted({m[k] for m in members})) for k in (
                "overall_band", "prompt_question_type", "source_code", "evidence_tier", "criterion_scale")},
        })
    context_summaries = []
    for cid, members in sorted(contexts.items()):
        context_summaries.append({
            **{k: members[0][k] for k in ("context_id", "profile_id", "criterion", "criterion_band", "profile_tuple",
                "prompt_question_type", "source_code", "evidence_tier", "criterion_scale")},
            "record_count": len(members), "evidence_status": evidence_status(len(members)),
            "distinct_prompt_count": len({m["canonical_prompt_id"] for m in members}),
            "record_ids": ";".join(m["record_id"] for m in members),
        })
    for row in records:
        for scope, group in (("profile", groups[row["profile_id"]]), ("context", contexts[row["context_id"]])):
            row[f"{scope}_record_count"] = len(group)
            row[f"{scope}_evidence_status"] = evidence_status(len(group))
    # Full 17-feature evidence is counted jointly, including all four bands and overall.
    full_groups = Counter(
        (tuple(s["final_levels"].get(f) for f in ALL_FEATURES), tuple(s["bands"].values()), s["overall_band"])
        for s in seeds if s["complete_17_features"]
    )
    for seed in seeds:
        full_key = (tuple(seed["final_levels"].get(f) for f in ALL_FEATURES), tuple(seed["bands"].values()), seed["overall_band"])
        seed["full_profile_record_count"] = full_groups[full_key] if seed["complete_17_features"] else 0
        seed["full_profile_evidence_status"] = evidence_status(full_groups[full_key]) if seed["complete_17_features"] else "incomplete"
    old = {(r["record_id"], r["criterion"]): (band(r["criterion_band"]), r["profile_tuple"])
           for r in data["old_profiles"]}
    new = {(r["record_id"], r["criterion"]): (r["criterion_band"], r["profile_tuple"]) for r in records}
    if old != new:
        raise ValueError("Existing snapshot profiles differ from rebuilt profiles")
    return records, summaries, context_summaries, seeds, issues


def write_csv(path, rows, empty_fields=()):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else empty_fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / PROFILE_OUTPUT)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Output directory must be new or empty; preserve prior snapshots")
    input_paths = [*INPUTS.values(), *RAW_FILES, Path(__file__).resolve().relative_to(ROOT)]
    source_hashes = {str(p): sha256(ROOT / p) for p in input_paths}
    data = load_inputs()
    records, profiles, contexts, seeds, issues = build(data)
    # Refuse a build if an input was edited while it was being read.
    if source_hashes != {str(p): sha256(ROOT / p) for p in input_paths}:
        raise ValueError("Inputs changed during build")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("criterion_profile_records", records), ("criterion_profiles", profiles),
                       ("profile_contexts", contexts), ("selection_cautions", issues)):
        write_csv(out / f"{name}.csv", rows, ["record_id", "issue", "missing_features", "action"])
    with (out / "essay_seeds.jsonl").open("w", encoding="utf-8") as handle:
        for seed in seeds:
            handle.write(json.dumps(seed, ensure_ascii=False) + "\n")
    coverage = []
    for criterion in FEATURES:
        for b in sorted({r["criterion_band"] for r in records if r["criterion"] == criterion}, key=Decimal):
            rs = [r for r in records if r["criterion"] == criterion and r["criterion_band"] == b]
            ps = [p for p in profiles if p["criterion"] == criterion and p["criterion_band"] == b]
            coverage.append({"criterion": criterion, "criterion_band": b, "record_count": len(rs),
                "profile_count": len(ps), "observed_profiles": sum(p["evidence_status"] == "observed" for p in ps),
                "observed_thin_profiles": sum(p["evidence_status"] == "observed_thin" for p in ps),
                "candidate_record_count": sum(r["selection_status"] == "candidate_for_target_card" for r in rs)})
    write_csv(out / "coverage_by_band.csv", coverage)
    metrics = {
        "label_count": len(data["labels"]), "essay_count": len(seeds),
        "complete_17_feature_seeds": sum(s["complete_17_features"] for s in seeds),
        "candidate_full_seeds": sum(s["selection_status"] == "candidate_for_target_card" for s in seeds),
        "criterion_records": len(records), "criterion_profiles": len(profiles),
        "profile_evidence": dict(Counter(p["evidence_status"] for p in profiles)),
        "context_profiles": len(contexts), "context_evidence": dict(Counter(p["evidence_status"] for p in contexts)),
        "full_seed_evidence": dict(Counter(s["full_profile_evidence_status"] for s in seeds)),
        "selection_cautions": dict(Counter(i["issue"] for i in issues)),
    }
    report = ["# Profile library v1", "", "Ngày tạo: 01/10/2026. Nguồn: final_snapshot_v1 + metadata v4 + frozen corpus v3.", "",
        f"**{len(profiles)} profile theo criterion band**, từ {len(records)} criterion records của {len(seeds)} bài đã review.",
        f"Có **{metrics['complete_17_feature_seeds']} bài đủ 17 features**; {metrics['candidate_full_seeds']} bài không có cờ hạn chế trong bộ lọc v1, có thể đưa vào bước lập target card.", "",
        "| Criterion | Records | Profiles | observed | observed_thin |", "|---|---:|---:|---:|---:|"]
    for criterion in FEATURES:
        ps = [p for p in profiles if p["criterion"] == criterion]
        report.append(f"| {criterion} | {sum(r['criterion'] == criterion for r in records)} | {len(ps)} | "
                      f"{sum(p['evidence_status'] == 'observed' for p in ps)} | {sum(p['evidence_status'] == 'observed_thin' for p in ps)} |")
    report += ["", "## Cách sử dụng", "",
        "1. Lọc `criterion_profiles.csv` theo criterion và criterion_band; tra `record_ids` và số prompt/source khác nhau.",
        "2. Mở `criterion_profile_records.csv` để xem bài nguồn, ngữ cảnh và cờ lựa chọn. Đối chiếu `profile_contexts.csv` trước khi chuyển sang loại đề/source cụ thể.",
        "3. Chọn một `record_id` trong `essay_seeds.jsonl` để lấy nguyên văn đề, bài nguồn, đủ vector feature và evidence. Không ghép bốn criterion tuples từ bốn bài rồi gọi tổ hợp đó là observed.",
        "4. Đọc lại evidence của seed và chọn controls từ CSV review cuối ở bước target card; library chưa chọn control hay phê duyệt generation.", "",
        "## Quy tắc và giới hạn", "",
        "- Chỉ dùng final_level, kiểm tra từng giá trị theo schema v2 và đối chiếu bốn CSV review gốc. Không lấy trung bình features để suy ra band; giữ nguyên half bands.",
        "- `observed`: ít nhất 3 record khớp tuple trong cùng criterion band; dưới 3 là `observed_thin`. Đây là ngưỡng mô tả kế thừa, không chứng minh tính đại diện hay độ tin cậy thống kê.",
        "- Context = profile + question type + source_code + evidence_tier + criterion_scale. Nhãn context được đếm riêng, không kế thừa nhãn pooled. Đây chưa phải exact-prompt evidence; dùng canonical_prompt_id ở bảng records nếu cần điều kiện đúng một đề.",
        "- Số record là số bài, không phải số nguồn độc lập; có thêm số canonical prompts và sources khác nhau. Corpus này chỉ có learner tier 1 trong tập đã review.",
        "- Mỗi full seed giữ tuple 17 chiều của chính một bài. Full-profile count đòi hỏi cùng 17 levels, bốn criterion bands và overall band; không kế thừa số đếm từ criterion profiles.",
        "- 5 bài thiếu TR do tr_eligible=False giữ 12 features, không điền mức giả. MS_47/TR5 giữ final=1 và cờ unresolved_TR5_D12; chỉ profile TR và full seed chịu cờ mâu thuẫn này.",
        "- Underlength/off-topic vẫn là bằng chứng quan sát. Bộ lọc candidate v1 chỉ phân luồng seed thông thường và ca cần cân nhắc; không loại các bài này khỏi số đếm profile và không tự phê duyệt target.",
        "- `llm_quote` là evidence do máy đề xuất; giữ `quote_placement` của review. `quote_is_exact_substring` chỉ là kiểm tra chuỗi, không xác nhận quote hỗ trợ final_level. Khi `does_not_support`, cần chọn lại evidence trước khi dùng target card.",
        "- Liên kết reviewer notes giữ taxonomy status, kể cả candidate/outside-registry; human verification không tự biến chúng thành official. Không copy controls vào target hay mở codebook mới ở bước này.",
        "- Metadata v4 còn trường corpus_snapshot lịch sử ghi v2. Nguồn corpus thực tế của build là file frozen v3, được khóa bằng SHA-256 trong manifest.", "",
        "## File và tái lập", "",
        "- `criterion_profiles.csv`: một dòng mỗi criterion-band-tuple, ID ổn định và các số đếm có provenance.",
        "- `criterion_profile_records.csv`: liên kết profile/context với từng bài nguồn và seed.",
        "- `profile_contexts.csv`: tần suất tuple theo ngữ cảnh, độc lập với số đếm pooled.",
        "- `essay_seeds.jsonl`: một JSON mỗi bài; giữ prompt, essay, levels, định nghĩa, evidence và nguồn review.",
        "- `coverage_by_band.csv`: độ phủ theo criterion band; `selection_cautions.csv`: cờ cần cân nhắc.",
        "- `manifest.json`: policy, metrics, kiểm tra và SHA-256 đầu vào/đầu ra; `CHECKSUMS_SHA256.txt`: kiểm tra file giao.", "",
        "```bash", "python3 scripts/ielts_writing_seed/band_features/build_profile_library.py --output-dir /private/tmp/profile_library_check", "```", "",
        "Builder từ chối ghi vào thư mục đã có nội dung. Đối chiếu checksum các file dữ liệu để xác nhận tái lập; timestamp manifest thay đổi theo lần chạy.", ""]
    (out / "README.md").write_text("\n".join(report), encoding="utf-8")
    manifest = {
        "library_id": "profile_library_v1", "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": source_hashes, "metrics": metrics,
        "policy": {"observed_minimum_records": THRESHOLD, "feature_order": FEATURES,
                   "pooled_key": ["criterion", "criterion_band", "joint_tuple"],
                   "context_key": ["profile_id", "prompt_question_type", "source_code", "evidence_tier", "criterion_scale"],
                   "selection_filter_version": "conservative_seed_screen_v1", "target_cards_approved": False},
        "checks": {"raw_review_matches_snapshot": True, "feature_specific_levels_valid": True,
                   "unique_keys": True, "metadata_corpus_join_matches": True,
                   "legacy_profiles_unchanged": True, "note_links_match_labels": True,
                   "missing_features_explained": True, "inputs_unchanged_during_build": True},
        "outputs_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "CHECKSUMS_SHA256.txt").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
