"""Offline screening, blinded examiner sampling and label export for the mass pilot."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import math
import re
import statistics

from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text, read_csv, read_json
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation.compare_three_graders import CRITERIA, half_band, stable_hash

SCREEN_FIELDS = ("review_id", "naturalness", "decision", "reason")
EXAMINER_FIELDS = ("review_id", *CRITERIA, "naturalness", "decision", "reason")
PLAUSIBLE = {"Natural", "Fairly natural"}
NATURALNESS = PLAUSIBLE | {"Slightly forced", "Clearly forced", "Forced"}


def packet(title, instructions, ids, rows):
    parts = [f"# {title}", instructions]
    for rid in ids:
        row = rows[rid]
        parts.extend([f"## {rid}", "**Question**", row["prompt"], "**Essay**", row["essay"]])
    return "\n\n".join(parts) + "\n"


def write_screen(run, rows):
    folder = run / "screen_BLIND"
    manifest = folder / "neutral_sha256.json"
    with exclusive_run_lock(manifest):
        if manifest.exists() and read_json(manifest) != stable_hash(rows):
            raise ValueError("Screen packet is for different essays")
        if not manifest.exists():
            atomic_write_text(folder / "Screen_EN.md", packet(
                "Naturalness screen · mass pilot",
                "For each essay, record Natural, Fairly natural, Slightly forced, or Clearly forced. "
                "Use pass for plausible learner writing with a meaningful response. Use review when naturalness, "
                "prompt copying, integrity or interpretability needs a closer look. Use exclude for clearly unusable "
                "responses and record specific evidence. Keep language proficiency and naturalness separate. "
                "Fill a copy of screen_template.csv and retain the review IDs.",
                rows, rows,
            ))
            atomic_write_csv(folder / "screen_template.csv", ({"review_id": rid} for rid in rows), SCREEN_FIELDS)
            atomic_write_json(manifest, stable_hash(rows))
    print(f"Blind naturalness material: {folder}")


def read_review(path, ids, *, scoring=False):
    fields = EXAMINER_FIELDS if scoring else SCREEN_FIELDS
    decisions = {"accept", "exclude"} if scoring else {"pass", "review", "exclude"}
    entries = {}
    for row in read_csv(path):
        rid = row.get("review_id")
        if set(row) != set(fields) or rid in entries or rid not in ids:
            raise ValueError(f"{path.name}: unexpected fields, duplicate or unknown ID {rid}")
        row = {key: (value or "").strip() for key, value in row.items()}
        if row["naturalness"] not in NATURALNESS or row["decision"] not in decisions:
            raise ValueError(f"{rid}: invalid naturalness category or decision")
        if row["decision"] in {"pass", "accept"} and row["naturalness"] not in PLAUSIBLE:
            raise ValueError(f"{rid}: an accepted essay must have a plausible voice")
        if row["decision"] != "pass" and not row["reason"]:
            raise ValueError(f"{rid}: provide review evidence or reason")
        if scoring:
            scores = {c: float(row[c]) for c in CRITERIA}
            if any(not math.isfinite(v) or not 0 <= v <= 9 or 2 * v != int(2 * v) for v in scores.values()):
                raise ValueError(f"{rid}: criterion scores must be on the 0–9 half-band scale")
            row["scores"] = scores
        entries[rid] = row
    if set(entries) != set(ids):
        raise ValueError(f"{path.name} missing IDs: {sorted(set(ids) - set(entries))}")
    return entries


def words(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def textual_flags(rows):
    flags = {rid: [] for rid in rows}
    tokens = {rid: words(row["essay"]) for rid, row in rows.items()}
    shingles = {rid: set(zip(*(ts[i:] for i in range(5)))) for rid, ts in tokens.items()}
    seen = []
    for rid, row in rows.items():
        count = len(row["essay"].split())
        if not 250 <= count <= 330:
            flags[rid].append("word_count_outside_250_330")
        prompt = words(row["prompt"])
        span = SequenceMatcher(None, prompt, tokens[rid], autojunk=False).find_longest_match().size
        if span >= 12:
            flags[rid].append("possible_prompt_copy")
        for earlier in seen:
            if tokens[rid] and tokens[rid] == tokens[earlier]:
                flags[rid].append(f"exact_duplicate:{earlier}")
                flags[earlier].append(f"exact_duplicate:{rid}")
            elif shingles[rid] and shingles[earlier]:
                a, b = shingles[rid], shingles[earlier]
                if len(a & b) / len(a | b) >= .70:
                    flags[rid].append(f"near_duplicate:{earlier}")
                    flags[earlier].append(f"near_duplicate:{rid}")
        seen.append(rid)
    return flags


def middle_bin(value):
    if value < 6:
        return "(4.5, 6)"
    if value < 7:
        return "[6, 7)"
    return "[7, 8)"


def in_middle(value):
    return 4.5 < value < 8


def select_audit(plan, rows, labels, screen):
    flags, strata = textual_flags(rows), defaultdict(list)
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    decisions = {}
    for rid, row in rows.items():
        job = jobs[rid]
        claude, jev = (labels[s][rid] for s in ("claude", "jev"))
        if any(l["input_sha256"] != stable_hash(row) for l in (claude, jev)):
            raise ValueError(f"Scorer input differs from generated essay: {rid}")
        reasons = flags[rid]
        for name, value in (("target", job["target_band"]), ("claude", claude["task2_mean_raw"]),
                            ("jev", jev["task2_mean_raw"])):
            if not in_middle(value):
                reasons.append(f"{name}_boundary")
        if any(abs(claude["scores"][c] - jev["scores"][c]) >= 1 - 1e-9 for c in CRITERIA):
            reasons.append("scorer_criterion_gap_at_least_1")
        if claude["needs_adjudication"]:
            reasons.append("claude_adjudication")
        if claude["naturalness"] not in PLAUSIBLE:
            reasons.append("claude_naturalness")
        if screen[rid]["decision"] != "pass":
            reasons.append("human_screen_flag")
        group = (job["arm"], middle_bin(claude["task2_mean_raw"]))
        decisions[rid] = {"reasons": reasons, "route": "required" if reasons else "unflagged"}
        if not reasons:
            strata[group].append(rid)
    for group, ids in strata.items():
        n = math.ceil(len(ids) / 5)
        # Rank by a fixed seeded digest so reruns and input iteration order do not change the sample.
        ranked = sorted(ids, key=lambda rid: stable_hash([plan["seed"], "audit", group, rid]))
        for rid in ranked[:n]:
            decisions[rid].update(route="random", sampling_probability=n / len(ids), stratum=list(group))
    return decisions


def write_audit(run, plan, rows, labels, screen_path):
    if read_json(run / "screen_BLIND/neutral_sha256.json") != stable_hash(rows):
        raise ValueError("Screen corresponds to different essays")
    screen = read_review(screen_path, rows)
    decisions = select_audit(plan, rows, labels, screen)
    ids = [rid for rid, info in decisions.items() if info["route"] != "unflagged"]
    snapshot = {"neutral_sha256": stable_hash(rows), "labels_sha256": stable_hash(labels),
                "plan_sha256": stable_hash(plan), "screen": screen, "decisions": decisions}
    folder = run / "examiner_BLIND"
    manifest = run / "routing_PRIVATE.json"
    with exclusive_run_lock(manifest):
        if manifest.exists() and read_json(manifest) != snapshot:
            raise ValueError("A different examiner sample has already been frozen for this run")
        if not manifest.exists():
            atomic_write_text(folder / "Examiner_Review_EN.md", packet(
                "Examiner review · mass pilot",
                "Score TR, CC, LR and GRA separately using the official Writing Task 2 descriptors. "
                "Independently assess naturalness using the same four categories as the screen. "
                "Use accept for a credible, usable response or exclude for an unusable response. "
                "Explain the decision with evidence, including confirmed substantial prompt copying or duplication. "
                "Length is context for judgment and does not trigger "
                "an invented score deduction. Complete and lock a copy of examiner_template.csv before unblinding.",
                ids, rows,
            ))
            atomic_write_csv(folder / "examiner_template.csv", ({"review_id": rid} for rid in ids), EXAMINER_FIELDS)
            atomic_write_json(manifest, snapshot)
    print(f"Examiner packet: {len(ids)} essays at {folder}. Keep {manifest.name} private.")


def summarize(run, plan, rows, labels, examiner_path, review_metadata):
    manifest = read_json(run / "routing_PRIVATE.json")
    inputs = {"neutral_sha256": rows, "labels_sha256": labels, "plan_sha256": plan}
    if any(manifest[key] != stable_hash(value) for key, value in inputs.items()):
        raise ValueError("Frozen examiner routing inputs changed")
    route = manifest["decisions"]
    if route != select_audit(plan, rows, labels, manifest["screen"]):
        raise ValueError("Frozen examiner routing decisions changed")
    examiner = read_review(examiner_path, {rid for rid, x in route.items() if x["route"] != "unflagged"},
                           scoring=True)
    snapshot_path = run / "examiner_scores_PRIVATE.json"
    frozen_review = {"review_metadata": review_metadata, "scores": examiner}
    with exclusive_run_lock(snapshot_path):
        if snapshot_path.exists() and read_json(snapshot_path) != frozen_review:
            raise ValueError("Examiner scores were already locked for this run")
        if not snapshot_path.exists():
            atomic_write_json(snapshot_path, frozen_review)
        export_summary(run, plan, rows, labels, manifest, examiner)


def export_summary(run, plan, rows, labels, snapshot, examiner):
    route, screen = snapshot["decisions"], snapshot["screen"]
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    records = []
    for rid, row in rows.items():
        human = examiner.get(rid)
        claude, jev = (labels[s][rid] for s in ("claude", "jev"))
        chosen = human or screen[rid]
        exact_duplicate = any(x.startswith("exact_duplicate:") for x in route[rid]["reasons"])
        eligible = chosen["decision"] in {"pass", "accept"} and not exact_duplicate
        scores = human["scores"] if human else claude["scores"]
        mean = statistics.mean(scores.values())
        job = jobs[rid]
        records.append({
            **row, "pair_id": job["pair_id"], "question_id": job["question_id"], "arm": job["arm"],
            "generator": plan["generator"]["model"], "prompt_family": job["prompt_family"],
            "target_band_metadata": job["target_band"], "automated_scores": {"claude": claude, "jev": jev},
            "human_scores": human["scores"] if human else None, "label_source": "examiner" if human else "claude",
            "component_scores": scores, "task2_mean_raw": mean, "task2_half_band": half_band(mean),
            "naturalness": chosen["naturalness"], "screen": screen[rid], "audit": route[rid],
            "examiner_decision": human["decision"] if human else None,
            "word_count": len(row["essay"].split()), "eligible_in_pilot": eligible,
            "exclusion_reason": ("exact_duplicate" if exact_duplicate else chosen["reason"]) if not eligible else None,
        })
    arms = {}
    for arm in ("B", "C"):
        group = [x for x in records if x["arm"] == arm]
        kept = [x for x in group if x["eligible_in_pilot"]]
        arms[arm] = {"total": len(group), "eligible": len(kept), "eligible_rate": len(kept) / len(group),
                     "naturalness": dict(Counter(x["naturalness"] for x in group)),
                     "retained_observed_bands": dict(Counter(str(x["task2_half_band"]) for x in kept)),
                     "label_sources_retained": dict(Counter(x["label_source"] for x in kept)),
                     "human_audited": sum(x["human_scores"] is not None for x in group),
                     "target_mae_mixed_labels": statistics.mean(
                         abs(x["task2_mean_raw"] - x["target_band_metadata"]) for x in group),
                     "target_mae_human_only": statistics.mean(
                         abs(x["task2_mean_raw"] - x["target_band_metadata"]) for x in group if x["human_scores"]
                     ) if any(x["human_scores"] for x in group) else None}
    random_sample = [r for r in records if r["audit"]["route"] == "random"]
    failed = sum(not r["eligible_in_pilot"] for r in random_sample)
    middle = [r for r in records if r["human_scores"] and in_middle(r["task2_mean_raw"])]
    groups = {"all_audited": [r for r in records if r["human_scores"]], "examiner_middle": middle,
              "random_unflagged": random_sample}
    groups.update({f"arm_{arm}_audited": [r for r in groups["all_audited"] if r["arm"] == arm]
                   for arm in ("B", "C")})
    metrics = {}
    for group, cases in groups.items():
        metrics[group] = {"n": len(cases)}
        for scorer in ("claude", "jev"):
            errors = [r["automated_scores"][scorer]["task2_mean_raw"] - r["task2_mean_raw"] for r in cases]
            metrics[group][scorer] = {
                "mae": statistics.mean(map(abs, errors)) if errors else None,
                "bias": statistics.mean(errors) if errors else None,
                "criterion_mae": {c: statistics.mean(
                    abs(r["automated_scores"][scorer]["scores"][c] - r["human_scores"][c]) for r in cases
                ) if cases else None for c in CRITERIA},
            }
    gates = {
        "each_arm_retention_at_least_0.70": all(a["eligible_rate"] >= .70 for a in arms.values()),
        "random_exclusion_rate_at_most_0.10": (failed / len(random_sample) <= .10) if random_sample else None,
        "claude_middle_mae_at_most_0.50": metrics["examiner_middle"]["claude"]["mae"] <= .50 if middle else None,
    }
    report = {"arms": arms, "scorer_metrics": metrics, "random_excluded": failed, "gates": gates,
              "audit_routes": dict(Counter(x["audit"]["route"] for x in records)),
              "operational_result": "review_for_scaling" if all(gates.values()) else "hold_or_inconclusive"}
    atomic_write_text(run / "labels_PRIVATE.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    atomic_write_json(run / "pilot_metrics_PRIVATE.json", report)
    print(f"{report['operational_result']}: {run / 'pilot_metrics_PRIVATE.json'}")
