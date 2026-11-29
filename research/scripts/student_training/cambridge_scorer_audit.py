"""Blind external scale audit with the frozen production protocol."""
import argparse
from hashlib import sha256
import json
import random
from statistics import mean
import sys

from scripts.mass import gemini_batch
from scripts.mass.scoring import ScoringBatch
from scripts.shared import file_io as io
from scripts.synthetic_generation import route_mass_scorer_pair as pair
from scripts.student_training.defence_metrics import OUTPUT, cambridge, metrics

BASE = OUTPUT / "cambridge52"
IDS = tuple(f"X{i:03d}" for i in range(1, 53))
SPEC = ScoringBatch(BASE / "source", BASE / "scoring", "ielts-scale52", IDS,
                    protocol_name="TASK2_PROTOCOL.txt", exported_protocol=None)
freeze = gemini_batch.routing._freeze_files
pretty = gemini_batch.routing._json


def source(prepare=False):
    rows = sorted(cambridge(), key=lambda r: sha256(("scale52-v1/" + r["id"]).encode()).digest())
    mapping = {rid: r["id"] for rid, r in zip(IDS, rows, strict=True)}
    blind = [{"review_id": rid, "prompt": row["prompt"], "essay": row["essay"]}
             for rid, row in zip(IDS, rows, strict=True)]
    if not prepare and not (SPEC.source / "export_manifest.json").exists():
        raise ValueError("Run prepare first")
    freeze(SPEC.source, {"blind/scoring_inputs.jsonl": gemini_batch.n92.lines(blind),
                         "crosswalk_PRIVATE.json": pretty(mapping)}, "export_manifest.json")
    return mapping


def ci(values):
    rng = random.Random(32052)
    simulated = sorted(mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [simulated[124], simulated[4874]]


def report(rows):
    groups = {"all": rows, "published_4_to_6": [r for r in rows if r["published"] <= 6],
              "published_6_5_to_8": [r for r in rows if r["published"] >= 6.5],
              "below_referral_threshold": [r for r in rows if not r["referral_fields"]],
              "referred": [r for r in rows if r["referral_fields"]]}
    output = {}
    for group, records in groups.items():
        g = [r["published"] for r in records]
        summary = {"n": len(g)}
        if records:
            for model in ("gemini", "claude"):
                for field in ("overall", "raw_mean"):
                    pred = [r[model][field] for r in records]
                    res = metrics(g, pred)
                    if field == "overall":
                        err = [p-y for p, y in zip(pred, g)]
                        res["bias_ci95"] = ci(err)
                        res["mae_ci95"] = ci(list(map(abs, err)))
                        res["abs_error_at_least_one"] = sum(abs(x) >= 1 for x in err)
                    summary[f"{model}_{field}"] = res
            diff = [abs(r["gemini"]["overall"]-r["published"])-abs(r["claude"]["overall"]-r["published"])
                    for r in records]
            summary["gemini_minus_claude_mae"] = {"estimate": mean(diff), "paired_ci95": ci(diff)}
        output[group] = summary
    return output


def analyze():
    mapping = source()
    rows, _, digest = SPEC.packet(SPEC.run)
    claude, returns = pair.read_claude_returns(SPEC.run, list(rows.values()))
    path = SPEC.run / "batch_history.json"
    if not path.exists() or set(claude) != set(IDS):
        raise ValueError(f"Both complete sets must be available before unblinding (Claude {len(claude)}/52).")
    history = io.read_json(path)
    if history["requests_sha256"] != digest:
        raise ValueError("Mismatched Gemini packet")
    gemini, errors = gemini_batch.snapshot(SPEC.run, rows, history["jobs"])
    if set(gemini) != set(IDS) or errors:
        raise ValueError(f"Gemini has {len(gemini)}/52 validated results.")
    scores = {rid: pair.compare_scores(claude[rid], gemini[rid]["scores"]) for rid in IDS}
    for result in scores.values():
        for model in ("gemini", "claude"):
            result[model]["raw_mean"] = mean(result[model][k] for k in pair.CRITERIA)
    lock = {"request_sha256": digest, "claude_return_hashes": returns,
            "claude_settings": "Operator-confirmed Opus 5.5 High, GUI, memory off, one chat per group",
            "gemini_versions": sorted({v["model_version"] for v in gemini.values()}), "scores": scores}
    freeze(BASE / "score_lock", {"scores_PRIVATE.json": pretty(lock)}, "manifest.json")
    key = {r["id"]: r["overall"] for r in cambridge(key=True)}
    results = [{"review_id": rid, "id": mapping[rid], "published": key[mapping[rid]], **scores[rid]} for rid in IDS]
    summaries = report(results)
    freeze(BASE / "analysis", {"matched_PRIVATE.jsonl": gemini_batch.n92.lines(results),
           "summary.json": pretty(summaries)}, "manifest.json")
    print(f"Published overall compared on 52 scripts. Referred: {summaries['referred']['n']}/52.")
    print(BASE / "analysis/summary.json")


def main():
    args = sys.argv[1:]
    if args[:1] == ["analyze"]:
        cli = argparse.ArgumentParser(description="Freeze validated model scores, then open the overall key.")
        cli.add_argument("--confirm-claude-settings", required=True, action="store_true",
                         help="Opus 5.5 High GUI, memory off, three separate chats with one group each")
        cli.parse_args(args[1:])
        analyze()
        return
    if args[:1] == ["prepare"]:
        source(prepare=True)
        (SPEC.run / "claude_returns").mkdir(parents=True, exist_ok=True)
    gemini_batch.main(run=SPEC.run, packet_loader=SPEC.packet, display_prefix=SPEC.display_prefix,
                      argv=args, description=__doc__ + " Additional offline action: analyze --confirm-claude-settings.")


if __name__ == "__main__":
    main()
