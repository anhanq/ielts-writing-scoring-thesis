#!/usr/bin/env python3
"""Reviewer-note candidate coding, rule v2 + evaluation against R1 + stratified sampling.

Why this script exists
----------------------
The v1 rule (``candidate_code`` in ``build_final_snapshot_and_profiles.py``) and the v1 audit
sample were audited by reviewer R1 (``reviewer_note_manual_audit_sample_R1_completed.csv``).
The audit found four problems:

1. TR1: the rule assigned ``missing_required_task`` from negation words even when the note
   states that every task was attempted (``Tasks 2/2 attempted``). Only 1 of 7 such guesses
   was confirmed.
2. LR4: the rule matched the words "memorised/template" without reading the negation around
   them, so notes that say "not a memorised chunk" were routed to ``possible_template_dependence``
   (8 of 17 confirmed). It also routed three level-raised rows to the false-positive bucket.
3. TR2/CC4: ``conclusion_only`` fired on "only ... conclusion" even when the stance is stated
   at the start (12 of 15 confirmed); CC4 fired ``unfinished_paragraph`` on any "fragment".
4. Sampling: the 30 out-of-pilot rows were the first 30 rows after sorting by ``feature_id``,
   so all of them were CC1. The other non-pilot features were never sampled.

This script does NOT overwrite anything in ``final_snapshot_v1`` (that snapshot and its hashes
are the audited baseline). It writes to ``experiments/reviewer_note_coding/v2/``.

Outputs
-------
- ``reviewer_note_coding_queue_v2.csv``      : the 1,023-row queue re-coded with rule v2.
- ``rule_v1_v2_vs_R1.csv``                    : per-row comparison of v1, v2 and R1 on the audit sample.
- ``reviewer_note_nonpilot_stratified_sample.csv`` : stratified random sample of the 13 non-pilot features.
- ``reviewer_note_pilot_holdout_sample.csv``  : in-pilot rows NOT in the R1 audit, for out-of-sample checks.
- ``reviewer_note_rule_v2_report.md`` / ``.json`` : evaluation, decisions, sampling design, hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "experiments/band_annotation/final_snapshot_v1"
OUT_DEFAULT = ROOT / "experiments/reviewer_note_coding/v2"

PILOT_FEATURES = ("TR1", "TR2", "CC4", "LR4")
TCG = "task_coverage_gap"
PDG = "position_development_gap"
PRF = "paragraph_role_failure"
TDA = "template_dependence_assessment"
OOS = "out_of_pilot_scope"
METHOD_V2 = "transparent_rule_assisted_candidate_v2"

# Rows whose notes were read (without labels) while writing the v2 cues; kept out of the hold-out.
DEVELOPMENT_PEEK_KEYS = {
    ("CHI_89", "TR2"), ("CHI_53", "TR2"), ("IA_32", "TR2"), ("CHI_84", "TR2"), ("MS_78", "TR2"), ("MS_128", "TR2"), ("IA_22", "TR2"), ("IA_27", "TR2"), ("MS_104", "TR2"), ("IA_15", "TR2"),
    ("MS_84", "CC4"), ("CHI_83", "CC4"), ("CHI_57", "CC4"), ("MS_43", "CC4"), ("CHI_30", "CC4"), ("MS_12", "CC4"), ("MS_13", "CC4"), ("MS_60", "CC4"), ("MS_99", "CC4"), ("MS_42", "CC4"),
    ("IA_4", "TR1"), ("IA_37", "TR1"), ("CHI_52", "TR1"), ("IA_7", "TR1"), ("MS_54", "TR1"), ("MS_19", "TR1"), ("MS_58", "TR1"), ("MS_8", "TR1"), ("MS_16", "TR1"),
}
MANUAL_FIELDS = ["manual_issue_code", "manual_subtype", "manual_generation_control", "manual_reviewer", "manual_reviewed_at"]


# ----------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def norm(note: str) -> str:
    """Lower-case and straighten quotes so cue patterns can use plain quotes."""
    t = note.lower()
    return t.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')


def strip_competing(t: str) -> str:
    """Drop clauses that discuss the rejected competing level or a borderline call.

    Those clauses quote descriptor wording for the level the reviewer did NOT choose
    (e.g. "Competing level 4 (incompletely addressed)"), which misled rule v1.
    """
    parts = re.split(r"(?<=[.;])\s+", t)
    return " ".join(p for p in parts if not re.search(r"\bcompeting\b|\bborderline\b", p))


def earliest(t: str, cue_sets):
    """Return (label, confidence, start, matched_text) of the earliest-matching cue.

    Tie-break: order of ``cue_sets``. The reviewer normally names the main mechanism first,
    so the first-mentioned cue is used as the candidate.
    """
    best = None
    for label, patterns, conf in cue_sets:
        for p in patterns:
            m = re.search(p, t)
            if m and (best is None or m.start() < best[2]):
                best = (label, conf, m.start(), m.group(0))
    return best


TASKS_RE = re.compile(r"tasks\s+(\d)\s*/\s*(\d)\s+attempted")


# ----------------------------------------------------------------------------- rule v2
def tr1_v2(t: str):
    """TR1: check the attempted-task count first; never assign 'missing' when k == n."""
    m = TASKS_RE.search(t)
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        if k < n:
            return TCG, "missing_required_task", "high", f"tasks {k}/{n}"
    s = strip_competing(t)
    answered = re.search(r"(prompt|question) is answered|answers the (prompt|question)", s)
    claim = re.search(r"misread|misunderst|reframes the prompt|never (engaged|engages|evaluated|evaluates|addresse[sd])|not engage\b|does not engage", s)
    if claim and not answered:
        return TCG, "prompt_claim_not_engaged", "medium", claim.group(0)
    inc = re.search(r"incompletely addressed|minimal way", s)
    if inc:
        return TCG, "incomplete_required_parts", "medium", inc.group(0)
    unev = re.search(r"unevenly|uneven\b|not evenly|more fully|thinner than", s)
    if unev:
        return TCG, "uneven_development", "medium", unev.group(0)
    thin = re.search(r"not '?sufficiently|'?sufficiently'? (is not met|does not|fits less)|treatment is (minimal|thin)|too slight|too thin|\bis thin\b|rather than '?appropriately addressed|main parts addressed'? rather than", s)
    distributive = re.search(r"each (view|side|part)\b[^.;]{0,25}\b(gets?|with|has) (one|two|a brief|only)\b|one idea per|per view|one advantage and one disadvantage|both (views|sides|parts) get (one|two)\b|each with (one|two) (brief |short )?(point|reason|idea)", s)
    if thin and distributive:
        return TCG, "candidate_all_parts_thin", "medium", f"{thin.group(0)} + {distributive.group(0)}"
    if thin:
        return TCG, "uneven_development", "low", thin.group(0)
    return TCG, "unclassified_within_TR1", "low", ""


TR2_EARLY = (r"stated (in|at) (¶1|the intro|the start|the opening|the introduction)|stated (clearly )?¶1|stated up front|stated and restated|\brestated\b"
             r"|relevant and sustained|\bsustained\b|position is clear at|clear at the start|(position|stance) stated ¶")
TR2_CONCLUSION_ONLY = (
    r"(position|stance|opinion|judgement|preference|view|leaning)[^.;]{0,80}\b(only|first|surfaces|appears)\b[^.;]{0,40}"
    r"(conclusion|final paragraph|last sentence|last clause|last line|\bend\b|¶4|closing)"
    r"|\b(only|first) (in|at) the (conclusion|final|last|end)\b"
    r"|only '?(stance|position)'?[^.;]{0,40}(final|last|conclusion)"
)


def tr2_v2(t: str, effect: str):
    s = strip_competing(t)
    if effect.startswith("up"):
        return PDG, "unclassified_within_TR2_upgrade", "low", ""
    if re.search(r"cause/solution|causes?/solutions?|problem/solution", s):
        m = re.search(r"undercut|revers|contradict", s)
        if m:
            return PDG, "stance_inconsistent_or_misdirected", "medium", m.group(0)
        m = re.search(r"no position beyond the framing|only '?position'? is the framing|no (evaluative )?position|no argued stance|no stance", s)
        if m:
            return PDG, "candidate_no_evaluative_position_cause_solution", "medium", m.group(0)
    early = re.search(TR2_EARLY, s)
    if early:
        # The stance is present from the start, so 'conclusion_only' is excluded by definition.
        m = re.search(r"without rebuttal|no rebuttal|opposing view|other view|not linked|never link|without relating|not relat|does not relate", s)
        if m:
            return PDG, "opposing_view_unintegrated", "medium", m.group(0)
        m = re.search(r"sidestep|misread|does not (directly )?answer|out of scope", s)
        if m:
            return PDG, "stance_inconsistent_or_misdirected", "medium", m.group(0)
        m = re.search(r"hard to follow|cannot be followed|incoheren|wanders", s)
        if m:
            return PDG, "candidate_stance_support_incoherent", "medium", m.group(0)
        m = re.search(r"never argue|not argued|asserted rather than justified|unjustified|not (clearly )?justified|merely repeats|repetitive|to what extent|not developed|nothing develops", s)
        if m:
            return PDG, "candidate_stance_stated_not_justified", "medium", m.group(0)
        m = re.search(r"never develops|does not develop|argues the opposite|rather than", s)
        if m:
            return PDG, "body_misaligned_with_stance", "medium", m.group(0)
        return PDG, "unclassified_within_TR2", "low", early.group(0)
    m = re.search(r"argues the opposite|never develops that claim|develops [^.;]{0,60} rather than|body[^.;]{0,80}\b(contrary|opposite)\b", s)
    if m:
        return PDG, "body_misaligned_with_stance", "medium", m.group(0)
    m = re.search(TR2_CONCLUSION_ONLY, s)
    if m:
        return PDG, "conclusion_only", "high", m.group(0)
    m = re.search(r"misread|sidestep|does not (directly )?answer|not a position on|no relevant position|out of scope|undercut|revers", s)
    if m:
        return PDG, "stance_inconsistent_or_misdirected", "medium", m.group(0)
    m = re.search(r"inconsisten|misalign|contradic|conflict", s)
    if m:
        return PDG, "body_misaligned_with_stance", "medium", m.group(0)
    m = re.search(r"unjustified|not (clearly )?justified|not developed|nothing develops|no argued stance|not argued", s)
    if m:
        return PDG, "candidate_stance_stated_not_justified", "low", m.group(0)
    return PDG, "unclassified_within_TR2", "low", ""


CC4_CUES = [
    ("unfinished_paragraph", [
        r"no conclusion", r"stops? (mid-sentence|before|without|after)", r"only one body paragraph",
        r"unfinished (paragraph|sentence)", r"\babandoned\b", r"\bstub\b", r"stands? as (a )?paragraphs? of (their|its) own",
        r"never arrives", r"single letter", r"missing entirely", r"conclusion (paragraph )?is (a |two sentences, one of them a )?(single )?(unfinished )?fragment",
        r"introduction is a single unfinished", r"is a fragment plus", r"ends on a fragment", r"conclusion is a fragment",
        r"breaks off", r"not carried through", r"(introduction|intro|conclusion)[^.;]{0,40}(single sentence|one sentence|single-sentence|are single sentences)",
    ], "high"),
    ("new_material_in_conclusion", [
        r"conclusion (opens|introduces|adds|raises)[^.;]{0,30}\bnew\b", r"opens (a|as a) (new|point)",
        r"new (idea|material|argument|point)[^.;]{0,40}conclusion", r"rather than a conclusion", r"point not made in the body",
    ], "high"),
    ("multiple_roles_in_one_paragraph", [
        r"\bbundles\b", r"together under one unit", r"runs [^.;]{0,60} together", r"two separate reasons",
        r"(several|multiple|three|four) (different )?(roles|arguments|reasons|points)[^.;]{0,40}(paragraph|unit)",
        r"packed into one", r"carries two", r"carrying every point", r"under-divided", r"single body paragraph carr",
    ], "medium"),
    ("unclear_central_topic", [
        r"central topic", r"drifts off", r"shifts topic", r"topic sentence[^.;]{0,60}(does not announce|announces)",
        r"line breaks? split", r"no (single|distinct|identifiable) (central )?topic", r"off its topic", r"not distinct from", r"does not serve",
        r"hold one (clear )?topic", r"shifts to",
    ], "medium"),
    ("candidate_illogical_sequencing_within_paragraph", [
        r"sequencing (within|inside|breaks|is only)", r"internal sequencing", r"internal order", r"\bno order\b",
        r"loops back", r"jumps from", r"not generally logical", r"unsequenced",
    ], "medium"),
    ("candidate_misplaced_paragraph_break", [
        r"cut off from the paragraph", r"stands as a one-sentence paragraph", r"broken (across|mid-sentence|into two)",
    ], "medium"),
]


def cc4_v2(t: str, effect: str):
    if effect.startswith("up"):
        if "bridging" in t:
            return PRF, "candidate_bridging_sentence_false_positive", "medium", "bridging"
        return PRF, "candidate_paragraphing_false_positive", "low", ""
    # The reviewer's 'Better span' names the locus of the main mechanism; use it to filter cues.
    locus = None
    sp = re.search(r"better span:\s*(.*)$", t)
    if sp:
        span_text = sp.group(1)
        if "conclusion" in span_text:
            locus = "conclusion"
        elif re.search(r"\bbody\b|first paragraph|paragraph \d|¶\d|sentence|from '", span_text):
            locus = "body"
    s = strip_competing(re.sub(r"better span:.*$", "", t))
    matches = []
    for label, patterns, conf in CC4_CUES:
        for p in patterns:
            for m in re.finditer(p, s):
                text = m.group(0)
                if locus == "conclusion" and label not in ("new_material_in_conclusion",) and "conclusion" not in text:
                    continue
                if locus == "body" and ("conclusion" in text or "introduction" in text):
                    continue
                matches.append((m.start(), label, conf, text))
    if not matches:
        return PRF, "unclassified_within_CC4", "low", ""
    matches.sort(key=lambda x: (x[0], [c[0] for c in CC4_CUES].index(x[1])))
    start, label, conf, text = matches[0]
    if label == "unclear_central_topic" and re.match(r"no (single|distinct|identifiable) (central )?topic", text):
        # "no single central topic: A, then B, then C" = three or more stacked items -> multiple roles
        tail = s[start:start + 260]
        if len(re.findall(r"\bthen\b", tail)) >= 2:
            return PRF, "multiple_roles_in_one_paragraph", "medium", text + " + then/then"
    return PRF, label, conf, text


LR4_WOL = [r"key wording", r"prompt wording", r"prompt's (key )?wording", r"paraphrase of the prompt", r"paraphrases the prompt",
           r"echo(ing|es)? (one |a )?prompt", r"cited span is ordinary argumentation", r"sentence of the writer's own", r"own argumentation",
           r"reuse of prompt", r"task's own"]
LR4_FAS = [r"appropriate register", r"fits its place", r"used where (it|they) fit", r"where it belongs", r"\bconventional\b",
           r"grammatically integrated", r"stock but appropriate", r"stock frame that fits"]
LR4_OSF = [r"\bordinary\b", r"normal signposting", r"standard signposting", r"signpost", r"stock opener", r"garbled", r"mangled",
           r"malformed", r"misused connective", r"\bidiom\b", r"word-choice", r"formulaic opener", r"position statement", r"mistranslated"]


def lr4_v2(t: str, effect: str):
    """LR4: decide direction from the level change first, then read what the LLM had cited."""
    s = strip_competing(t)
    if effect.startswith("up"):
        m = re.search(r"memoris|memoriz|template|\bstock\b|lifted|source|wedged|lexical chunk|formulaic", s)
        if m:
            return TDA, "unfilled_memorised_frame", "high", m.group(0)
        return TDA, "unclassified_within_LR4_upgrade", "low", ""
    first_wol = min((m.start() for p in LR4_WOL for m in [re.search(p, s)] if m), default=None)
    first_osf = min((m.start() for p in LR4_OSF for m in [re.search(p, s)] if m), default=None)
    if first_wol is not None and (first_osf is None or first_wol <= first_osf):
        return TDA, "writer_owned_language_false_positive", "medium", s[first_wol:first_wol + 30]
    fas = next((m for p in LR4_FAS for m in [re.search(p, s)] if m), None)
    if fas:
        return TDA, "fitting_academic_signposting_false_positive", "medium", fas.group(0)
    if first_osf is not None:
        return TDA, "ordinary_signposting_false_positive", "medium", s[first_osf:first_osf + 30]
    return TDA, "ordinary_signposting_false_positive", "low", "level lowered, no cue"


def candidate_code_v2(feature: str, note: str, effect: str):
    t = norm(note)
    if feature == "TR1":
        return tr1_v2(t)
    if feature == "TR2":
        return tr2_v2(t, effect)
    if feature == "CC4":
        return cc4_v2(t, effect)
    if feature == "LR4":
        return lr4_v2(t, effect)
    return OOS, "feature_specific_review_issue", "not_scored", ""


# ----------------------------------------------------------------------------- sampling
def key(r):
    return (r["record_id"], r["feature_id"])


def stratified_sample(rows, features, per_feature, seed, exclude):
    """Random sample per feature; within a feature, allocate by level-change direction.

    Allocation is proportional to the feature's up/down split with at least one row from
    each direction that exists, so that level-raised notes (typical negative controls) are
    always represented. Pools are sorted before sampling, so the result depends only on the
    seed and the input rows, not on their order.
    """
    rng = random.Random(seed)
    out = []
    for feat in features:
        pool = sorted((r for r in rows if r["feature_id"] == feat and key(r) not in exclude), key=key)
        if not pool:
            continue
        down = [r for r in pool if r["decision_effect"].startswith("down")]
        up = [r for r in pool if r["decision_effect"].startswith("up")]
        n = min(per_feature, len(pool))
        n_up = round(n * len(up) / len(pool))
        if up and n_up == 0:
            n_up = 1
        if down and n_up == n:
            n_up = n - 1
        n_up = min(n_up, len(up))
        n_down = min(n - n_up, len(down))
        n_up = min(n - n_down, len(up))  # top up if the other direction ran short
        picked = rng.sample(down, n_down) + rng.sample(up, n_up)
        for r in sorted(picked, key=key):
            r2 = dict(r)
            r2["sampling_stratum"] = f"{feat}:{r['decision_effect'].split('_')[0]}"
            out.append(r2)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-dir", type=Path, default=SNAPSHOT)
    ap.add_argument("--r1-file", type=Path, default=None, help="R1-completed audit sample (default: <snapshot>/reviewer_note_manual_audit_sample_R1_completed.csv)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--per-feature", type=int, default=6, help="rows per non-pilot feature in the stratified sample")
    ap.add_argument("--holdout-per-feature", type=int, default=10, help="rows per pilot feature in the hold-out sample")
    ap.add_argument("--seed", type=int, default=20260924)
    args = ap.parse_args()

    queue_path = args.snapshot_dir / "reviewer_note_coding_queue.csv"
    r1_path = args.r1_file or (args.snapshot_dir / "reviewer_note_manual_audit_sample_R1_completed.csv")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    queue = read_csv(queue_path)
    r1 = read_csv(r1_path)
    r1_by_key = {key(r): r for r in r1}
    fields = list(queue[0].keys())

    # 1) Re-code the whole queue with rule v2 (gold pilot rows keep their human codes).
    queue_v2 = []
    for r in queue:
        r2 = dict(r)
        if r["review_status"] != "gold_pilot":
            issue, subtype, conf, evidence = candidate_code_v2(r["feature_id"], r["reviewer_note"], r["decision_effect"])
            r2.update({"candidate_issue_code": issue, "candidate_subtype": subtype, "candidate_confidence": conf,
                       "coding_method": METHOD_V2, "candidate_evidence_v2": evidence})
        else:
            r2["candidate_evidence_v2"] = ""
        for f in MANUAL_FIELDS:  # carry R1's manual coding where it exists
            if key(r) in r1_by_key:
                r2[f] = r1_by_key[key(r)][f]
        r2["audit_priority"] = r["audit_priority"]
        queue_v2.append(r2)
    write_csv(out / "reviewer_note_coding_queue_v2.csv", queue_v2, fields + ["candidate_evidence_v2"])

    # 2) Evaluate v1 and v2 against R1 on the in-pilot audit rows.
    v2_by_key = {key(r): r for r in queue_v2}
    comp_rows, stats = [], {}
    in_pilot = [r for r in r1 if r["feature_id"] in PILOT_FEATURES]
    for r in in_pilot:
        v2r = v2_by_key[key(r)]
        comp_rows.append({
            "record_id": r["record_id"], "feature_id": r["feature_id"], "decision_effect": r["decision_effect"],
            "manual_issue_code": r["manual_issue_code"], "manual_subtype": r["manual_subtype"],
            "v1_issue_code": r["candidate_issue_code"], "v1_subtype": r["candidate_subtype"], "v1_confidence": r["candidate_confidence"],
            "v2_issue_code": v2r["candidate_issue_code"], "v2_subtype": v2r["candidate_subtype"], "v2_confidence": v2r["candidate_confidence"],
            "v2_evidence": v2r["candidate_evidence_v2"],
            "v1_subtype_agrees": str(r["candidate_subtype"] == r["manual_subtype"]),
            "v2_subtype_agrees": str(v2r["candidate_subtype"] == r["manual_subtype"]),
        })
    write_csv(out / "rule_v1_v2_vs_R1.csv", comp_rows, list(comp_rows[0]))
    per_feature = {}
    for feat in PILOT_FEATURES:
        rows = [c for c in comp_rows if c["feature_id"] == feat]
        per_feature[feat] = {
            "n": len(rows),
            "v1_subtype_exact": sum(c["v1_subtype_agrees"] == "True" for c in rows),
            "v2_subtype_exact": sum(c["v2_subtype_agrees"] == "True" for c in rows),
            "v2_confusion": {f"{c['v2_subtype']} -> {c['manual_subtype']}": 0 for c in rows},
        }
        conf = Counter(f"{c['v2_subtype']} -> {c['manual_subtype']}" for c in rows if c["v2_subtype"] != c["manual_subtype"])
        per_feature[feat]["v2_confusion"] = dict(conf.most_common())
        per_feature[feat]["v2_by_confidence"] = {
            lvl: {"n": sum(c["v2_confidence"] == lvl for c in rows), "exact": sum(c["v2_confidence"] == lvl and c["v2_subtype_agrees"] == "True" for c in rows)}
            for lvl in ("high", "medium", "low")
        }
    stats["per_feature"] = per_feature
    stats["overall"] = {
        "n": len(comp_rows),
        "v1_subtype_exact": sum(c["v1_subtype_agrees"] == "True" for c in comp_rows),
        "v2_subtype_exact": sum(c["v2_subtype_agrees"] == "True" for c in comp_rows),
    }
    # The specific v1 failure modes named in the audit.
    stats["v1_failure_modes"] = {
        "TR1_missing_required_task_guesses": {"n": sum(c["v1_subtype"] == "missing_required_task" for c in comp_rows),
                                              "confirmed_by_R1": sum(c["v1_subtype"] == "missing_required_task" and c["manual_subtype"] == "missing_required_task" for c in comp_rows),
                                              "v2_guesses": sum(c["v2_subtype"] == "missing_required_task" for c in comp_rows),
                                              "v2_confirmed": sum(c["v2_subtype"] == "missing_required_task" and c["manual_subtype"] == "missing_required_task" for c in comp_rows)},
        "LR4_possible_template_dependence_guesses": {"n": sum(c["v1_subtype"] == "possible_template_dependence" for c in comp_rows),
                                                     "confirmed_by_R1": sum(c["v1_subtype"] == "possible_template_dependence" and c["manual_subtype"] == "unfilled_memorised_frame" for c in comp_rows),
                                                     "v2_guesses": sum(c["v2_subtype"] == "unfilled_memorised_frame" for c in comp_rows),
                                                     "v2_confirmed": sum(c["v2_subtype"] == "unfilled_memorised_frame" and c["manual_subtype"] == "unfilled_memorised_frame" for c in comp_rows)},
        "LR4_level_raised_rows_v1_called_false_positive": [c["record_id"] for c in comp_rows if c["feature_id"] == "LR4" and c["decision_effect"].startswith("up") and c["v1_subtype"] == "false_positive_template_dependence"],
        "TR2_conclusion_only_guesses": {"n": sum(c["v1_subtype"] == "conclusion_only" for c in comp_rows),
                                        "confirmed_by_R1": sum(c["v1_subtype"] == "conclusion_only" and c["manual_subtype"] == "conclusion_only" for c in comp_rows),
                                        "v2_guesses": sum(c["v2_subtype"] == "conclusion_only" for c in comp_rows),
                                        "v2_confirmed": sum(c["v2_subtype"] == "conclusion_only" and c["manual_subtype"] == "conclusion_only" for c in comp_rows)},
        "CC4_unfinished_paragraph_guesses": {"n": sum(c["v1_subtype"] == "unfinished_paragraph" for c in comp_rows),
                                             "confirmed_by_R1": sum(c["v1_subtype"] == "unfinished_paragraph" and c["manual_subtype"] == "unfinished_paragraph" for c in comp_rows),
                                             "v2_guesses": sum(c["v2_subtype"] == "unfinished_paragraph" for c in comp_rows),
                                             "v2_confirmed": sum(c["v2_subtype"] == "unfinished_paragraph" and c["manual_subtype"] == "unfinished_paragraph" for c in comp_rows)},
    }
    candidate_rows = defaultdict(list)
    for r in in_pilot:
        if r["manual_subtype"].startswith("candidate_"):
            candidate_rows[r["manual_subtype"]].append(f"{r['record_id']}/{r['feature_id']}")
    stats["candidate_subtypes_in_R1"] = dict(candidate_rows)

    # 3) Stratified random sample of the non-pilot features (excluding rows R1 already coded).
    audited = set(r1_by_key)
    non_pilot_features = sorted({r["feature_id"] for r in queue if r["feature_id"] not in PILOT_FEATURES})
    pool_np = [r for r in queue_v2 if r["feature_id"] not in PILOT_FEATURES]
    np_sample = stratified_sample(pool_np, non_pilot_features, args.per_feature, args.seed, audited)
    for r in np_sample:
        for f in MANUAL_FIELDS:
            r[f] = ""
        r["review_status"] = "needs_manual_review"
        r["audit_priority"] = "priority_3_taxonomy_expansion"
    np_fields = [f for f in fields if f != "candidate_evidence_v2"] + ["sampling_stratum"]
    write_csv(out / "reviewer_note_nonpilot_stratified_sample.csv", np_sample, np_fields)

    # 4) Hold-out sample inside the pilot features: rows R1 has not seen (LR4 has none left).
    pool_ho = [r for r in queue_v2 if r["feature_id"] in PILOT_FEATURES and r["review_status"] != "gold_pilot"]
    ho_sample = stratified_sample(pool_ho, list(PILOT_FEATURES), args.holdout_per_feature, args.seed + 1, audited | DEVELOPMENT_PEEK_KEYS)
    for r in ho_sample:
        for f in MANUAL_FIELDS:
            r[f] = ""
        r["review_status"] = "needs_manual_review"
        r["audit_priority"] = "holdout_validate_rule_v2"
    write_csv(out / "reviewer_note_pilot_holdout_sample.csv", ho_sample, np_fields)

    sampling = {
        "seed": args.seed, "per_feature_non_pilot": args.per_feature, "holdout_per_pilot_feature": args.holdout_per_feature,
        "non_pilot_pool_by_feature": {f: sum(r["feature_id"] == f for r in pool_np) for f in non_pilot_features},
        "non_pilot_pool_excluding_audited": {f: sum(r["feature_id"] == f and key(r) not in audited for r in pool_np) for f in non_pilot_features},
        "non_pilot_sample_by_stratum": dict(Counter(r["sampling_stratum"] for r in np_sample)),
        "holdout_pool_excluding_audited": {f: sum(r["feature_id"] == f and key(r) not in audited and key(r) not in DEVELOPMENT_PEEK_KEYS for r in pool_ho) for f in PILOT_FEATURES},
        "holdout_excluded_development_peek_rows": len(DEVELOPMENT_PEEK_KEYS),
        "holdout_sample_by_stratum": dict(Counter(r["sampling_stratum"] for r in ho_sample)),
        "v1_out_of_pilot_rows_in_audit_by_feature": dict(Counter(r["feature_id"] for r in r1 if r["feature_id"] not in PILOT_FEATURES)),
    }

    # 5) Reports.
    report = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": METHOD_V2,
        "inputs": {"coding_queue": str(queue_path), "coding_queue_sha256": sha256(queue_path), "r1_file": str(r1_path), "r1_sha256": sha256(r1_path)},
        "evaluation_note": "In-sample: rule v2 was designed after reading R1's coding of these same 175 rows. Use reviewer_note_pilot_holdout_sample.csv for an out-of-sample check (LR4 has no unaudited rows left).",
        "evaluation": stats,
        "queue_v2_candidate_subtype_counts": {f: dict(Counter(r["candidate_subtype"] for r in queue_v2 if r["feature_id"] == f).most_common()) for f in PILOT_FEATURES},
        "sampling": sampling,
    }
    outputs = ["reviewer_note_coding_queue_v2.csv", "rule_v1_v2_vs_R1.csv", "reviewer_note_nonpilot_stratified_sample.csv", "reviewer_note_pilot_holdout_sample.csv"]
    report["output_hashes"] = {n: sha256(out / n) for n in outputs}
    (out / "reviewer_note_rule_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "reviewer_note_rule_v2_report.md").write_text(render_markdown(report, comp_rows), encoding="utf-8")
    print(json.dumps({"overall": stats["overall"], "per_feature": {f: {k: v for k, v in d.items() if k in ("n", "v1_subtype_exact", "v2_subtype_exact")} for f, d in per_feature.items()},
                      "non_pilot_sample": len(np_sample), "holdout_sample": len(ho_sample)}, ensure_ascii=False, indent=2))


def render_markdown(report, comp_rows):
    ev, fm, smp = report["evaluation"], report["evaluation"]["v1_failure_modes"], report["sampling"]
    L = ["# Reviewer-note coding: rule v2, đánh giá so với R1, và lấy mẫu lại", "",
         f"- Sinh lúc (UTC): {report['built_at_utc']}", f"- Method: `{report['method']}`",
         f"- Pool: `reviewer_note_coding_queue.csv` (sha256 `{report['inputs']['coding_queue_sha256'][:12]}…`)",
         f"- Mã hoá thủ công: `reviewer_note_manual_audit_sample_R1_completed.csv` (sha256 `{report['inputs']['r1_sha256'][:12]}…`)", "",
         "## 1. Vì sao cần rule v2", "",
         "Audit của R1 trên 175 dòng in-pilot cho thấy bốn lỗi của rule v1:", "",
         f"- **TR1** `missing_required_task`: rule v1 đoán {fm['TR1_missing_required_task_guesses']['n']} dòng, R1 xác nhận {fm['TR1_missing_required_task_guesses']['confirmed_by_R1']}. Mọi note TR1 đều mở đầu bằng `Tasks k/n attempted`; v1 bỏ qua con số này và bắt các từ phủ định. v2 đọc k/n trước: chỉ gán `missing` khi k < n. Kết quả v2: đoán {fm['TR1_missing_required_task_guesses']['v2_guesses']}, đúng {fm['TR1_missing_required_task_guesses']['v2_confirmed']}.",
         f"- **LR4** `possible_template_dependence`: v1 đoán {fm['LR4_possible_template_dependence_guesses']['n']}, R1 xác nhận {fm['LR4_possible_template_dependence_guesses']['confirmed_by_R1']} là `unfilled_memorised_frame`; v1 bắt từ \"memorised/template\" mà không đọc phủ định (\"not a memorised chunk\"). Ngược lại, v1 gán `false_positive` cho {len(fm['LR4_level_raised_rows_v1_called_false_positive'])} dòng được **nâng** level ({', '.join(fm['LR4_level_raised_rows_v1_called_false_positive'])}). v2 dùng hướng đổi level làm tín hiệu chính (nâng = có dependence, hạ = false positive), rồi mới đọc note để chọn dạng false positive. Kết quả v2: đoán {fm['LR4_possible_template_dependence_guesses']['v2_guesses']}, đúng {fm['LR4_possible_template_dependence_guesses']['v2_confirmed']}.",
         f"- **TR2** `conclusion_only`: v1 đúng {fm['TR2_conclusion_only_guesses']['confirmed_by_R1']}/{fm['TR2_conclusion_only_guesses']['n']}; các dòng sai (IA_3, IA_6, MS_42) đều nói stance đã nêu từ đầu nhưng chưa được biện minh. v2 kiểm tra cụm \"stated in ¶1 / up front / restated / sustained\" trước; nếu có, loại `conclusion_only` theo định nghĩa. Kết quả v2: đoán {fm['TR2_conclusion_only_guesses']['v2_guesses']}, đúng {fm['TR2_conclusion_only_guesses']['v2_confirmed']}.",
         f"- **CC4** `unfinished_paragraph`: v1 bắt mọi chữ \"fragment\" (đúng {fm['CC4_unfinished_paragraph_guesses']['confirmed_by_R1']}/{fm['CC4_unfinished_paragraph_guesses']['n']}). v2 chỉ coi là chưa hoàn thành khi note nói bài/đoạn dừng, stub, không có conclusion, hoặc conclusion/intro là fragment; fragment giữa đoạn làm gãy trình tự đi vào `candidate_illogical_sequencing_within_paragraph`. v2 còn dùng `Better span` của reviewer để định vị cơ chế chính (conclusion vs. body) và lấy cue được nhắc **sớm nhất** trong note làm ứng viên. Kết quả v2: đoán {fm['CC4_unfinished_paragraph_guesses']['v2_guesses']}, đúng {fm['CC4_unfinished_paragraph_guesses']['v2_confirmed']}.",
         "", "Quy tắc chung của v2: bỏ các mệnh đề nói về *competing level / borderline* trước khi khớp cue (chúng trích wording của level bị bác); với CC4 và LR4, cue xuất hiện sớm nhất trong note được coi là cơ chế chính.", "",
         "## 2. Kết quả trên 175 dòng in-pilot (in-sample)", "",
         "> Lưu ý phương pháp: v2 được thiết kế **sau khi** đọc mã hoá R1 của chính 175 dòng này, nên số dưới đây là in-sample và lạc quan. Kiểm tra ngoài mẫu bằng `reviewer_note_pilot_holdout_sample.csv` (TR1/TR2/CC4; LR4 không còn dòng chưa audit).", "",
         "| Feature | n | v1 đúng subtype | v2 đúng subtype |", "|---|---:|---:|---:|"]
    for f, d in ev["per_feature"].items():
        L.append(f"| {f} | {d['n']} | {d['v1_subtype_exact']} | {d['v2_subtype_exact']} |")
    L.append(f"| **Tổng** | {ev['overall']['n']} | {ev['overall']['v1_subtype_exact']} | {ev['overall']['v2_subtype_exact']} |")
    L += ["", "v1 dùng subtype gộp (`uneven_or_incomplete_development`, `false_positive_template_dependence`, `unclassified_within_*`) nên số \"đúng subtype\" của v1 thấp một phần vì tên nhãn không trùng, không chỉ vì sai cơ chế.", "",
          "### Bất đồng còn lại của v2 (v2 → R1)", ""]
    for f, d in ev["per_feature"].items():
        L.append(f"**{f}**")
        L.append("")
        if not d["v2_confusion"]:
            L.append("- (không có)")
        for k, v in d["v2_confusion"].items():
            ids = [c["record_id"] for c in comp_rows if c["feature_id"] == f and f"{c['v2_subtype']} -> {c['manual_subtype']}" == k]
            L.append(f"- `{k}`: {v} ({', '.join(ids)})")
        L.append("")
        L.append("Theo confidence: " + "; ".join(f"{lvl} {x['exact']}/{x['n']}" for lvl, x in d["v2_by_confidence"].items() if x["n"]))
        L.append("")
    L += ["### Độ phủ của v2 trên toàn pool (1.023 dòng, chưa có nhãn thủ công cho phần lớn)", "",
          "Đây là chỉ số thật hơn con số in-sample: các dòng `unclassified_*` không được rule gán cơ chế và phải đi manual review (priority 2).", "",
          "| Feature | Tổng | unclassified | Phân bố subtype v2 |", "|---|---:|---:|---|"]
    for f, counts in report["queue_v2_candidate_subtype_counts"].items():
        total = sum(counts.values())
        uncl = sum(v for k, v in counts.items() if k.startswith("unclassified"))
        dist = ", ".join(f"{k} {v}" for k, v in counts.items() if not k.startswith("unclassified"))
        L.append(f"| {f} | {total} | {uncl} | {dist} |")
    L += ["", "## 3. Sáu dòng `candidate_all_parts_thin` (TR1): gộp hay tách?", "",
          f"Dòng: {', '.join(ev['candidate_subtypes_in_R1'].get('candidate_all_parts_thin', []))}.", "",
          "Lập luận gộp vào `incomplete_required_parts`: định nghĩa \"nhắc đến nhưng không hỗ trợ đủ\" đọc rộng cũng bao được; mẫu chỉ có 6 dòng, theo §6 của tài liệu taxonomy thì subtype hiếm nên để ở trạng thái candidate.", "",
          "Lập luận tách: (i) cơ chế khác nhau — `incomplete` là *không có* giải thích (parts nêu bằng một câu/mệnh đề, level 4 wording \"incompletely addressed\"), còn `all_parts_thin` là *có* giải thích nhưng mỗi phần chỉ một ý + một ví dụ ngắn, không phần nào mỏng hơn phần nào (level 5–6 wording \"addressed / appropriately but not sufficiently\"); (ii) control sinh dữ liệu khác nhau — một bên bảo LLM bỏ giải thích, bên kia bảo giữ đúng một ý và một ví dụ cho mỗi phần; (iii) target level khác nhau, mà profile library ánh xạ level → cơ chế, gộp lại thì generator không chọn được.", "",
          "**Khuyến nghị:** giữ là subtype riêng ở trạng thái `candidate` cho đến khi hold-out sample cho thêm dữ liệu; rule v2 phát hiện nó bằng cue \"not sufficiently / treatment is minimal\" **kèm** ngôn ngữ phân phối (\"each view gets one…\", \"one advantage and one disadvantage\"). Nếu quyết định gộp, chỉ cần đổi tên nhãn trong v2 (một dòng) và trong file R1.", "",
          "## 4. Các subtype `candidate_` cần chốt trước khi đóng codebook", ""]
    for k, ids in ev["candidate_subtypes_in_R1"].items():
        L.append(f"- `{k}` ({len(ids)}): {', '.join(ids)}")
    L += ["", "TR2: `stance_stated_not_justified` (stance nêu và giữ xuyên suốt nhưng body không biện minh — đây chính là ba ca `conclusion_only` sai của v1) và `no_evaluative_position_cause_solution` (đề cause/solution, chỉ có framing) là hai cơ chế v1 không có chỗ chứa; `stance_support_incoherent` chỉ 1 dòng, có thể để candidate. CC4: `illogical_sequencing_within_paragraph` gom ba biến thể (câu xếp không logic, run-on không có trình tự, fragment giữa đoạn làm gãy trình tự) — nếu chốt, cần nêu cả ba trong định nghĩa; `bridging_sentence_false_positive` và `paragraphing_false_positive` là negative control cho CC4 (6 dòng nâng level trong pool, 1 trong mẫu). Bốn subtype LR4 hiện có đủ cho mẫu; v2 không thêm loại mới cho LR4.", "",
          "## 5. Lấy mẫu lại ngoài pilot", "",
          f"Mẫu v1 lấy `sorted(...)[:30]` theo `feature_id` nên 30 dòng out-of-pilot đều là CC1 ({smp['v1_out_of_pilot_rows_in_audit_by_feature']}). Pool ngoài pilot có {sum(smp['non_pilot_pool_by_feature'].values())} dòng trên {len(smp['non_pilot_pool_by_feature'])} feature.", "",
          f"Thiết kế v2: phân tầng theo feature, **{smp['per_feature_non_pilot']} dòng/feature**, seed `{smp['seed']}`; trong mỗi feature phân bổ theo hướng đổi level (down/up) tỷ lệ với pool, tối thiểu 1 dòng cho mỗi hướng có mặt (để luôn có ca nâng level — thường là negative control); loại các dòng R1 đã mã hoá; pool được sort trước khi rút nên kết quả chỉ phụ thuộc seed.", "",
          "| Feature | Pool | Pool chưa audit | Mẫu (down/up) |", "|---|---:|---:|---|"]
    for f, n in smp["non_pilot_pool_by_feature"].items():
        d = smp["non_pilot_sample_by_stratum"].get(f"{f}:down", 0)
        u = smp["non_pilot_sample_by_stratum"].get(f"{f}:up", 0)
        L.append(f"| {f} | {n} | {smp['non_pilot_pool_excluding_audited'][f]} | {d + u} ({d}/{u}) |")
    L += ["", f"Tổng mẫu ngoài pilot: {sum(smp['non_pilot_sample_by_stratum'].values())} dòng → `reviewer_note_nonpilot_stratified_sample.csv` (cột manual để trống, cột `sampling_stratum` ghi tầng).", "",
          f"Hold-out trong pilot (để kiểm tra v2 ngoài mẫu): {smp['holdout_per_pilot_feature']} dòng/feature từ các dòng R1 chưa xem, seed `{smp['seed'] + 1}` → `reviewer_note_pilot_holdout_sample.csv` ({sum(smp['holdout_sample_by_stratum'].values())} dòng; pool khả dụng: {smp['holdout_pool_excluding_audited']}). {smp['holdout_excluded_development_peek_rows']} dòng có note đã được đọc (không có nhãn) trong lúc viết cue v2 cũng bị loại khỏi pool hold-out để hold-out sạch (danh sách `DEVELOPMENT_PEEK_KEYS` trong script).", "",
          "## 6. File sinh ra", ""]
    for n, h in report["output_hashes"].items():
        L.append(f"- `{n}` — sha256 `{h}`")
    L += ["", "Snapshot v1 (`final_snapshot_v1/`) và hash trong `qc_report.json` không bị thay đổi; v1 là baseline đã audit, v2 là bản sửa được đánh giá dựa trên audit đó.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
