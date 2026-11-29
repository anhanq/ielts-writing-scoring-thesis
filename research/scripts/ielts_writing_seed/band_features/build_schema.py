#!/usr/bin/env python3
"""Build the step-3 band feature schema from the parsed Task 2 descriptors.

Every feature level is anchored to the band(s) whose descriptor describes it and
carries the descriptor_ids it was derived from. Every descriptor clause must be
either mapped to at least one feature or explicitly excluded with a reason; the
build asserts this, so the schema cannot silently drop part of the construct.
"""
import csv, json, sys
from pathlib import Path

DESC = Path(sys.argv[1] if len(sys.argv) > 1 else "descriptors.csv")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")

# level: (ordinal, label, anchor_bands, descriptor_ids)
FEATURES = [
 # ---------------- Task Response ----------------
 dict(id="TR1", criterion="task_response", name="prompt_task_coverage",
   definition="How completely the response addresses the tasks the prompt requires, judged against the prompt's annotated required_tasks.",
   method="annotated", unit="ordinal + per-task boolean",
   observable="Each required task either is or is not attempted in the text.",
   controllable="The generator can be told which required tasks to attempt and which to omit.",
   levels=[(0,"unrelated_to_prompt",[1],["T2.TR.B1.C2"]),
           (1,"barely_related",[2],["T2.TR.B2.C1"]),
           (2,"no_part_adequately_addressed_or_misunderstood",[3],["T2.TR.B3.C1"]),
           (3,"minimal_or_tangential",[4],["T2.TR.B4.C1"]),
           (4,"main_parts_incompletely_addressed",[5],["T2.TR.B5.C1"]),
           (5,"main_parts_addressed_unevenly",[6],["T2.TR.B6.C1"]),
           (6,"main_parts_appropriately_addressed",[7],["T2.TR.B7.C1"]),
           (7,"appropriately_and_sufficiently_addressed",[8],["T2.TR.B8.C1"]),
           (8,"addressed_and_explored_in_depth",[9],["T2.TR.B9.C1"])]),
 dict(id="TR2", criterion="task_response", name="position_clarity",
   definition="Whether a position is present, how clearly it is stated, and how far it is developed.",
   method="annotated", unit="ordinal",
   observable="A reader can locate the thesis statement, or fail to.",
   controllable="The generator can state, bury, or omit a position.",
   levels=[(0,"no_position",[1,2],["T2.TR.B2.C2"]),
           (1,"no_relevant_position",[3],["T2.TR.B3.C2"]),
           (2,"discernible_only_on_careful_reading",[4],["T2.TR.B4.C2"]),
           (3,"expressed_but_development_unclear",[5],["T2.TR.B5.C2"]),
           (4,"relevant_but_conclusions_unclear_or_unjustified",[6],["T2.TR.B6.C2"]),
           (5,"clear_and_developed",[7],["T2.TR.B7.C2"]),
           (6,"clear_and_well_developed",[8],["T2.TR.B8.C2"]),
           (7,"clear_and_fully_developed",[9],["T2.TR.B9.C2"])]),
 dict(id="TR3", criterion="task_response", name="idea_development",
   definition="Relevance, extension and support of the main ideas.",
   method="annotated", unit="ordinal",
   observable="Ideas can be counted and each checked for supporting material.",
   controllable="The generator can produce ideas with or without extension and support.",
   levels=[(0,"glimpses_without_development",[2],["T2.TR.B2.C3"]),
           (1,"few_ideas_irrelevant_or_undeveloped",[3],["T2.TR.B3.C3"]),
           (2,"hard_to_identify_lacking_relevance_or_support",[4],["T2.TR.B4.C3"]),
           (3,"limited_and_insufficiently_developed",[5],["T2.TR.B5.C3"]),
           (4,"relevant_but_some_underdeveloped",[6],["T2.TR.B6.C3"]),
           (5,"extended_supported_but_over_general",[7],["T2.TR.B7.C3"]),
           (6,"relevant_well_extended_and_supported",[8],["T2.TR.B8.C3"]),
           (7,"relevant_fully_extended_and_well_supported",[9],["T2.TR.B9.C3"])]),
 dict(id="TR4", criterion="task_response", name="content_repetition_and_lapses",
   definition="Extent of repeated content and of omissions or lapses in content.",
   method="annotated", unit="ordinal",
   observable="Repeated content can be located and quantified.",
   controllable="The generator can be told to repeat content or not.",
   levels=[(0,"large_parts_repetitive",[4],["T2.TR.B4.C4"]),
           (1,"some_repetition",[5],["T2.TR.B5.C4"]),
           (2,"occasional_omissions_or_lapses",[8],["T2.TR.B8.C4"]),
           (3,"lapses_extremely_rare",[9],["T2.TR.B9.C4"])]),
 dict(id="TR5", criterion="task_response", name="format_appropriateness",
   definition="Whether the response uses an essay format appropriate to Task 2.",
   method="annotated", unit="ordinal",
   observable="Presence of introduction, body, conclusion is inspectable.",
   controllable="The generator can drop or distort the essay format.",
   levels=[(0,"inappropriate",[4],["T2.TR.B4.C1"]),
           (1,"inappropriate_in_places",[5],["T2.TR.B5.C1"]),
           (2,"appropriate",[6],["T2.TR.B6.C1"])]),
 # ---------------- Coherence & Cohesion ----------------
 dict(id="CC1", criterion="coherence_cohesion", name="organisation_and_progression",
   definition="Logical organisation of information and ideas and the presence of overall progression.",
   method="annotated", unit="ordinal",
   observable="The reader can trace, or fail to trace, a progression across the response.",
   controllable="The generator can scramble or order the argument.",
   levels=[(0,"fails_to_communicate",[1],["T2.CC.B1.C2"]),
           (1,"little_control_of_organisational_features",[2],["T2.CC.B2.C2"]),
           (2,"no_apparent_logical_organisation",[3],["T2.CC.B3.C1"]),
           (3,"evident_but_not_coherent_no_progression",[4],["T2.CC.B4.C1"]),
           (4,"evident_not_wholly_logical_underlying_coherence",[5],["T2.CC.B5.C1"]),
           (5,"generally_coherent_clear_overall_progression",[6],["T2.CC.B6.C1"]),
           (6,"logically_organised_clear_progression",[7],["T2.CC.B7.C1"]),
           (7,"logically_sequenced_followed_with_ease",[8],["T2.CC.B8.C1","T2.CC.B8.C2"]),
           (8,"followed_effortlessly",[9],["T2.CC.B9.C1","T2.CC.B9.C3"])]),
 dict(id="CC2", criterion="coherence_cohesion", name="cohesive_device_use",
   definition="Range and accuracy of cohesive devices, including over- and under-use.",
   method="annotated", unit="ordinal",
   observable="Connectives can be counted and each checked for accuracy of relation.",
   controllable="The generator can vary connective range, accuracy and density.",
   levels=[(0,"minimal_use_not_indicating_relationships",[3],["T2.CC.B3.C2"]),
           (1,"basic_devices_inaccurate_or_repetitive",[4],["T2.CC.B4.C2"]),
           (2,"limited_or_overused_with_inaccuracy_sentences_not_fluently_linked",[5],["T2.CC.B5.C3","T2.CC.B5.C2"]),
           (3,"some_good_effect_but_faulty_or_mechanical",[6],["T2.CC.B6.C2"]),
           (4,"range_used_flexibly_with_some_inaccuracy_or_over_under_use",[7],["T2.CC.B7.C2"]),
           (5,"well_managed_occasional_lapses",[8],["T2.CC.B8.C2","T2.CC.B8.C3"]),
           (6,"rarely_attracts_attention",[9],["T2.CC.B9.C2"])]),
 dict(id="CC3", criterion="coherence_cohesion", name="reference_and_substitution",
   definition="Control of referencing and substitution, and the repetition that results when they fail.",
   method="annotated", unit="ordinal",
   observable="Pronouns and substitutes can be checked for a resolvable antecedent.",
   controllable="The generator can repeat full noun phrases instead of referring.",
   levels=[(0,"referencing_hard_to_identify",[3],["T2.CC.B3.C3"]),
           (1,"inaccurate_use_or_lacking",[4],["T2.CC.B4.C3"]),
           (2,"inadequate_or_inaccurate_causing_repetition",[5],["T2.CC.B5.C4"]),
           (3,"lacks_flexibility_or_clarity_some_repetition",[6],["T2.CC.B6.C3"]),
           (4,"used_flexibly_within_device_range",[7],["T2.CC.B7.C2"])]),
 dict(id="CC4", criterion="coherence_cohesion", name="paragraphing",
   definition="Presence, logic and topical focus of paragraphs.",
   method="annotated", unit="ordinal",
   observable="Paragraph breaks are preserved in the corpus text and each paragraph's topic is inspectable.",
   controllable="The generator can omit, misplace or manage paragraph breaks.",
   levels=[(0,"absent_or_no_clear_main_topic",[4],["T2.CC.B4.C4"]),
           (1,"attempts_unhelpful",[3],["T2.CC.B3.C4"]),
           (2,"inadequate_or_missing",[5],["T2.CC.B5.C5"]),
           (3,"present_but_not_always_logical_or_focused",[6],["T2.CC.B6.C4"]),
           (4,"generally_effective_internally_logical",[7],["T2.CC.B7.C3"]),
           (5,"sufficient_and_appropriate",[8],["T2.CC.B8.C4"]),
           (6,"skilfully_managed",[9],["T2.CC.B9.C4"])]),
 # ---------------- Lexical Resource ----------------
 dict(id="LR1", criterion="lexical_resource", name="lexical_range",
   definition="Breadth and flexibility of the vocabulary available to the writer.",
   method="annotated", unit="ordinal",
   observable="Type-token ratio and rare-word share are computable; flexibility is judged.",
   controllable="The generator can be restricted to a basic or wide lexicon.",
   levels=[(0,"few_isolated_words",[1],["T2.LR.B1.C2"]),
           (1,"extremely_limited_mostly_memorised",[2],["T2.LR.B2.C1"]),
           (2,"inadequate",[3],["T2.LR.B3.C1"]),
           (3,"basic_and_repetitive",[4],["T2.LR.B4.C1"]),
           (4,"limited_but_minimally_adequate",[5],["T2.LR.B5.C1","T2.LR.B5.C2"]),
           (5,"generally_adequate_but_restricted",[6],["T2.LR.B6.C1","T2.LR.B6.C2"]),
           (6,"sufficient_for_some_flexibility_and_precision",[7],["T2.LR.B7.C1","T2.LR.B7.C2"]),
           (7,"wide_fluent_and_flexible",[8],["T2.LR.B8.C1","T2.LR.B8.C2"]),
           (8,"full_flexibility_and_precision",[9],["T2.LR.B9.C1","T2.LR.B9.C2"])]),
 dict(id="LR2", criterion="lexical_resource", name="word_choice_and_collocation",
   definition="Appropriacy of word choice, collocation and style.",
   method="annotated", unit="ordinal",
   observable="Individual word choices can be judged appropriate or not in context.",
   controllable="The generator can introduce collocation errors at a chosen rate.",
   levels=[(0,"no_apparent_control",[2],["T2.LR.B2.C2"]),
           (1,"very_limited_errors_predominate",[3],["T2.LR.B3.C2"]),
           (2,"inappropriate_choice_impedes_meaning",[4],["T2.LR.B4.C3"]),
           (3,"frequent_lapses_simplification_repetition",[5],["T2.LR.B5.C3"]),
           (4,"meaning_generally_clear_despite_imprecision",[6],["T2.LR.B6.C2"]),
           (5,"style_and_collocation_awareness_with_inappropriacies",[7],["T2.LR.B7.C3"]),
           (6,"skilful_with_occasional_inaccuracies",[8],["T2.LR.B8.C2"]),
           (7,"accurate_appropriate_sophisticated",[9],["T2.LR.B9.C2"])]),
 dict(id="LR3", criterion="lexical_resource", name="spelling_and_word_formation",
   definition="Frequency of spelling and word-formation errors and their effect on the reader.",
   method="annotated", unit="ordinal",
   observable="Errors are countable; impact is judged.",
   controllable="The generator can inject spelling errors at a chosen rate.",
   levels=[(0,"no_control",[2],["T2.LR.B2.C2"]),
           (1,"errors_predominate_severely_impede",[3],["T2.LR.B3.C2"]),
           (2,"may_impede_meaning",[4],["T2.LR.B4.C3"]),
           (3,"noticeable_some_difficulty",[5],["T2.LR.B5.C4"]),
           (4,"some_but_do_not_impede",[6],["T2.LR.B6.C4"]),
           (5,"few_no_effect_on_clarity",[7],["T2.LR.B7.C4"]),
           (6,"occasional_minimal_impact",[8],["T2.LR.B8.C3"]),
           (7,"extremely_rare_minimal_impact",[9],["T2.LR.B9.C3"])]),
 dict(id="LR4", criterion="lexical_resource", name="memorised_or_input_dependence",
   definition="Reliance on memorised phrases, formulaic language, or language lifted from the prompt.",
   method="annotated", unit="ordinal",
   observable="Prompt-lifted strings are computable by n-gram overlap with the prompt.",
   controllable="The generator can copy prompt wording or avoid it.",
   levels=[(0,"none_apparent",[5,6,7,8,9],[]),
           (1,"some_inappropriate_lexical_chunks",[4],["T2.LR.B4.C2"]),
           (2,"over_dependence_on_input_or_memorised_language",[3],["T2.LR.B3.C1"]),
           (3,"few_recognisable_strings_apart_from_memorised",[2],["T2.LR.B2.C1"])]),
 # ---------------- Grammatical Range & Accuracy ----------------
 dict(id="GRA1", criterion="grammatical_range_accuracy", name="structural_range",
   definition="Range of sentence structures, from simple only to a wide flexible range.",
   method="annotated", unit="ordinal",
   observable="Subordination ratio and structure inventory are computable.",
   controllable="The generator can be restricted to simple sentences.",
   levels=[(0,"no_rateable_language",[1],["T2.GRA.B1.C2"]),
           (1,"little_or_no_evidence_of_sentence_forms",[2],["T2.GRA.B2.C1"]),
           (2,"forms_attempted_errors_predominate",[3],["T2.GRA.B3.C1"]),
           (3,"very_limited_subordination_rare",[4],["T2.GRA.B4.C1","T2.GRA.B4.C2"]),
           (4,"limited_and_repetitive",[5],["T2.GRA.B5.C1"]),
           (5,"mix_of_simple_and_complex_limited_flexibility",[6],["T2.GRA.B6.C1"]),
           (6,"variety_of_complex_structures_some_flexibility",[7],["T2.GRA.B7.C1"]),
           (7,"wide_range_flexible_and_accurate",[8],["T2.GRA.B8.C1"]),
           (8,"wide_range_full_flexibility_and_control",[9],["T2.GRA.B9.C1"])]),
 dict(id="GRA2", criterion="grammatical_range_accuracy", name="complex_structure_accuracy",
   definition="Whether accuracy holds up in complex structures or collapses relative to simple ones.",
   method="annotated", unit="ordinal",
   observable="Errors can be attributed to simple or complex sentences separately.",
   controllable="The generator can make complex sentences faulty while keeping simple ones clean.",
   levels=[(0,"complex_attempts_faulty_accuracy_only_in_simple",[5],["T2.GRA.B5.C2"]),
           (1,"complex_less_accurate_than_simple",[6],["T2.GRA.B6.C2"]),
           (2,"error_free_sentences_frequent",[7],["T2.GRA.B7.C2"]),
           (3,"majority_of_sentences_error_free",[8],["T2.GRA.B8.C2"]),
           (4,"errors_extremely_rare",[9],["T2.GRA.B9.C3"])]),
 dict(id="GRA3", criterion="grammatical_range_accuracy", name="grammatical_error_frequency_and_impact",
   definition="How often grammatical errors occur and how far they impede communication.",
   method="annotated", unit="ordinal",
   observable="Errors are countable; impact is judged.",
   controllable="The generator can inject grammatical errors at a chosen rate.",
   levels=[(0,"predominate_prevent_most_meaning",[3],["T2.GRA.B3.C1"]),
           (1,"frequent_may_impede_meaning",[4],["T2.GRA.B4.C3"]),
           (2,"frequent_cause_some_difficulty",[5],["T2.GRA.B5.C3"]),
           (3,"occur_but_rarely_impede",[6],["T2.GRA.B6.C3"]),
           (4,"few_persist_do_not_impede",[7],["T2.GRA.B7.C3"]),
           (5,"occasional_non_systematic_minimal_impact",[8],["T2.GRA.B8.C3"]),
           (6,"minor_extremely_rare_minimal_impact",[9],["T2.GRA.B9.C3"])]),
 dict(id="GRA4", criterion="grammatical_range_accuracy", name="punctuation_control",
   definition="Control of punctuation.",
   method="annotated", unit="ordinal",
   observable="Punctuation errors are countable.",
   controllable="The generator can misuse punctuation at a chosen rate.",
   levels=[(0,"often_faulty_or_inadequate",[4],["T2.GRA.B4.C4"]),
           (1,"may_be_faulty",[5],["T2.GRA.B5.C4"]),
           (2,"errors_occur_rarely_impede",[6],["T2.GRA.B6.C3"]),
           (3,"generally_well_controlled",[7],["T2.GRA.B7.C2"]),
           (4,"well_managed",[8],["T2.GRA.B8.C2"]),
           (5,"appropriate_throughout",[9],["T2.GRA.B9.C2"])]),
]

# Deterministic measures computed by script, never annotated.
COMPUTED = [
 ("M1","all","word_count","Words in the response.","Hard gate: <=20 words caps every criterion at band 1.",["T2.TR.B1.C1","T2.CC.B1.C1","T2.LR.B1.C1","T2.GRA.B1.C1"]),
 ("M2","all","underlength_flag","Response is below the 250-word Task 2 requirement.","Cited by LR band 3 and GRA band 3 as a cause of inadequate evidence.",["T2.LR.B3.C1","T2.GRA.B3.C2"]),
 ("M3","coherence_cohesion","paragraph_count","Blank-line or newline separated paragraphs.","Supports CC4; paragraph breaks are preserved in the corpus text.",["T2.CC.B4.C4","T2.CC.B5.C5"]),
 ("M4","coherence_cohesion","connective_density","Cohesive devices per 100 words.","Supports CC2 over- and under-use.",["T2.CC.B5.C3","T2.CC.B6.C2"]),
 ("M5","lexical_resource","type_token_ratio","Distinct word types over tokens.","Supports LR1 range.",["T2.LR.B5.C2","T2.LR.B4.C1"]),
 ("M6","lexical_resource","prompt_ngram_overlap","Share of 5-grams shared with the prompt text.","Supports LR4 input dependence.",["T2.LR.B3.C1","T2.LR.B4.C2"]),
 ("M7","grammatical_range_accuracy","subordination_ratio","Subordinate clauses per sentence.","Supports GRA1; band 4 names it directly.",["T2.GRA.B4.C2","T2.GRA.B6.C1"]),
 ("M8","grammatical_range_accuracy","mean_sentence_length","Mean words per sentence.","Supports GRA1 range.",["T2.GRA.B5.C1"]),
]

# Descriptor clauses deliberately not turned into features.
EXCLUDED = [
 ("T2.TR.B1.C3","scoring_instruction","'Any copied rubric must be discounted' instructs the examiner how to count words; it is not a property of the writing."),
 ("T2.LR.B6.C3","conditional_writer_type","'If the writer is a risk-taker...' describes a sub-type of band-6 writer, not a dimension every response has. Recorded as a note on LR1/LR2 rather than a level."),
 ("T2.ALL.B0.C1","administrative_rating","Band 0 covers non-attendance, wrong language and memorised answers. Not a performance description."),
 ("T2.CC.B2.C1","duplicate_of_TR","'little relevant message / entire response may be off-topic' restates prompt relevance, already carried by TR1. Kept out of CC to avoid double-counting one property across two criteria."),
 ("T2.TR.B1.C1","hard_gate_not_graded","The 20-word rule is a gate, captured as computed measure M1 rather than as a level."),
 ("T2.CC.B1.C1","hard_gate_not_graded","Same 20-word gate, captured as M1."),
 ("T2.LR.B1.C1","hard_gate_not_graded","Same 20-word gate, captured as M1."),
 ("T2.GRA.B1.C1","hard_gate_not_graded","Same 20-word gate, captured as M1."),
]


def main():
    desc = list(csv.DictReader(DESC.open(encoding="utf-8")))
    all_ids = {r["descriptor_id"] for r in desc}

    rows = []
    for f in FEATURES:
        for ordinal, label, bands, ids in f["levels"]:
            rows.append({
                "feature_id": f["id"], "criterion": f["criterion"], "feature_name": f["name"],
                "feature_definition": f["definition"], "extraction_method": f["method"],
                "value_type": f["unit"], "level_ordinal": ordinal, "level_label": label,
                "anchor_bands": ";".join(str(b) for b in bands),
                "descriptor_ids": ";".join(ids),
                "observable_test": f["observable"], "controllable_test": f["controllable"],
            })
    with (OUT / "feature_levels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    with (OUT / "computed_measures.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["measure_id", "criterion", "measure_name", "definition", "role", "descriptor_ids"])
        for m in COMPUTED:
            w.writerow([m[0], m[1], m[2], m[3], m[4], ";".join(m[5])])

    with (OUT / "descriptor_coverage.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["descriptor_id", "band", "criterion_code", "status", "mapped_to", "note"])
        used = {}
        for f in FEATURES:
            for _, _, _, ids in f["levels"]:
                for i in ids:
                    used.setdefault(i, []).append(f["id"])
        for m in COMPUTED:
            for i in m[5]:
                used.setdefault(i, []).append(m[0])
        excl = {e[0]: (e[1], e[2]) for e in EXCLUDED}
        unaccounted = []
        for r in desc:
            i = r["descriptor_id"]
            if i in used:
                w.writerow([i, r["band"], r["criterion_code"], "mapped", ";".join(sorted(set(used[i]))), ""])
            elif i in excl:
                w.writerow([i, r["band"], r["criterion_code"], "excluded", "", f"{excl[i][0]}: {excl[i][1]}"])
            else:
                unaccounted.append(i)
                w.writerow([i, r["band"], r["criterion_code"], "UNACCOUNTED", "", ""])

    bad = [i for i in used if i not in all_ids]
    assert not bad, f"feature cites unknown descriptor_id: {bad}"
    assert not unaccounted, f"descriptor clauses mapped to nothing: {unaccounted}"

    print(f"features: {len(FEATURES)}  levels: {len(rows)}  computed measures: {len(COMPUTED)}")
    print(f"descriptor clauses: {len(desc)}  mapped: {sum(1 for r in desc if r['descriptor_id'] in used)}"
          f"  excluded: {sum(1 for r in desc if r['descriptor_id'] in excl and r['descriptor_id'] not in used)}"
          f"  unaccounted: {len(unaccounted)}")
    per = {}
    for f in FEATURES:
        per.setdefault(f["criterion"], []).append(f["id"])
    for c, ids in per.items():
        print(f"  {c}: {len(ids)} features {ids}")


if __name__ == "__main__":
    main()
