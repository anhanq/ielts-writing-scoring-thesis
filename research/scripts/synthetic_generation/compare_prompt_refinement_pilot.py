#!/usr/bin/env python3
"""Offline comparison of 18 new refinement essays and six frozen CURRENT essays.

Uses examiner reviews, never intended targets as labels. No API calls or selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path
from scripts.synthetic_generation import generate_prompt_refinement_pilot as pilot
from scripts.synthetic_generation import compare_error_profile_pilot as review
from scripts.synthetic_generation import compare_prompt_bounds_pilot as metrics


def make_row(mapping: dict, score: dict, language: dict | None, word_count: int,
             attempts: int, input_tokens: int, output_tokens: int, historical: bool) -> dict:
    values = score['scores']
    observed = ({c: float(metrics.band(values[c], c)) for c in pilot.CRITERIA}
                if all(values[c] is not None for c in pilot.CRITERIA) else None)
    return {
        'review_id': mapping['review_id'], 'synthetic_id': mapping['synthetic_id'],
        'condition': mapping['condition'], 'prompt_id': mapping['source_prompt_id'],
        'pair_id': mapping['pair_id'], 'replicate': mapping['replicate'],
        'reference_id': mapping.get('reference_id', mapping['review_id']),
        'historical_reference': historical, 'lexical_applicable': mapping['source_prompt_id'] == 'OQ_54',
        'lexical_applied': mapping.get('lexical_applied', False),
        'structural_applied': mapping.get('structural_applied', False),
        'assigned_profile_id': mapping['assigned_profile_id'],
        'selected_categories': mapping['error_category_ids'],
        'scores': observed, 'targets': mapping['component_targets'],
        'bounds': mapping['component_bounds'], 'overall_target': mapping['intended_overall_band'],
        'naturalness': score.get('naturalness'), 'control_review': score.get('control_review'),
        'notes': score.get('notes', ''), 'language_review': language,
        'word_count': word_count, 'attempt_count': attempts,
        'input_tokens': input_tokens, 'output_tokens': output_tokens}


def build_report(run: Path, scores_path: Path, language_path: Path | None, config_path: Path) -> dict:
    bundle = pilot.load_bundle(config_path)
    jobs = pilot.prepare_jobs(bundle)
    manifest_path = run / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    settings = bundle['config']['generator']
    if (manifest['run_kind'] != pilot.RUN_KIND or manifest['candidate_count'] != 18
            or manifest['config'] != pilot.frozen_config(bundle, settings, jobs)
            or any(x['status'] != pilot.gen.CANDIDATE for x in manifest['items'].values())):
        raise ValueError('Expected all 18 candidates from the unchanged refinement run')
    pilot.verify_run(run, manifest, jobs, settings)
    mapping_path = run / 'id_mapping_private.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))['items']
    ids = {f'J{i:03d}' for i in range(1, 19)}
    if (len(mapping) != 18 or {r['review_id'] for r in mapping} != ids
            or {r['synthetic_id'] for r in mapping} != {j['synthetic_id'] for j in jobs}):
        raise ValueError('New essay mapping is incomplete')
    score_document = json.loads(scores_path.read_text(encoding='utf-8'))
    if score_document.get('label_source') != bundle['snapshot']['reviewer_metadata']['label_source']:
        raise ValueError('Primary comparison requires the same label source as historical CURRENT')
    scores = review.read_scores(scores_path, ids)
    neutral = [json.loads(x) for x in (run / 'scoring_inputs.jsonl').read_text(encoding='utf-8').splitlines()]
    texts = {r['review_id']: r['essay'] for r in neutral}
    if len(neutral) != 18 or set(texts) != ids:
        raise ValueError('Scoring input IDs changed')
    language = review.read_language_review(language_path, texts, set(bundle['categories']))
    rows = []
    for item in bundle['snapshot']['items']:
        m = dict(item['mapping'], review_id=item['reference_id'], condition='CURRENT')
        rows.append(make_row(m, item['score_review'], item['language_review'], item['word_count'],
                             item['historical_attempt_count'], item['historical_input_tokens'],
                             item['historical_output_tokens'], True))
    for m in mapping:
        rid = m['review_id']
        item = manifest['items'][m['synthetic_id']]
        if any(m.get(k) != item[k] for k in pilot.ITEM_KEYS if k != 'prompt_text'):
            raise ValueError('Mapping differs from frozen manifest')
        usage = [a.get('usage') or {} for a in item['attempts']]
        rows.append(make_row(m, scores[rid], language.get(rid), item['word_count'], len(item['attempts']),
                             sum(u.get('input_tokens') or 0 for u in usage),
                             sum(u.get('output_tokens') or 0 for u in usage), False))
    by_arm = {c: metrics.metrics([r for r in rows if r['condition'] == c]) for c in pilot.COMPARISON_CONDITIONS}
    by_prompt = {pid: {c: metrics.metrics([r for r in rows if r['prompt_id'] == pid and r['condition'] == c])
                      for c in pilot.COMPARISON_CONDITIONS} for pid in pilot.PROMPTS}
    # Every arm retains preselected tendencies. The reused helper keys this analysis on ERROR.
    language_metrics = {c: review.language_metrics([dict(r, condition='ERROR') for r in rows if r['condition'] == c])
                        for c in pilot.COMPARISON_CONDITIONS}
    paths = [manifest_path, mapping_path, scores_path, config_path,
             resolve_project_path(bundle['config']['current_method_snapshot']['path'])]
    if language_path:
        paths.append(language_path)
    return {
        'report_kind': 'prompt_refinement_historical_current_comparison_v1',
        'status': 'complete_scores' if all(r['scores'] is not None for r in rows) else 'partial_new_scores',
        'label_source': score_document['label_source'],
        'new_reviewer_metadata': {k: score_document.get(k) for k in ('reviewer_id', 'scored_at', 'tool_assistance', 'blinding_status')},
        'historical_reviewer_metadata': bundle['snapshot']['reviewer_metadata'],
        'source_files': [{'path': str(p), 'sha256': sha256_file(p)} for p in paths],
        'metrics_by_condition': by_arm, 'metrics_by_prompt_condition': by_prompt,
        'language_by_condition': language_metrics, 'items': rows,
        'planned_contrasts': {
            'lexical': {'question_scope': ['OQ_54'], 'comparisons': [['L', 'CURRENT'], ['LP', 'P']],
                        'note': 'Two essays per arm; CURRENT comparison is historical. Do not use pooled six-essay L effects.'},
            'structural': {'question_scope': list(pilot.PROMPTS), 'comparisons': [['P', 'CURRENT'], ['LP', 'L']],
                           'note': 'Inspect each prompt and profile slot; CURRENT comparison is historical.'},
            'no_lexical_intervention': {'question_scope': ['OQ_39', 'OQ_55'],
                                      'note': 'L repeats CURRENT requests; LP repeats P requests. These are separate draws, not lexical treatments.'}},
        'selection_stage': {'applied': False, 'note': 'All candidates retained. No post-hoc band selection or quota applied.'},
        'limits': 'Three reused development questions; two samples per condition/question. '
                  'CURRENT consists of historical ERROR essays with frozen reviews. '
                  'Unknown reviewer metadata remain unknown. Added prompt length and generation time may confound contrasts. '
                  'This report does not establish generalisation, a statistical winner, or student-model utility.'}


def render_markdown(report: dict) -> str:
    fmt = metrics.display
    lines = ['# Prompt-refinement comparison', '', f'Status: {report["status"]}. Score source: {report["label_source"]}.',
             '', 'CURRENT = six historical ERROR essays. L/P/LP = 18 newly generated essays.',
             'All analyses below are before selection. Lower target MAE does not by itself establish higher quality.', '',
             '## All-question descriptive results', '',
             '| Method | Scored | Component MAE | GRA MAE | LR MAE | Any score above ceiling | All four within bounds |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for c, m in report['metrics_by_condition'].items():
        lines.append(f'| {c} | {m["scored_n"]}/{m["planned_n"]} | {fmt(m["component_mae"])} | '
                     f'{fmt(m["mae_by_component"]["GRA"])} | {fmt(m["mae_by_component"]["LR"])} | '
                     f'{m["any_component_above_upper_n"]} | {m["all_four_within_bounds_n"]} |')
    lines += ['', '| Method | Natural | Fairly natural | Slightly forced | Clearly forced | Unrated |',
              '|---|---:|---:|---:|---:|---:|']
    for c, m in report['metrics_by_condition'].items():
        values = [str(m['naturalness'].get(k, 0)) for k in review.NATURALNESS]
        lines.append(f'| {c} | ' + ' | '.join(values) + f' | {m["planned_n"] - sum(m["naturalness"].values())} |')
    lines += ['', '## Prompt-specific results', '',
              'Lexical changes apply only to OQ_54: compare L vs CURRENT and LP vs P there.',
              'On OQ_39/OQ_55, L is unchanged input and LP equals P input. Keep these draws but do not interpret them as lexical effects.', '',
              '| Question | Method | Scored | Component MAE | GRA MAE | LR MAE | Naturalness counts |',
              '|---|---|---:|---:|---:|---:|---|']
    for pid, arms in report['metrics_by_prompt_condition'].items():
        for c, m in arms.items():
            counts = ', '.join(f'{k}: {v}' for k, v in m['naturalness'].items()) or 'Not reviewed'
            lines.append(f'| {pid} | {c} | {m["scored_n"]}/2 | {fmt(m["component_mae"])} | '
                         f'{fmt(m["mae_by_component"]["GRA"])} | {fmt(m["mae_by_component"]["LR"])} | {counts} |')
    lines += ['', '## Observed language issues', '',
              '| Method | Reviewed | Both selected types observed / reviewed | Grammar+punctuation / 100 words | SVA share |',
              '|---|---:|---:|---:|---:|']
    for c, m in report['language_by_condition'].items():
        both = sum(x['both_selected_observed'] for x in m['selected_profile_observation'])
        lines.append(f'| {c} | {m["reviewed_n"]}/6 | {both}/{m["reviewed_n"]} | '
                     f'{fmt(m["grammar_punctuation_per_100_words"])} | {fmt(m["sva_grammar_occurrence_share"])} |')
    lines += ['', 'Missing reviews are unknown, not zero errors. Presence of selected types is not full profile fidelity.',
              '', '## Matched slots', '',
              '| Slot | Method | ID | TR / CC / LR / GRA | Naturalness | Control |',
              '|---|---|---|---|---|---|']
    for r in sorted(report['items'], key=lambda r: (r['pair_id'], pilot.COMPARISON_CONDITIONS.index(r['condition']))):
        scores = ' / '.join(f'{r["scores"][c]:g}' for c in pilot.CRITERIA) if r['scores'] else 'Not scored'
        lines.append(f'| {r["pair_id"]} | {r["condition"]} | {r["review_id"]} | {scores} | '
                     f'{r["naturalness"] or "Not reviewed"} | {r["control_review"] or "Not reviewed"} |')
    lines += ['', 'Historical token/attempt totals in JSON describe the earlier run; they are not new expenditure.',
              'Review/source metadata, category counts, bounds, and contrast scopes are preserved in comparison.json.',
              '', report['limits'], '']
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=pilot.CONFIG)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--language-review', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    run = args.run_dir or resolve_project_path(config['recommended_run_dir'])
    historical = resolve_project_path(config['source_run_manifest']['path']).parent
    if any(args.out_dir.resolve().is_relative_to(p.resolve()) for p in (run, historical)):
        raise ValueError('Comparison must stay outside frozen generation runs')
    if args.out_dir.exists():
        raise ValueError('Use a new comparison output directory')
    report = build_report(run, args.scores, args.language_review, args.config)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.out_dir / 'comparison.json', report)
    atomic_write_text(args.out_dir / 'comparison.md', render_markdown(report))
    print(f'Saved comparison to {args.out_dir}; no model calls, scores inferred, or selection applied')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f'Comparison stopped: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc
