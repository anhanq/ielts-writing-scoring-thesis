#!/usr/bin/env python3
"""Offline BASE/ERROR comparison after independent scoring and optional error review.

Never infers observed error types from the assigned profiles. No API calls.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path
from scripts.synthetic_generation import generate_error_profile_pilot as pilot
from scripts.synthetic_generation import compare_prompt_bounds_pilot as prior

GRAMMAR_CATEGORIES = {'ART', 'PREP', 'SVA', 'VERB', 'REL', 'TENSE', 'NUM',
                      'LINK', 'ORDER', 'PUNC', 'PAR', 'MOD', 'APOS', 'FRAG'}


NATURALNESS = ('Natural', 'Fairly natural', 'Slightly forced', 'Clearly forced')
CONTROL = ('Met', 'Partially met', 'Not met', 'Uncertain')


def read_scores(path: Path, expected_ids: set[str]) -> dict:
    """Accept English labels and legacy Vietnamese labels; emit English labels."""
    source = json.loads(path.read_text(encoding='utf-8'))
    rows = source.get('items')
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError('Score file must contain every neutral ID exactly once')
    aliases = {
        'naturalness': dict(zip(prior.NATURALNESS, NATURALNESS)),
        'control_review': dict(zip(prior.CONTROL, CONTROL)),
    }
    allowed = {'naturalness': NATURALNESS, 'control_review': CONTROL}
    result = {}
    for original in rows:
        if not isinstance(original, dict):
            raise ValueError('Each score row must be an object')
        row = dict(original)
        rid = row.get('review_id')
        if rid not in expected_ids or rid in result:
            raise ValueError(f'Unexpected or duplicate review ID: {rid}')
        scores = row.get('scores')
        if not isinstance(scores, dict) or set(scores) != set(pilot.CRITERIA):
            raise ValueError(f'{rid}: expected TR/CC/LR/GRA scores')
        present = [scores[key] is not None for key in pilot.CRITERIA]
        if any(present) and not all(present):
            raise ValueError(f'{rid}: enter all four scores together or leave all blank')
        row['_scores'] = ({key: prior.band(scores[key], f'{rid}/{key}')
                           for key in pilot.CRITERIA} if all(present) else None)
        for field, values in allowed.items():
            value = row.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f'{rid}: invalid {field} category')
            value = aliases[field].get(value, value)
            if value not in (None, *values):
                raise ValueError(f'{rid}: invalid {field} category')
            row[field] = value
        result[rid] = row
    return result


def read_language_review(path: Path | None, texts: dict, categories: set) -> dict:
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding='utf-8'))['items']
    if len(rows) != len(texts) or {r['review_id'] for r in rows} != set(texts):
        raise ValueError('Language review must retain all neutral IDs exactly once')
    result = {}
    for row in rows:
        rid, errors = row['review_id'], row.get('observed_errors')
        if type(row.get('reviewed')) is not bool:
            raise ValueError(f'{rid}: reviewed must be true or false')
        if not row['reviewed']:
            if errors is not None:
                raise ValueError(f'{rid}: unreviewed errors must be null')
        else:
            if not isinstance(errors, list):
                raise ValueError(f'{rid}: reviewed errors must be a list, possibly empty')
            spans = []
            for error in errors:
                quote, start = error.get('quote'), error.get('start_char')
                if (error.get('category_id') not in categories | {'OTHER'}
                        or not isinstance(quote, str) or not quote.strip()
                        or type(start) is not int or start < 0
                        or texts[rid][start:start + len(quote)] != quote
                        or not isinstance(error.get('suggested_correction'), str)
                        or not error['suggested_correction'].strip()
                        or not isinstance(error.get('explanation'), str)
                        or not error['explanation'].strip()):
                    raise ValueError(f'{rid}: error needs valid category, exact span, correction and reason')
                end = start + len(quote)
                if any(start < old_end and end > old_start for old_start, old_end in spans):
                    raise ValueError(f'{rid}: overlapping spans; choose one focal category per occurrence')
                spans.append((start, end))
        result[rid] = row
    return result


def language_metrics(rows: list[dict]) -> dict:
    reviewed = [r for r in rows if r['language_review'] and r['language_review']['reviewed']]
    counts = Counter(e['category_id'] for r in reviewed for e in r['language_review']['observed_errors'])
    n_errors = sum(counts.values())
    n_grammar = sum(n for category, n in counts.items() if category in GRAMMAR_CATEGORIES)
    n_words = sum(r['word_count'] for r in reviewed)
    # Count a category once per essay as well as counting individual occurrences.
    presence = Counter(c for r in reviewed for c in {
        e['category_id'] for e in r['language_review']['observed_errors']})
    assigned = [r for r in reviewed if r['condition'] == 'ERROR']
    adherence = []
    for row in assigned:
        seen = {e['category_id'] for e in row['language_review']['observed_errors']}
        planned = set(row['selected_categories'])
        adherence.append({'review_id': row['review_id'], 'selected': sorted(planned),
                          'observed_selected': sorted(planned & seen),
                          'other_observed': sorted(seen - planned),
                          'both_selected_observed': planned <= seen})
    return {'reviewed_n': len(reviewed), 'observed_occurrences': dict(counts),
            'essays_with_category': dict(presence), 'distinct_known_types': len(set(counts) - {'OTHER'}),
            'language_issues_per_100_words': (100 * n_errors / n_words if n_words else None),
            'grammar_punctuation_per_100_words': (100 * n_grammar / n_words if n_words else None),
            'sva_grammar_occurrence_share': counts['SVA'] / n_grammar if n_grammar else None,
            'grammar_punctuation_category_ids': sorted(GRAMMAR_CATEGORIES),
            'selected_profile_observation': adherence,
            'note': 'Observed errors only. More types or fewer SVA errors do not establish quality; '
                    'selected-type presence does not establish naturalness or target adherence.'}


def build_report(run: Path, scores_path: Path, language_path: Path | None, config_path: Path) -> dict:
    bundle = pilot.load_bundle(config_path)
    jobs = pilot.prepare_jobs(bundle)
    manifest_path = run / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    settings = manifest['config']['generator']
    if (manifest['run_kind'] != pilot.RUN_KIND
            or manifest['config'] != pilot.frozen_config(bundle, settings, jobs)
            or manifest.get('candidate_count') != 12
            or any(i['status'] != pilot.gen.CANDIDATE for i in manifest['items'].values())):
        raise ValueError('Expected a complete frozen 12-essay error-profile run')
    pilot.verify_run(run, manifest, jobs, settings)
    mapping_path = run / 'id_mapping_private.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))['items']
    if len(mapping) != 12 or {r['review_id'] for r in mapping} != {f'H{i:03d}' for i in range(1, 13)}:
        raise ValueError('Private ID mapping is incomplete')
    scores = read_scores(scores_path, {r['review_id'] for r in mapping})
    neutral = [json.loads(line) for line in (run / 'scoring_inputs.jsonl').read_text(encoding='utf-8').splitlines()]
    texts = {r['review_id']: r['essay'] for r in neutral}
    language = read_language_review(language_path, texts, set(bundle['categories']))
    rows = []
    for item in mapping:
        rid = item['review_id']
        source = scores[rid]
        values = source['_scores']
        generated = manifest['items'][item['synthetic_id']]
        usages = [a.get('usage') or {} for a in generated['attempts']]
        rows.append({'review_id': rid, 'synthetic_id': item['synthetic_id'],
                     'condition': item['condition'], 'prompt_id': item['source_prompt_id'],
                     'pair_id': item['pair_id'], 'replicate': item['replicate'],
                     'assigned_profile_id': item['assigned_profile_id'],
                     'selected_categories': item['error_category_ids'],
                     'word_count': generated['word_count'],
                     'attempt_count': len(generated['attempts']),
                     'input_tokens': sum(u.get('input_tokens') or 0 for u in usages),
                     'output_tokens': sum(u.get('output_tokens') or 0 for u in usages),
                     'scores': {k: float(v) for k, v in values.items()} if values else None,
                     'targets': item['component_targets'], 'bounds': item['component_bounds'],
                     'overall_target': item['intended_overall_band'],
                     'naturalness': source.get('naturalness'),
                     'control_review': source.get('control_review'), 'notes': source.get('notes', ''),
                     'language_review': language.get(rid)})
    paths = [manifest_path, mapping_path, scores_path]
    if language_path:
        paths.append(language_path)
    return {'report_kind': 'preselected_error_profile_comparison_v1',
            'label_source': json.loads(scores_path.read_text(encoding='utf-8')).get('label_source'),
            'status': 'complete_scores' if all(r['scores'] for r in rows) else 'partial_scores',
            'source_files': [{'path': str(p), 'sha256': sha256_file(p)} for p in paths],
            'metrics_by_condition': {c: prior.metrics([r for r in rows if r['condition'] == c])
                                     for c in pilot.CONDITIONS},
            'metrics_by_prompt_condition': {pid: {
                c: prior.metrics([r for r in rows if r['prompt_id'] == pid and r['condition'] == c])
                for c in pilot.CONDITIONS} for pid in pilot.PROMPTS},
            'language_by_condition': {c: language_metrics([r for r in rows if r['condition'] == c])
                                     for c in pilot.CONDITIONS},
            'items': rows,
            'limits': 'Three reused development questions, two samples per arm per question. '
                      'No statistical winner, frequency-matching claim or downstream benefit is established. '
                      'Missing language review is unknown, not zero errors. '
                      'Historical B essays are not pooled with this run.'}


def render_markdown(report: dict) -> str:
    fmt = prior.display
    lines = ['# Preselected error profiles — comparison', '',
             f'Score source: {report["label_source"]}; status: {report["status"]}.', '',
             '| Condition | Scored / planned | Four-component MAE | MAE GRA | MAE LR | Task 2 mean MAE | Any component above ceiling |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for condition, m in report['metrics_by_condition'].items():
        lines.append(f'| {condition} | {m["scored_n"]}/{m["planned_n"]} | {fmt(m["component_mae"])} | '
                     f'{fmt(m["mae_by_component"]["GRA"])} | {fmt(m["mae_by_component"]["LR"])} | '
                     f'{fmt(m["task2_mean_mae"])} | {m["any_component_above_upper_n"]} |')
    lines += ['', '| Condition | Natural | Fairly natural | Slightly forced | Clearly forced | Naturalness not reviewed |',
              '|---|---:|---:|---:|---:|---:|']
    for condition, m in report['metrics_by_condition'].items():
        counts = m['naturalness']
        cells = [str(counts.get(k, 0)) for k in NATURALNESS]
        lines.append(f'| {condition} | ' + ' | '.join(cells)
                     + f' | {m["planned_n"] - sum(counts.values())} |')
    lines += ['', '| Question | BASE Four-component MAE; n | ERROR Four-component MAE; n |', '|---|---|---|']
    for pid, variants in report['metrics_by_prompt_condition'].items():
        cells = [f'{fmt(variants[c]["component_mae"])}; {variants[c]["scored_n"]}/2'
                 for c in pilot.CONDITIONS]
        lines.append(f'| {pid} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Observed errors', '',
              'Requested errors are not assumed to occur. More error types do not automatically mean higher quality.', '',
              '| Condition | Reviewed / 6 | Observed types (excluding OTHER) | Language issues / 100 words | Grammar+punctuation / 100 words | SVA share of grammar+punctuation |',
              '|---|---:|---:|---:|---:|---:|']
    for c, m in report['language_by_condition'].items():
        types = str(m['distinct_known_types']) if m['reviewed_n'] else '—'
        lines.append(f'| {c} | {m["reviewed_n"]}/6 | {types} | '
                     f'{fmt(m["language_issues_per_100_words"])} | '
                     f'{fmt(m["grammar_punctuation_per_100_words"])} | {fmt(m["sva_grammar_occurrence_share"])} |')
    lines += ['', '| Category | BASE: occurrences / essays | ERROR: occurrences / essays |', '|---|---|---|']
    categories = sorted({k for m in report['language_by_condition'].values()
                         for k in m['observed_occurrences']})
    for category in categories:
        cells = []
        for c in pilot.CONDITIONS:
            m = report['language_by_condition'][c]
            cells.append(f'{m["observed_occurrences"].get(category, 0)} / '
                         f'{m["essays_with_category"].get(category, 0)}'
                         if m['reviewed_n'] else '—')
        lines.append(f'| {category} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## By matched slot', '',
              '| ID | Slot | Condition | Applied profile | TR / CC / LR / GRA | Control | Observed error categories |',
              '|---|---|---|---|---|---|---|']
    for r in sorted(report['items'], key=lambda r: (r['pair_id'], r['condition'])):
        scores = ' / '.join(f'{r["scores"][c]:g}' for c in pilot.CRITERIA) if r['scores'] else '—'
        review = r['language_review']
        seen = (', '.join(sorted({e['category_id'] for e in review['observed_errors']})) or 'No errors found'
                if review and review['reviewed'] else 'Not reviewed')
        profile = r['assigned_profile_id'] if r['condition'] == 'ERROR' else 'None'
        lines.append(f'| {r["review_id"]} | {r["pair_id"]} | {r["condition"]} | {profile} | '
                     f'{scores} | {r["control_review"] or "Not reviewed"} | {seen} |')
    lines += ['', report['limits'], '', 'Evidence, selected-profile observations and additional metrics are recorded in comparison.json.', '']
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=pilot.CONFIG)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--language-review', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run_dir or resolve_project_path(
        json.loads(args.config.read_text(encoding='utf-8'))['recommended_run_dir'])
    if args.out_dir.resolve().is_relative_to(run.resolve()):
        raise ValueError('Comparison output must stay outside the frozen run')
    report = build_report(run, args.scores, args.language_review, args.config)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.out_dir / 'comparison.json', report)
    atomic_write_text(args.out_dir / 'comparison.md', render_markdown(report))
    print(f'Saved comparison to {args.out_dir}; no labels inferred and no API calls')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f'Comparison stopped: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc
