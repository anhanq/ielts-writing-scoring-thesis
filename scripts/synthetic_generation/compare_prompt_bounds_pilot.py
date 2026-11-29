#!/usr/bin/env python3
"""Compare the 24 prompt-bounds essays after independent criterion scoring.

The score source is a filled copy of examiner_scores_template.json, kept
outside the frozen generation run. No API calls are made by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path
from scripts.synthetic_generation import generate_prompt_bounds_pilot as pilot

NATURALNESS = ('Tự nhiên', 'Khá tự nhiên', 'Hơi gượng', 'Gượng rõ')
CONTROL = ('Đạt', 'Đạt một phần', 'Không đạt', 'Chưa chắc')


def band(value: Any, field: str) -> Decimal:
    if type(value) not in (int, float):
        raise ValueError(f'{field}: expected numeric band')
    result = Decimal(str(value))
    if not result.is_finite() or not Decimal(0) <= result <= Decimal(9) or result * 2 != int(result * 2):
        raise ValueError(f'{field}: expected 0–9 in 0.5 steps')
    return result


def read_scores(path: Path, expected_ids: set[str]) -> dict[str, dict]:
    source = json.loads(path.read_text(encoding='utf-8'))
    rows = source.get('items')
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError('Score file must contain every neutral ID exactly once, including unscored items')
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Each score row must be an object')
        rid = row.get('review_id')
        if rid not in expected_ids or rid in result:
            raise ValueError(f'Unexpected or duplicate review ID: {rid}')
        scores = row.get('scores')
        if not isinstance(scores, dict) or set(scores) != set(pilot.CRITERIA):
            raise ValueError(f'{rid}: expected TR/CC/LR/GRA scores')
        present = [scores[key] is not None for key in pilot.CRITERIA]
        if any(present) and not all(present):
            raise ValueError(f'{rid}: enter all four scores together or leave all blank')
        if all(present):
            row['_scores'] = {key: band(scores[key], f'{rid}/{key}') for key in pilot.CRITERIA}
        else:
            row['_scores'] = None
        if row.get('naturalness') not in (None, *NATURALNESS):
            raise ValueError(f'{rid}: invalid naturalness category')
        if row.get('control_review') not in (None, *CONTROL):
            raise ValueError(f'{rid}: invalid control review category')
        result[rid] = row
    return result


def average(values: list[Decimal]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def metrics(rows: list[dict]) -> dict:
    scored = [row for row in rows if row['scores'] is not None]
    comp_errors = {criterion: [] for criterion in pilot.CRITERIA}
    mean_errors = []
    within, above, below = 0, 0, 0
    for row in scored:
        scores = {key: Decimal(str(value)) for key, value in row['scores'].items()}
        targets = row['targets']
        bounds = row['bounds']
        for criterion in pilot.CRITERIA:
            comp_errors[criterion].append(scores[criterion] - Decimal(str(targets[criterion])))
        mean_errors.append(sum(scores.values()) / 4 - Decimal(str(row['overall_target'])))
        within += all(Decimal(str(bounds[c]['lower'])) <= scores[c] <= Decimal(str(bounds[c]['upper']))
                      for c in pilot.CRITERIA)
        above += any(scores[c] > Decimal(str(bounds[c]['upper'])) for c in pilot.CRITERIA)
        below += any(scores[c] < Decimal(str(bounds[c]['lower'])) for c in pilot.CRITERIA)
    all_errors = [error for values in comp_errors.values() for error in values]
    return {
        'planned_n': len(rows), 'scored_n': len(scored),
        'attempts_total': sum(row['attempt_count'] for row in rows),
        'input_tokens_total': sum(row['input_tokens'] for row in rows),
        'output_tokens_total': sum(row['output_tokens'] for row in rows),
        'component_mae': average([abs(x) for x in all_errors]),
        'mae_by_component': {c: average([abs(x) for x in values]) for c, values in comp_errors.items()},
        'task2_mean_mae': average([abs(x) for x in mean_errors]),
        'task2_mean_signed_bias': average(mean_errors),
        'all_four_within_bounds_n': within,
        'any_component_above_upper_n': above,
        'any_component_below_lower_n': below,
        'naturalness': dict(Counter(row['naturalness'] for row in rows if row['naturalness'])),
        'control_review': dict(Counter(row['control_review'] for row in rows if row['control_review'])),
    }


def build_report(run: Path, scores_path: Path) -> dict:
    config = pilot.load_bundle()
    jobs = pilot.prepare_jobs(config)
    manifest_path = run / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    settings = manifest['config']['generator']
    if (manifest.get('run_kind') != pilot.RUN_KIND
            or manifest['config'] != pilot.frozen_config(config, settings, jobs)
            or manifest.get('candidate_count') != 24
            or any(item['status'] != pilot.gen.CANDIDATE
                   for item in manifest['items'].values())):
        raise ValueError('Expected a complete run with the current frozen pilot configuration')
    pilot.verify_run(run, manifest, jobs, settings)
    mapping_path = run / 'id_mapping_private.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))['items']
    if len(mapping) != 24 or len({row['review_id'] for row in mapping}) != 24:
        raise ValueError('Private ID mapping is incomplete')
    scores = read_scores(scores_path, {row['review_id'] for row in mapping})
    rows = []
    for item in mapping:
        rid = item['review_id']
        score_row = scores[rid]
        values = score_row['_scores']
        generated = manifest['items'][item['synthetic_id']]
        usages = [attempt.get('usage') or {} for attempt in generated['attempts']]
        rows.append({'review_id': rid, 'synthetic_id': item['synthetic_id'],
                     'condition': item['condition'], 'prompt_id': item['source_prompt_id'],
                     'replicate': item['replicate'],
                     'attempt_count': len(generated['attempts']),
                     'input_tokens': sum((usage.get('input_tokens') or 0) for usage in usages),
                     'output_tokens': sum((usage.get('output_tokens') or 0) for usage in usages),
                     'scores': ({key: float(value) for key, value in values.items()}
                                if values is not None else None),
                     'targets': item['component_targets'], 'bounds': item['component_bounds'],
                     'overall_target': item['intended_overall_band'],
                     'naturalness': score_row.get('naturalness'),
                     'control_review': score_row.get('control_review'),
                     'notes': score_row.get('notes', '')})
    return {
        'report_kind': 'prompt_bounds_pilot_comparison_v1',
        'label_source': json.loads(scores_path.read_text(encoding='utf-8')).get('label_source', 'unspecified'),
        'status': 'complete_scores' if all(row['scores'] is not None for row in rows) else 'partial_scores',
        'source_files': [{'path': str(path), 'sha256': sha256_file(path)}
                         for path in (manifest_path, mapping_path, scores_path)],
        'metrics_by_condition': {condition: metrics([row for row in rows if row['condition'] == condition])
                                 for condition in pilot.CONDITIONS},
        'metrics_by_prompt_condition': {
            pid: {condition: metrics([row for row in rows
                                      if row['prompt_id'] == pid and row['condition'] == condition])
                  for condition in pilot.CONDITIONS}
            for pid in pilot.PROMPTS},
        'items': rows,
        'interpretation_limit': 'Three development prompts with two generations per arm. '
            'Targets and bounds are design choices, not examiner labels or proven score guarantees.',
    }


def display(value: Any, digits: int = 3) -> str:
    return '—' if value is None else f'{value:.{digits}f}'


def render_markdown(report: dict) -> str:
    lines = ['# Pilot target và bounds — bảng so sánh', '',
             f"Nguồn điểm: **{report['label_source']}**. Trạng thái: **{report['status']}**.", '',
             'MAE 4 component là chỉ số chính; giữ riêng độ tự nhiên và mức đạt control.', '',
             '| Phương án | n/6 | MAE 4 component ↓ | TR ↓ | CC ↓ | LR ↓ | GRA ↓ | MAE mean ↓ | Bias mean | 4 trong khoảng | Vượt trần | Dưới sàn |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for condition, values in report['metrics_by_condition'].items():
        per = values['mae_by_component']
        lines.append(f"| {condition} | {values['scored_n']}/6 | {display(values['component_mae'])} | "
            f"{display(per['TR'])} | {display(per['CC'])} | {display(per['LR'])} | "
            f"{display(per['GRA'])} | {display(values['task2_mean_mae'])} | "
            f"{display(values['task2_mean_signed_bias'])} | {values['all_four_within_bounds_n']} | "
            f"{values['any_component_above_upper_n']} | {values['any_component_below_lower_n']} |")
    lines += ['', '| Phương án | Attempts | Input tokens | Output tokens |',
              '|---|---:|---:|---:|']
    for condition, values in report['metrics_by_condition'].items():
        lines.append(f"| {condition} | {values['attempts_total']} | "
                     f"{values['input_tokens_total']} | {values['output_tokens_total']} |")
    lines += ['', '## Theo từng đề', '',
              '| Đề | P0: MAE component; n/2 | P1 | P2 | P3 |',
              '|---|---|---|---|---|']
    for pid, variants in report['metrics_by_prompt_condition'].items():
        cells = [f"{display(variants[c]['component_mae'])}; {variants[c]['scored_n']}/2"
                 for c in pilot.CONDITIONS]
        lines.append(f"| {pid} | {' | '.join(cells)} |")
    lines += ['', '## Từng bài', '',
              'Điểm và target theo thứ tự TR / CC / LR / GRA; mean chưa làm tròn. '
              'Ô trống là chưa có đủ bốn điểm.', '',
              '| ID | Đề | Phương án | Lần | Điểm đã nhập | Target | Mean → target | '
              'Tự nhiên | Control | Attempts |',
              '|---|---|---|---:|---|---|---|---|---|---:|']
    for item in sorted(report['items'], key=lambda row: (row['prompt_id'], row['condition'], row['replicate'])):
        values = item['scores']
        grades = '—' if values is None else ' / '.join(f'{values[c]:g}' for c in pilot.CRITERIA)
        target = ' / '.join(f"{item['targets'][c]:g}" for c in pilot.CRITERIA)
        mean = '—' if values is None else f"{sum(values.values()) / 4:g} → {item['overall_target']:g}"
        lines.append(f"| {item['review_id']} | {item['prompt_id']} | {item['condition']} | "
                     f"{item['replicate']} | {grades} | {target} | {mean} | "
                     f"{item['naturalness'] or '—'} | {item['control_review'] or '—'} | "
                     f"{item['attempt_count']} |")
    lines += ['', '## Control và độ tự nhiên', '',
              '| Phương án | Control: Đạt / Một phần / Không / Chưa chắc | Tự nhiên | Khá tự nhiên | Hơi gượng | Gượng rõ |',
              '|---|---|---:|---:|---:|---:|']
    for condition, values in report['metrics_by_condition'].items():
        control, natural = values['control_review'], values['naturalness']
        cells = ' / '.join(str(control.get(key, 0)) for key in pilot_control_order())
        lines.append(f"| {condition} | {cells} | "
                     + ' | '.join(str(natural.get(key, 0)) for key in NATURALNESS) + ' |')
    lines += ['', 'Các số 0 trong bảng review là số nhãn đã nhập ở mức đó; '
                  'hãy xem `scored_n` và file nguồn để biết bài nào còn chưa chấm/review.', '',
              '## Nguồn và giới hạn', '', report['interpretation_limit'], '',
              'File JSON đi kèm chứa điểm, target và bounds theo từng bài; '
              'không gửi file này cho examiner trước khi chấm.', '']
    return '\n'.join(lines)


def pilot_control_order() -> tuple[str, ...]:
    return CONTROL


def compare(run: Path, scores_path: Path, out_dir: Path) -> dict:
    run, scores_path, out_dir = run.resolve(), scores_path.resolve(), out_dir.resolve()
    if out_dir.exists():
        raise ValueError('Output directory exists; choose a new comparison directory')
    if scores_path.is_relative_to(run):
        raise ValueError('Fill a copy of the score template outside the frozen run')
    report = build_report(run, scores_path)
    out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(out_dir / 'comparison.json', report)
    atomic_write_text(out_dir / 'comparison.md', render_markdown(report))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=resolve_project_path(
        'experiments/prompt_bounds_pilot/v1/runs/run_01'))
    parser.add_argument('--scores', type=Path, required=True,
                        help='Filled copy of examiner_scores_template.json outside the run')
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='New directory for researcher-only comparison files')
    args = parser.parse_args(argv)
    try:
        report = compare(args.run_dir, args.scores, args.out_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f'Comparison stopped: {exc}\n')
    counts = [f"{condition}={values['scored_n']}/6"
              for condition, values in report['metrics_by_condition'].items()]
    print('Saved comparison (' + ', '.join(counts) + ') to ' + str(args.out_dir))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
