#!/usr/bin/env python3
"""Generate the 24 P0/P1/P2/P3 prompt-bounds pilot essays.

--preview constructs all requests offline. Only main() loads an API key or SDK.
The target tuple/bounds are generation instructions and never observed labels.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import re
import sys
from pathlib import Path
from string import Template
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path
from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.synthetic_generation import generate_fresh_prompt_pilot as fresh

CONFIG = ROOT / 'experiments/prompt_bounds_pilot/v1/batch_config.json'
RUN_KIND = 'prompt_bounds_four_arm_pilot_v1'
CONDITIONS = ('P0', 'P1', 'P2', 'P3')
PROMPTS = ('OQ_54', 'OQ_39', 'OQ_55')
CRITERIA = ('TR', 'CC', 'LR', 'GRA')
ITEM_KEYS = ('synthetic_id', 'condition', 'replicate', 'source_prompt_id',
             'canonical_prompt_id', 'prompt_text', 'intended_overall_band',
             'source_card_id', 'source_profile_record_id')


def checked_ref(ref: dict) -> Path:
    path = resolve_project_path(ref['path'])
    if sha256_file(path) != ref['sha256']:
        raise ValueError(f'Frozen input changed: {path}')
    return path


def numeric_band(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= 9 and value * 2 == int(value * 2)


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config.get('experiment_kind') != RUN_KIND or config.get('conditions') != list(CONDITIONS)
            or config.get('planned_essays') != 24
            or config.get('replicates_per_prompt_condition') != 2):
        raise ValueError('Expected the 24-essay, four-condition prompt-bounds pilot')
    if [item['prompt_id'] for item in config['items']] != list(PROMPTS):
        raise ValueError('Expected exactly the three frozen pilot prompts')
    refs = ('source_fresh_config', 'source_prompts', 'feature_schema', 'target_cards_document')
    paths = {name: checked_ref(config[name]) for name in refs}
    if set(config['prompt_templates']) != {'developer', 'base_controlled',
                                           'component_targets', 'component_bounds', 'feature_bounds'}:
        raise ValueError('Missing or extra prompt template')
    templates = {name: checked_ref(ref).read_text(encoding='utf-8')
                 for name, ref in config['prompt_templates'].items()}
    source = fresh.load_bundle(paths['source_fresh_config'])
    source_items = {item['prompt_id']: item for item in source['config']['items']}
    prompts = {item['prompt_id']: item for item in json.loads(
        paths['source_prompts'].read_text(encoding='utf-8'))['items']}
    labels = gen.load_level_labels(paths['feature_schema'])
    cards_text = paths['target_cards_document'].read_text(encoding='utf-8')
    if set(source_items) != set(prompts) or not set(PROMPTS) <= set(prompts):
        raise ValueError('Source prompt/card set changed')
    for item in config['items']:
        pid = item['prompt_id']
        old, prompt = source_items[pid], prompts[pid]
        section = cards_text.split('## ' + pid + ' — ', 1)[1].split('\n## ', 1)[0]
        if (item['question'] != prompt['prompt_text'] or item['question'] not in section
                or item['canonical_prompt_id'] != prompt['canonical_prompt_id']
                or item['control'] != old['control']
                or item['control']['instruction'] not in section
                or item['intended_overall_band'] != old['intended_overall_band']
                or not item['source_card_id'].startswith('TC_PB_')):
            raise ValueError(f'Question, control or provenance changed: {pid}')
        levels = item['feature_levels']
        if (set(levels) != set(gen.FEATURES)
                or any(type(value) is not int or (fid, value) not in labels
                       for fid, value in levels.items())):
            raise ValueError(f'Invalid 17-feature vector: {pid}')
        written_levels = {fid: int(level) for fid, level in re.findall(
            r'\b((?:TR|CC|LR|GRA)\d)=(\d+)\b',
            section.split('### Profile chung P0–P3', 1)[1].split('### P2', 1)[0])}
        if written_levels != levels:
            raise ValueError(f'Card document and config disagree on features: {pid}')
        changes = {fid: {'fresh_level': old['controlled_target_levels'][fid], 'new_level': value}
                   for fid, value in levels.items() if old['controlled_target_levels'][fid] != value}
        if changes != item['changes_from_fresh_profile'] or (pid != 'OQ_54' and changes):
            raise ValueError(f'Undocumented profile change: {pid}')
        if (set(item['profile_realisation']) != set(CRITERIA)
                or any(not value.strip() for value in item['profile_realisation'].values())):
            raise ValueError(f'Incomplete profile realisation: {pid}')
        if pid != 'OQ_54' and item['profile_realisation'] != old['profile_realisation']:
            raise ValueError(f'Inherited profile prose changed: {pid}')
        if (set(item['component_targets']) != set(CRITERIA)
                or set(item['component_bounds']) != set(CRITERIA)
                or sum(item['component_targets'].values()) / 4 != item['intended_overall_band']):
            raise ValueError(f'Component tuple does not match overall target: {pid}')
        for criterion in CRITERIA:
            target = item['component_targets'][criterion]
            bound = item['component_bounds'][criterion]
            if (not numeric_band(target) or set(bound) != {'lower', 'upper', 'floor', 'ceiling'}
                    or not numeric_band(bound['lower']) or not numeric_band(bound['upper'])
                    or bound['lower'] != target - 0.5 or bound['upper'] != target
                    or not bound['floor'].strip() or not bound['ceiling'].strip()):
                raise ValueError(f'Invalid component bounds: {pid}/{criterion}')
            if f'| {criterion} | {target:.1f} | {bound["lower"]:.1f}–{bound["upper"]:.1f} |' not in section:
                raise ValueError(f'Component bounds differ from card document: {pid}/{criterion}')
        if len(item['feature_bounds']) != 4 or not set(item['feature_bounds']) <= set(levels):
            raise ValueError(f'Expected exactly four selected feature bounds: {pid}')
        for fid, bound in item['feature_bounds'].items():
            if (set(bound) != {'level', 'floor', 'ceiling'} or bound['level'] != levels[fid]
                    or not bound['floor'].strip() or not bound['ceiling'].strip()):
                raise ValueError(f'Invalid feature bounds: {pid}/{fid}')
        if item['observed_score_labels'] is not None or item['observed_feature_labels'] is not None:
            raise ValueError('Generation targets cannot be preassigned as observations')
    expected = {f'PB1_{pid}_{condition}_R{repeat}' for pid in PROMPTS
                for condition in CONDITIONS for repeat in (1, 2)}
    if len(config['execution_order']) != 24 or set(config['execution_order']) != expected:
        raise ValueError('Execution order must include every planned job exactly once')
    constraints = config['shared_generation_constraints']
    low, high = constraints['word_count_range']
    if (low != 250 or high != 330 or constraints['min_paragraphs'] != 3
            or constraints['max_attempts_per_item'] < 1
            or constraints['independent_requests'] is not True):
        raise ValueError('Shared generation constraints differ from the frozen design')
    if type(config['review_shuffle_seed']) is not int:
        raise ValueError('Review shuffle seed must be an integer')
    return {'config': config, 'config_sha256': sha256_file(path), 'templates': templates,
            'labels': labels, 'prompts': prompts, 'source': source}


def format_targets(item: dict) -> str:
    return '\n'.join(f'- {criterion}: {item["component_targets"][criterion]:.1f}'
                     for criterion in CRITERIA)


def format_component_bounds(item: dict) -> str:
    lines = []
    for criterion in CRITERIA:
        bound = item['component_bounds'][criterion]
        lines.extend((f'- {criterion}: {bound["lower"]:.1f}–{bound["upper"]:.1f}.',
                      f'  Lower-bound evidence: {bound["floor"]}',
                      f'  Upper-bound evidence: {bound["ceiling"]}'))
    return '\n'.join(lines)


def format_feature_bounds(item: dict) -> str:
    lines = []
    for fid in gen.FEATURES:
        if fid not in item['feature_bounds']:
            continue
        bound = item['feature_bounds'][fid]
        lines.extend((f'- {fid} (level {bound["level"]}):',
                      f'  Lower-bound evidence: {bound["floor"]}',
                      f'  Upper-bound evidence: {bound["ceiling"]}'))
    return '\n'.join(lines)


def prepare_jobs(bundle: dict) -> list[dict]:
    config, templates, labels = bundle['config'], bundle['templates'], bundle['labels']
    jobs = {}
    for item in config['items']:
        pid = item['prompt_id']
        old_item = {'intended_overall_band': item['intended_overall_band'],
                    'controlled_target_levels': item['feature_levels'],
                    'profile_realisation': item['profile_realisation'],
                    'control': item['control']}
        base = gen.build_user_prompt({'prompt': {'prompt_text': item['question']}},
            old_item, 'controlled', labels, templates['base_controlled'],
            config['shared_generation_constraints'])
        for condition in CONDITIONS:
            user_prompt = base
            if condition in ('P1', 'P2'):
                user_prompt += Template(templates['component_targets']).substitute(
                    component_targets=format_targets(item))
            if condition == 'P2':
                user_prompt += Template(templates['component_bounds']).substitute(
                    component_bounds=format_component_bounds(item))
            if condition == 'P3':
                user_prompt += Template(templates['feature_bounds']).substitute(
                    feature_bounds=format_feature_bounds(item))
            for repeat in (1, 2):
                sid = f'PB1_{pid}_{condition}_R{repeat}'
                jobs[sid] = {'synthetic_id': sid, 'condition': condition,
                             'replicate': repeat, 'source_prompt_id': pid,
                             'canonical_prompt_id': item['canonical_prompt_id'],
                             'prompt_text': item['question'],
                             'intended_overall_band': item['intended_overall_band'],
                             'source_card_id': item['source_card_id'],
                             'source_profile_record_id': item['source_profile_record_id'],
                             'developer_prompt': templates['developer'],
                             'user_prompt': user_prompt}
    return [jobs[sid] for sid in config['execution_order']]


def frozen_config(bundle: dict, settings: dict, jobs: list[dict]) -> dict:
    return {'experiment': bundle['config'], 'experiment_sha256': bundle['config_sha256'],
            'script_sha256': sha256_file(Path(__file__)),
            'generation_helpers_sha256': sha256_file(Path(gen.__file__)),
            'fresh_prompt_helper_sha256': sha256_file(Path(fresh.__file__)),
            'generator': dict(settings),
            'request_sha256_by_item': {job['synthetic_id']: gen.json_hash(
                gen.build_request(job, settings)) for job in jobs}}


def verify_run(run: Path, manifest: dict, jobs: list[dict], settings: dict) -> None:
    if list(manifest['items']) != [job['synthetic_id'] for job in jobs]:
        raise ValueError('Run item IDs/order changed')
    gen.verify_resume_files(run, manifest)
    for job in jobs:
        item = manifest['items'][job['synthetic_id']]
        if any(item.get(key) != job[key] for key in ITEM_KEYS):
            raise ValueError(f'Run item provenance changed: {job["synthetic_id"]}')
        if item.get('overall_band_label') is not None or item.get('feature_labels') is not None:
            raise ValueError('Generator manifest cannot contain assessed labels')
        for index, attempt in enumerate(item['attempts']):
            if attempt['attempt'] != index + 1:
                raise ValueError('Attempt order changed')
            for key in ('request_path', 'response_path'):
                if key in attempt and not (run / attempt[key]).resolve().is_relative_to(run.resolve()):
                    raise ValueError('Attempt path escapes run directory')
            previous = item['attempts'][index-1].get('structural_problems') if index else None
            request = json.loads((run / attempt['request_path']).read_text(encoding='utf-8'))
            if request != gen.build_request(job, settings, previous):
                raise ValueError('Recorded request differs from frozen condition')
            if attempt['status'] not in ('recorded', 'api_error'):
                raise ValueError('Unknown attempt status')
            if attempt['status'] == 'recorded':
                response = json.loads((run / attempt['response_path']).read_text(encoding='utf-8'))
                if (gen.sha256_text(response['essay']) != response['essay_sha256']
                        or any(attempt.get(k) != v for k, v in response.items()
                               if k not in ('essay', 'essay_sha256'))):
                    raise ValueError('Recorded response changed')
        if item['status'] == gen.CANDIDATE:
            response = json.loads((run / item['attempts'][-1]['response_path']).read_text(encoding='utf-8'))
            if (response['structural_problems']
                    or (run / item['essay_path']).read_text(encoding='utf-8') != response['essay'] + '\n'
                    or item['word_count'] != response['word_count']):
                raise ValueError('Candidate differs from accepted response')
    for relative, checksum in manifest.get('exports', {}).items():
        path = run / relative
        if not path.is_file() or sha256_file(path) != checksum:
            raise ValueError(f'Export missing or changed: {relative}')


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    gen.export_candidates(run, manifest)
    exported = ['synthetic_candidates.jsonl']
    rows = [item for item in manifest['items'].values() if item['status'] == gen.CANDIDATE]
    if len(rows) == bundle['config']['planned_essays']:
        random.Random(bundle['config']['review_shuffle_seed']).shuffle(rows)
        neutral, mapping = [], []
        md = ['# Essays for independent scoring', '',
              'Conditions, target scores, bounds, feature profiles and controls are withheld.', '']
        for number, item in enumerate(rows, 1):
            rid = f'B{number:03d}'
            essay = (run / item['essay_path']).read_text(encoding='utf-8').strip()
            neutral.append({'review_id': rid, 'prompt': item['prompt_text'], 'essay': essay})
            card = next(card for card in bundle['config']['items']
                        if card['prompt_id'] == item['source_prompt_id'])
            mapping.append({'review_id': rid, **{key: item[key] for key in ITEM_KEYS
                                                   if key != 'prompt_text'},
                            'component_targets': card['component_targets'],
                            'component_bounds': card['component_bounds']})
            md.extend([f'## {rid}', '', '**Question**', '', item['prompt_text'],
                       '', '**Essay**', '', essay, ''])
        atomic_write_text(run / 'scoring_inputs.jsonl', ''.join(
            json.dumps(row, ensure_ascii=False) + '\n' for row in neutral))
        atomic_write_text(run / 'essays_for_review.md', '\n'.join(md))
        atomic_write_json(run / 'id_mapping_private.json', {'items': mapping})
        atomic_write_json(run / 'examiner_scores_template.json', {
            'label_source': 'examiner',
            'note': 'Copy this file outside the frozen run before entering scores. Keep IDs unchanged.',
            'items': [{'review_id': row['review_id'],
                       'scores': {criterion: None for criterion in CRITERIA},
                       'naturalness': None, 'notes': '', 'control_review': None}
                      for row in neutral]})
        overlaps = []
        for index, left in enumerate(rows):
            for right in rows[index+1:]:
                overlaps.append({'left_synthetic_id': left['synthetic_id'],
                                 'right_synthetic_id': right['synthetic_id'],
                                 'same_question': left['source_prompt_id'] == right['source_prompt_id'],
                                 **fresh.text_overlap(
                                     (run / left['essay_path']).read_text(encoding='utf-8'),
                                     (run / right['essay_path']).read_text(encoding='utf-8'))})
        atomic_write_json(run / 'overlap_report.json', {
            'visibility': 'Researcher-only diagnostic; not an automatic exclusion rule.',
            'method': 'Same lowercase token, 4/5/12-gram unique-span method as fresh pilot.',
            'pairs': overlaps})
        exported.extend(('scoring_inputs.jsonl', 'essays_for_review.md',
                         'id_mapping_private.json', 'examiner_scores_template.json',
                         'overlap_report.json'))
    manifest['exports'] = {path: sha256_file(run / path) for path in exported}
    atomic_write_json(run / 'run_manifest.json', manifest)


def run_batch(bundle: dict, settings: dict, jobs: list[dict], run: Path,
              client: Any, *, resume: bool = False) -> dict:
    run = run.resolve()
    frozen = frozen_config(bundle, settings, jobs)
    path = run / 'run_manifest.json'
    if resume:
        if not path.is_file():
            raise ValueError('No prompt-bounds run to resume')
    else:
        run.mkdir(parents=True, exist_ok=False)
    with (run / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process is using this run directory') from exc
        if resume:
            manifest = json.loads(path.read_text(encoding='utf-8'))
            if manifest.get('run_kind') != RUN_KIND or manifest['config'] != frozen:
                raise ValueError('Frozen configuration changed; use a new run directory')
        else:
            manifest = {'run_kind': RUN_KIND, 'created_at': gen.now_utc(),
                        'config': frozen, 'status': 'in_progress', 'items': {}}
            for job in jobs:
                item = {key: job[key] for key in ITEM_KEYS}
                item.update(status='pending', attempts=[], overall_band_label=None, feature_labels=None)
                manifest['items'][job['synthetic_id']] = item
            atomic_write_json(path, manifest)
        verify_run(run, manifest, jobs, settings)
        if all(item['status'] == gen.CANDIDATE for item in manifest['items'].values()):
            manifest.update(candidate_count=len(jobs), status='candidates_pending_labeling_and_review')
            manifest.setdefault('finished_at', gen.now_utc())
            export_outputs(run, manifest, bundle)
            return manifest
        constraints = bundle['config']['shared_generation_constraints']
        for job in jobs:
            item = manifest['items'][job['synthetic_id']]
            if item['status'] == gen.CANDIDATE:
                continue
            for number in range(len(item['attempts']) + 1, constraints['max_attempts_per_item'] + 1):
                name = f'attempts/{job["synthetic_id"]}_{number:02d}'
                req_path, res_path = name + '.request.json', name + '.response.json'
                if (run / req_path).exists() or (run / res_path).exists():
                    raise ValueError('Unregistered attempt exists; inspect before resuming')
                previous = item['attempts'][-1].get('structural_problems') if item['attempts'] else None
                request = gen.build_request(job, settings, previous)
                atomic_write_json(run / req_path, request)
                attempt = {'attempt': number, 'started_at': gen.now_utc(), 'status': 'in_flight',
                           'request_path': req_path, 'request_sha256': sha256_file(run / req_path)}
                item['attempts'].append(attempt)
                item['status'] = manifest['status'] = 'in_progress'
                atomic_write_json(path, manifest)
                try:
                    response = client.responses.create(**request)
                except Exception as exc:
                    attempt.update(status='api_error', error_type=type(exc).__name__,
                                   http_status=getattr(exc, 'status_code', None),
                                   finished_at=gen.now_utc())
                    item['status'] = 'api_error'
                    manifest['status'] = 'interrupted_api_error'
                    atomic_write_json(path, manifest)
                    export_outputs(run, manifest, bundle)
                    raise RuntimeError(f'{job["synthetic_id"]}: API error ({type(exc).__name__}); inspect before --resume') from None
                record = gen.response_record(response, constraints)
                atomic_write_json(run / res_path, record)
                attempt.update(status='recorded', response_path=res_path,
                               response_sha256=sha256_file(run / res_path),
                               **{key: value for key, value in record.items()
                                  if key not in ('essay', 'essay_sha256')})
                if record['structural_problems']:
                    item['status'] = 'structural_retry_needed'
                else:
                    essay_path = f'essays/{job["synthetic_id"]}.txt'
                    if (run / essay_path).exists():
                        raise ValueError('Essay already exists')
                    atomic_write_text(run / essay_path, record['essay'] + '\n')
                    item.update(status=gen.CANDIDATE, essay_path=essay_path,
                                essay_sha256=sha256_file(run / essay_path),
                                word_count=record['word_count'])
                atomic_write_json(path, manifest)
                if item['status'] == gen.CANDIDATE:
                    print(f'{job["synthetic_id"]}: saved ({item["word_count"]} words)')
                    break
            if item['status'] != gen.CANDIDATE:
                item['status'] = 'attempts_exhausted'
                atomic_write_json(path, manifest)
        count = sum(item['status'] == gen.CANDIDATE for item in manifest['items'].values())
        manifest.update(candidate_count=count, finished_at=gen.now_utc(),
                        status='candidates_pending_labeling_and_review' if count == len(jobs)
                               else 'incomplete')
        export_outputs(run, manifest, bundle)
        return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--run-dir', type=Path, help='New directory for an independent run')
    parser.add_argument('--preview', type=Path, help='Write offline request preview to a new path')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--model', help='Override the generator model before the run starts')
    parser.add_argument('--reasoning-effort', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    bundle = load_bundle(args.config)
    jobs = prepare_jobs(bundle)
    settings = gen.runtime_settings(bundle['config'], args.model, args.reasoning_effort)
    if args.preview:
        if args.resume or args.preview.exists():
            raise ValueError('Preview requires a new path and cannot be combined with --resume')
        atomic_write_json(args.preview, {'status': 'preview_only_no_generation',
            'config': frozen_config(bundle, settings, jobs),
            'requests': [{'synthetic_id': job['synthetic_id'], 'condition': job['condition'],
                          'request': gen.build_request(job, settings)} for job in jobs]})
        print(f'Saved {len(jobs)} request previews; no API calls')
        return 0
    run = args.run_dir or resolve_project_path(bundle['config']['recommended_run_dir'])
    if run.exists() and not args.resume:
        raise ValueError('Run directory exists; use --resume or a new --run-dir')
    if args.resume:
        manifest = json.loads((run / 'run_manifest.json').read_text(encoding='utf-8'))
        if manifest.get('run_kind') != RUN_KIND or manifest['config'] != frozen_config(bundle, settings, jobs):
            raise ValueError('Frozen configuration changed')
        verify_run(run, manifest, jobs, settings)
    load_project_environment()
    key = os.getenv('OPENAI_API_KEY')
    if not key:
        raise ValueError('OPENAI_API_KEY is required in shell or project .env')
    from openai import OpenAI
    client = OpenAI(api_key=key, max_retries=0, timeout=settings['timeout_seconds'])
    result = run_batch(bundle, settings, jobs, run, client, resume=args.resume)
    print(f'Saved {result["candidate_count"]}/{len(jobs)} candidates to {run}; no scores assigned')
    return 0 if result['candidate_count'] == len(jobs) else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f'Generation stopped: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc
