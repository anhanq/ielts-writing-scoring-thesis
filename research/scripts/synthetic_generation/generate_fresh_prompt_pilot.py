#!/usr/bin/env python3
"""Generate independent conventional/controlled essays on five fresh prompts.

Only main() loads credentials or constructs an API client. --preview writes
requests offline. Targets are instructions, never observed feature/band labels.
This runner does not modify or resume either historical pilot.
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
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path

CONFIG = ROOT / 'experiments/fresh_prompt_pilot/v1/batch_config.json'
RUN_KIND = 'fresh_prompt_two_arm_pilot_v1'
CONDITIONS = ('conventional', 'controlled')
ITEM_KEYS = ('synthetic_id', 'condition', 'source_prompt_id', 'canonical_prompt_id',
             'prompt_text', 'intended_overall_band', 'source_card_id',
             'source_base_prompt_id', 'source_profile_record_id', 'eligibility')


def checked_ref(ref: dict) -> Path:
    path = resolve_project_path(ref['path'])
    if sha256_file(path) != ref['sha256']:
        raise ValueError(f'Frozen input changed: {path}')
    return path


def normalized_question(value: str) -> str:
    return ' '.join(re.findall(r'\w+', value.casefold()))


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config['experiment_kind'] != RUN_KIND or config['conditions'] != list(CONDITIONS)
            or config['planned_essays'] != 10 or len(config['items']) != 5):
        raise ValueError('Expected five prompts with two independent conditions')
    if set(config['prompt_templates']) != {'developer', *CONDITIONS}:
        raise ValueError('Expected developer, conventional and controlled templates only')
    base = gen.load_bundle(checked_ref(config['source_base_config']))
    labels = gen.load_level_labels(checked_ref(config['feature_schema']))
    templates = {k: checked_ref(v).read_text(encoding='utf-8')
                 for k, v in config['prompt_templates'].items()}
    prompts = json.loads(checked_ref(config['source_prompts']).read_text(encoding='utf-8'))
    selection = json.loads(checked_ref(config['selection_audit']).read_text(encoding='utf-8'))
    for relative, expected in selection.get('source_sha256', {}).items():
        if sha256_file(resolve_project_path(relative)) != expected:
            raise ValueError(f'Selection screening source changed: {relative}')
    source_rows = prompts['items']
    by_id = {p['prompt_id']: p for p in source_rows}
    pids = [i['prompt_id'] for i in config['items']]
    if len(source_rows) != 5 or len(by_id) != 5 or len(set(pids)) != 5 or set(pids) != set(by_id):
        raise ValueError('Source prompts and configured items must match one-to-one')
    if 'selected' in selection:
        selected_ids = [row['metadata']['source_prompt_id'] for row in selection['selected']]
        if len(selected_ids) != 5 or set(selected_ids) != set(pids):
            raise ValueError('Selection audit must cover the five source prompts exactly once')
        for row in selection['selected']:
            metadata = row['metadata']
            prompt = by_id[metadata['source_prompt_id']]
            if 'prompt_text' in metadata and metadata['prompt_text'] != prompt['prompt_text']:
                raise ValueError('Selected question differs from audited metadata')
    if len({p['canonical_prompt_id'] for p in source_rows}) != 5:
        raise ValueError('Duplicate canonical prompt')
    if len({normalized_question(p['prompt_text']) for p in source_rows}) != 5:
        raise ValueError('Duplicate question text')
    if set(pids) & set(config['prior_prompt_ids']):
        raise ValueError('A selected prompt was already used in a prior pilot')
    constraints = config['shared_generation_constraints']
    low, high = constraints['word_count_range']
    if not (0 < low <= high and constraints['min_paragraphs'] >= 1
            and constraints['max_attempts_per_item'] >= 1
            and constraints['independent_requests'] is True):
        raise ValueError('Invalid shared generation constraints')
    old_items = {i['prompt_id']: i for i in base['config']['items']}
    for item in config['items']:
        pid = item['prompt_id']
        if not re.fullmatch(r'[A-Za-z0-9_]+', pid) or not item['source_card_id']:
            raise ValueError(f'Invalid prompt/card ID: {pid}')
        prompt = by_id[pid]
        eligibility = prompt['eligibility']
        if (prompt.get('human_verified') is not True or not prompt['prompt_text'].strip()
                or not prompt.get('provenance')
                or eligibility['exact_seed_overlap'] is not False
                or eligibility['exact_prior_pilot_overlap'] is not False
                or not eligibility.get('test_overlap_status')):
            raise ValueError(f'Prompt eligibility/provenance incomplete: {pid}')
        original = old_items[item['source_base_prompt_id']]
        for key in ('source_profile_record_id', 'source_overall_band_reference_only',
                    'controlled_target_levels', 'profile_adjustments'):
            if item[key] != original[key]:
                raise ValueError(f'Inherited profile changed: {pid}/{key}')
        for key in ('subtype', 'source_record_id', 'target_feature'):
            if item['control'][key] != original['control'][key]:
                raise ValueError(f'Inherited control provenance changed: {pid}/{key}')
        band = item['intended_overall_band']
        if (isinstance(band, bool) or not isinstance(band, (int, float))
                or not (0 <= band <= 9 and band * 2 == int(band * 2))):
            raise ValueError(f'Invalid intended band: {pid}')
        levels = item['controlled_target_levels']
        if set(levels) != set(gen.FEATURES) or any(
                type(v) is not int or (f, v) not in labels for f, v in levels.items()):
            raise ValueError(f'Incomplete/out-of-schema target vector: {pid}')
        if (item['target_profile_evidence_status'] != 'counterfactual'
                or item['target_context_evidence_status'] != 'unvalidated_transfer'):
            raise ValueError('Transferred targets must remain counterfactual/unvalidated')
        if (not item['control']['instruction'].strip()
                or set(item['profile_realisation']) != {'TR', 'CC', 'LR', 'GRA'}
                or any(not isinstance(v, str) or not v.strip()
                       for v in item['profile_realisation'].values())):
            raise ValueError(f'Missing control/criterion realisation: {pid}')
        if item['overall_band_label'] is not None or item['feature_labels'] is not None:
            raise ValueError('Generation targets must not be preassigned as labels')
    expected = {f'SYN3_{pid}_{suffix}' for pid in pids for suffix in gen.CONDITIONS.values()}
    if len(config['execution_order']) != 10 or set(config['execution_order']) != expected:
        raise ValueError('Execution order must contain all ten independent items exactly once')
    if type(config['review_shuffle_seed']) is not int:
        raise ValueError('Review shuffle seed must be an integer')
    return {'config': config, 'config_sha256': sha256_file(path), 'base': base,
            'prompts': by_id, 'labels': labels, 'templates': templates, 'selection': selection}


def prepare_jobs(bundle: dict) -> list[dict]:
    config, jobs = bundle['config'], {}
    for item in config['items']:
        prompt = bundle['prompts'][item['prompt_id']]
        # The allowlist helper accepts only question, band, constraints and,
        # for the controlled arm, target definitions and operational control.
        card = {'prompt': {'prompt_text': prompt['prompt_text']}}
        for condition, suffix in gen.CONDITIONS.items():
            sid = f'SYN3_{item["prompt_id"]}_{suffix}'
            jobs[sid] = {'synthetic_id': sid, 'condition': condition,
                         'source_prompt_id': item['prompt_id'],
                         'canonical_prompt_id': prompt['canonical_prompt_id'],
                         'prompt_text': prompt['prompt_text'],
                         'intended_overall_band': item['intended_overall_band'],
                         'source_card_id': item['source_card_id'],
                         'source_base_prompt_id': item['source_base_prompt_id'],
                         'source_profile_record_id': item['source_profile_record_id'],
                         'eligibility': prompt['eligibility'],
                         'developer_prompt': bundle['templates']['developer'],
                         'user_prompt': gen.build_user_prompt(card, item, condition, bundle['labels'],
                             bundle['templates'][condition], config['shared_generation_constraints'])}
    return [jobs[sid] for sid in config['execution_order']]


def frozen_config(bundle: dict, settings: dict, jobs: list[dict]) -> dict:
    return {'experiment': bundle['config'], 'experiment_sha256': bundle['config_sha256'],
            'base_config_sha256': bundle['base']['config_sha256'],
            'script_sha256': sha256_file(Path(__file__)),
            'generation_helpers_sha256': sha256_file(Path(gen.__file__)),
            'generator': dict(settings),
            'request_sha256_by_item': {j['synthetic_id']: gen.json_hash(gen.build_request(j, settings)) for j in jobs}}


def verify_run(run: Path, manifest: dict, jobs: list[dict], settings: dict) -> None:
    if list(manifest['items']) != [j['synthetic_id'] for j in jobs]:
        raise ValueError('Run item IDs/order changed')
    for item in manifest['items'].values():
        for attempt in item['attempts']:
            for key in ('request_path', 'response_path'):
                if key in attempt and not (run / attempt[key]).resolve().is_relative_to(run.resolve()):
                    raise ValueError('Attempt path escapes run directory')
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
            previous = item['attempts'][index-1].get('structural_problems') if index else None
            request = json.loads((run / attempt['request_path']).read_text(encoding='utf-8'))
            if request != gen.build_request(job, settings, previous):
                raise ValueError('Recorded request differs from experimental condition')
            if attempt['status'] not in ('recorded', 'api_error'):
                raise ValueError('Unknown attempt status')
            if attempt['status'] == 'recorded':
                response = json.loads((run / attempt['response_path']).read_text(encoding='utf-8'))
                if any(attempt.get(k) != v for k, v in response.items()
                       if k not in ('essay', 'essay_sha256')):
                    raise ValueError('Recorded response metadata changed')
                if gen.sha256_text(response['essay']) != response['essay_sha256']:
                    raise ValueError('Response essay checksum changed')
        if item['status'] == gen.CANDIDATE:
            last = item['attempts'][-1]
            response = json.loads((run / last['response_path']).read_text(encoding='utf-8'))
            if (last['status'] != 'recorded' or response['structural_problems']
                    or (run / item['essay_path']).read_text(encoding='utf-8') != response['essay'] + '\n'
                    or item['word_count'] != response['word_count']):
                raise ValueError('Candidate does not match its accepted response')
    for relative, checksum in manifest.get('exports', {}).items():
        path = run / relative
        if not path.is_file() or sha256_file(path) != checksum:
            raise ValueError(f'Export missing or changed: {relative}')


def text_overlap(first: str, second: str) -> dict:
    def tokens(value):
        return re.findall(r"[a-z]+(?:'[a-z]+)?", value.lower().replace('’', "'"))
    left, right = tokens(first), tokens(second)
    result = {'exact_normalized_duplicate': left == right, 'ngrams': {}}
    for n in (4, 5, 12):
        a = {tuple(left[i:i+n]) for i in range(max(0, len(left)-n+1))}
        b = {tuple(right[i:i+n]) for i in range(max(0, len(right)-n+1))}
        union = len(a | b)
        result['ngrams'][str(n)] = {'left_unique': len(a), 'right_unique': len(b),
            'shared_unique': len(a & b), 'union_unique': union,
            'jaccard': len(a & b) / union if union else 0.0}
    return result


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    gen.export_candidates(run, manifest)
    exported = ['synthetic_candidates.jsonl']
    rows = [i for i in manifest['items'].values() if i['status'] == gen.CANDIDATE]
    # Wait for all ten essays before assigning IDs so resume cannot shift them.
    if len(rows) == bundle['config']['planned_essays']:
        random.Random(bundle['config']['review_shuffle_seed']).shuffle(rows)
        neutral, mapping = [], []
        md = ['# Essays for independent scoring', '',
              'Run-local neutral IDs. Conditions, controls and target bands are withheld.', '']
        for number, item in enumerate(rows, 1):
            rid = f'F{number:03d}'
            essay = (run / item['essay_path']).read_text(encoding='utf-8').strip()
            neutral.append({'review_id': rid, 'prompt': item['prompt_text'], 'essay': essay})
            mapping.append({'review_id': rid, **{k: item[k] for k in ITEM_KEYS if k != 'prompt_text'}})
            md.extend([f'## {rid}', '', '**Question**', '', item['prompt_text'],
                       '', '**Essay**', '', essay, ''])
        atomic_write_text(run / 'scoring_inputs.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in neutral))
        atomic_write_json(run / 'id_mapping_private.json', {'items': mapping})
        atomic_write_text(run / 'essays_for_review.md', '\n'.join(md))
        overlaps = []
        for index, left in enumerate(rows):
            for right in rows[index+1:]:
                overlaps.append({'left_synthetic_id': left['synthetic_id'],
                    'right_synthetic_id': right['synthetic_id'],
                    'same_question': left['source_prompt_id'] == right['source_prompt_id'],
                    **text_overlap((run / left['essay_path']).read_text(encoding='utf-8'),
                                   (run / right['essay_path']).read_text(encoding='utf-8'))})
        atomic_write_json(run / 'overlap_report.json', {
            'visibility': 'Researcher diagnostic; do not send with neutral scoring inputs.',
            'method': 'Lowercase English tokens with internal apostrophes; compare all 45 pairs. '
                      'For n=4,5,12 count unique contiguous token spans. Jaccard is shared_unique / '
                      'union_unique (zero when both are empty). Spans may cross sentence boundaries.',
            'policy': 'Review flags only, including same-question and cross-question pairs. '
                      'No automatic rejection, repair or claim of no paraphrase overlap.',
            'pairs': overlaps})
        exported += ['scoring_inputs.jsonl', 'id_mapping_private.json', 'essays_for_review.md',
                     'overlap_report.json']
    manifest['exports'] = {p: sha256_file(run / p) for p in exported}
    atomic_write_json(run / 'run_manifest.json', manifest)


def run_batch(bundle: dict, settings: dict, jobs: list[dict], run: Path,
              client: Any, *, resume: bool = False) -> dict:
    run = run.resolve()
    frozen = frozen_config(bundle, settings, jobs)
    path = run / 'run_manifest.json'
    if resume:
        if not path.is_file():
            raise ValueError('No fresh-prompt run to resume')
    else:
        run.mkdir(parents=True, exist_ok=False)
    with (run / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = json.loads(path.read_text(encoding='utf-8'))
            if manifest.get('run_kind') != RUN_KIND or manifest['config'] != frozen:
                raise ValueError('Frozen configuration changed; do not resume with different inputs')
        else:
            manifest = {'run_kind': RUN_KIND, 'created_at': gen.now_utc(), 'config': frozen,
                        'status': 'in_progress', 'items': {}}
            for job in jobs:
                item = {k: job[k] for k in ITEM_KEYS}
                item.update(status='pending', attempts=[], overall_band_label=None, feature_labels=None)
                manifest['items'][job['synthetic_id']] = item
            atomic_write_json(path, manifest)
        verify_run(run, manifest, jobs, settings)
        if all(i['status'] == gen.CANDIDATE for i in manifest['items'].values()):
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
                name = f"attempts/{job['synthetic_id']}_{number:02d}"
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
                                   http_status=getattr(exc, 'status_code', None), finished_at=gen.now_utc())
                    item['status'] = 'api_error'
                    manifest['status'] = 'interrupted_api_error'
                    atomic_write_json(path, manifest)
                    export_outputs(run, manifest, bundle)
                    raise RuntimeError(f"{job['synthetic_id']}: API error ({type(exc).__name__}); inspect before --resume") from None
                record = gen.response_record(response, constraints)
                atomic_write_json(run / res_path, record)
                attempt.update(status='recorded', response_path=res_path,
                               response_sha256=sha256_file(run / res_path),
                               **{k: v for k, v in record.items() if k not in ('essay', 'essay_sha256')})
                if record['structural_problems']:
                    item['status'] = 'structural_retry_needed'
                else:
                    ep = f"essays/{job['synthetic_id']}.txt"
                    if (run / ep).exists():
                        raise ValueError('Essay already exists')
                    atomic_write_text(run / ep, record['essay'] + '\n')
                    item.update(status=gen.CANDIDATE, essay_path=ep,
                                essay_sha256=sha256_file(run / ep), word_count=record['word_count'])
                atomic_write_json(path, manifest)
                if item['status'] == gen.CANDIDATE:
                    print(f"{job['synthetic_id']}: saved ({item['word_count']} words)")
                    break
            if item['status'] != gen.CANDIDATE:
                item['status'] = 'attempts_exhausted'
                atomic_write_json(path, manifest)
        count = sum(i['status'] == gen.CANDIDATE for i in manifest['items'].values())
        manifest.update(candidate_count=count, finished_at=gen.now_utc(),
            status='candidates_pending_labeling_and_review' if count == len(jobs) else 'incomplete')
        export_outputs(run, manifest, bundle)
        return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--run-dir', type=Path, help='Default: recommended_run_dir in config')
    parser.add_argument('--preview', type=Path, help='Write offline requests to a new path; no credentials/API')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--model', help='Override the model for both arms')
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
            'requests': [{'synthetic_id': j['synthetic_id'], 'condition': j['condition'],
                          'request': gen.build_request(j, settings)} for j in jobs]})
        print(f'Saved {len(jobs)} request previews; no API calls')
        return 0
    run = args.run_dir or resolve_project_path(bundle['config']['recommended_run_dir'])
    if run.exists() and not args.resume:
        raise ValueError('Run directory exists; use --resume or choose a new --run-dir')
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
    print(f"Saved {result['candidate_count']}/{len(jobs)} candidates to {run}; no scores assigned")
    return 0 if result['candidate_count'] == len(jobs) else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f'Generation stopped: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc
