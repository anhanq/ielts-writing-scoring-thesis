#!/usr/bin/env python3
"""Compare unchanged P0 requests with P0 + preselected error tendencies.

Preparation only until the user runs this entry point. --preview is offline.
No scores, feature labels or error observations are assigned by generation.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import random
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
from scripts.synthetic_generation import generate_prompt_bounds_pilot as bounds
from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.synthetic_generation import generate_fresh_prompt_pilot as fresh

CONFIG = ROOT / 'experiments/error_profile_pilot/v1/batch_config.json'
RUN_KIND = 'preselected_error_profile_pilot_v1'
CONDITIONS = ('BASE', 'ERROR')
CRITERIA = bounds.CRITERIA
PROMPTS = bounds.PROMPTS
ACTIVE_CATEGORIES = {'ART', 'PREP', 'REL', 'VERB', 'TENSE', 'NUM'}
ITEM_KEYS = bounds.ITEM_KEYS + ('pair_id', 'assigned_profile_id', 'error_profile_id',
                              'error_category_ids', 'source_synthetic_id')


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config['experiment_kind'] != RUN_KIND or config['conditions'] != list(CONDITIONS)
            or config['planned_essays'] != 12
            or config['replicates_per_prompt_condition'] != 2
            or config['base_condition'] != 'P0'):
        raise ValueError('Expected the fixed 12-essay BASE/ERROR design')
    if config['observed_score_labels'] is not None or config['observed_feature_labels'] is not None:
        raise ValueError('Targets cannot be preassigned as observed labels')
    source = bounds.load_bundle(bounds.checked_ref(config['source_config']))
    manifest_path = bounds.checked_ref(config['source_run_manifest'])
    previous = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (previous['run_kind'] != bounds.RUN_KIND or previous['candidate_count'] != 24
            or any(i['status'] != gen.CANDIDATE for i in previous['items'].values())
            or previous['config']['experiment_sha256'] != source['config_sha256']
            or config['generator'] != previous['config']['generator']
            or config['generator'] != source['config']['generator']
            or config['shared_generation_constraints'] != source['config']['shared_generation_constraints']):
        raise ValueError('Source run, generator settings or shared constraints changed')
    catalog = json.loads(bounds.checked_ref(config['error_catalog']).read_text(encoding='utf-8'))
    template = bounds.checked_ref(config['error_prompt']).read_text(encoding='utf-8')
    seed_path = bounds.checked_ref(catalog['source_refs']['seed_corpus'])
    notes_path = bounds.checked_ref(catalog['source_refs']['reviewer_notes'])
    with seed_path.open(encoding='utf-8', newline='') as stream:
        seed = {r['record_id']: r for r in csv.DictReader(stream)}
    with notes_path.open(encoding='utf-8', newline='') as stream:
        notes = {(r['record_id'], r['feature_id']): r for r in csv.DictReader(stream)}
    categories = {row['id']: row for row in catalog['categories']}
    if len(categories) != len(catalog['categories']):
        raise ValueError('Duplicate error category')
    for category in categories.values():
        if not category['instruction'].strip() or not category['evidence']:
            raise ValueError('Error categories need instructions and seed evidence')
        for evidence in category['evidence']:
            row = seed[evidence['record_id']]
            if (row['authorship_type'] != 'learner_essay'
                    or row['source_code'] not in ('ielts_center_1', 'ielts_center_3')
                    or row['inclusion_status'] != 'included'
                    or not evidence['quote'] or evidence['quote'] not in row['essay']
                    or any(row[key] != value for key, value in evidence['source_metadata'].items())):
                raise ValueError(f'Seed evidence changed: {evidence["record_id"]}')
            note = evidence['reviewer_note']
            if note is not None:
                original = notes[(row['record_id'], note['feature_id'])]
                if any(original[key] != value for key, value in note.items()):
                    raise ValueError('Reviewed-note evidence changed')
    profiles = {row['profile_id']: row for row in config['profiles']}
    if len(profiles) != 3 or len(config['profiles']) != 3:
        raise ValueError('Expected three preselected profiles')
    for profile in profiles.values():
        selected = profile['category_ids']
        if len(selected) != 2 or len(set(selected)) != 2 or not set(selected) <= ACTIVE_CATEGORIES:
            raise ValueError('This pilot selects two grammatical tendencies per profile')
        if not set(selected) <= set(categories):
            raise ValueError('Selected category is missing seed evidence')
    expected_slots = {(pid, rep) for pid in PROMPTS for rep in (1, 2)}
    slots = {(row['prompt_id'], row['replicate']): row for row in config['slots']}
    if set(slots) != expected_slots or len(config['slots']) != 6:
        raise ValueError('Each prompt/replicate must have exactly one assigned profile')
    for profile_id in profiles:
        assigned = [s for s in slots.values() if s['profile_id'] == profile_id]
        if len(assigned) != 2 or len({s['prompt_id'] for s in assigned}) != 2:
            raise ValueError('Each profile must be used twice on different questions')
    if any(s['profile_id'] not in profiles for s in slots.values()):
        raise ValueError('Unknown profile assignment')
    expected_jobs = {f'EP1_{pid}_{condition}_R{rep}' for pid, rep in expected_slots
                     for condition in CONDITIONS}
    if len(config['execution_order']) != 12 or set(config['execution_order']) != expected_jobs:
        raise ValueError('Execution order must include all 12 jobs exactly once')
    if type(config['review_shuffle_seed']) is not int:
        raise ValueError('Review shuffle seed must be an integer')
    return {'config': config, 'config_sha256': sha256_file(path), 'source': source,
            'source_manifest': previous, 'source_run': manifest_path.parent,
            'catalog': catalog, 'categories': categories, 'template': template,
            'profiles': profiles, 'slots': slots}


def error_suffix(bundle: dict, profile_id: str) -> str:
    categories = bundle['categories']
    lines = [f'- {categories[c]["name"]}: {categories[c]["instruction"]}'
             for c in bundle['profiles'][profile_id]['category_ids']]
    # No source essay, source score, source ID, quote or correction enters the request.
    return Template(bundle['template']).substitute(error_tendencies='\n'.join(lines))


def prepare_jobs(bundle: dict) -> list[dict]:
    config, jobs = bundle['config'], {}
    for original in bounds.prepare_jobs(bundle['source']):
        if original['condition'] != config['base_condition']:
            continue
        sid = original['synthetic_id']
        recorded = bundle['source_manifest']['items'][sid]['attempts'][0]
        recorded_path = bundle['source_run'] / recorded['request_path']
        if not recorded_path.resolve().is_relative_to(bundle['source_run'].resolve()):
            raise ValueError('Historical request path escapes its run')
        if sha256_file(recorded_path) != recorded['request_sha256']:
            raise ValueError('Historical P0 request changed')
        request = json.loads(recorded_path.read_text(encoding='utf-8'))
        if gen.build_request(original, config['generator']) != request:
            raise ValueError('BASE is no longer byte-equivalent in prompt content to historical P0')
        pid, replicate = original['source_prompt_id'], original['replicate']
        profile_id = bundle['slots'][(pid, replicate)]['profile_id']
        for condition in CONDITIONS:
            job = dict(original)
            job.update(synthetic_id=f'EP1_{pid}_{condition}_R{replicate}',
                       condition=condition, pair_id=f'{pid}_R{replicate}',
                       assigned_profile_id=profile_id,
                       error_profile_id=profile_id if condition == 'ERROR' else None,
                       error_category_ids=(bundle['profiles'][profile_id]['category_ids']
                                           if condition == 'ERROR' else []),
                       source_synthetic_id=sid)
            if condition == 'ERROR':
                job['user_prompt'] += error_suffix(bundle, profile_id)
            jobs[job['synthetic_id']] = job
    return [jobs[sid] for sid in config['execution_order']]


def frozen_config(bundle: dict, settings: dict, jobs: list[dict]) -> dict:
    if settings != bundle['config']['generator']:
        raise ValueError('This comparison keeps the historical generator settings fixed')
    return {'experiment': bundle['config'], 'experiment_sha256': bundle['config_sha256'],
            'generator': dict(settings),
            'code_sha256': {name: sha256_file(Path(path)) for name, path in {
                'error_profile_generator': __file__, 'bounds_generator': bounds.__file__,
                'generation_helpers': gen.__file__, 'fresh_helpers': fresh.__file__}.items()},
            'request_sha256_by_item': {j['synthetic_id']: gen.json_hash(gen.build_request(j, settings))
                                      for j in jobs}}


def verify_run(run: Path, manifest: dict, jobs: list[dict], settings: dict) -> None:
    # Reuse the archived request, response, essay and export integrity checks.
    bounds.verify_run(run, manifest, jobs, settings)
    for job in jobs:
        if any(manifest['items'][job['synthetic_id']].get(key) != job[key] for key in ITEM_KEYS):
            raise ValueError('Preselected profile or pairing metadata changed')


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    gen.export_candidates(run, manifest)
    exported = ['synthetic_candidates.jsonl']
    rows = [item for item in manifest['items'].values() if item['status'] == gen.CANDIDATE]
    if len(rows) == bundle['config']['planned_essays']:
        random.Random(bundle['config']['review_shuffle_seed']).shuffle(rows)
        neutral, mapping = [], []
        cards = {c['prompt_id']: c for c in bundle['source']['config']['items']}
        md = ['# Essays for independent scoring', '',
              'Score the text as written. Record TR/CC/LR/GRA, evidence and naturalness.',
              'Generation targets and conditions are withheld. Do not infer scores from IDs.', '']
        for number, item in enumerate(rows, 1):
            rid = f'H{number:03d}'
            essay = (run / item['essay_path']).read_text(encoding='utf-8').strip()
            neutral.append({'review_id': rid, 'prompt': item['prompt_text'], 'essay': essay})
            card = cards[item['source_prompt_id']]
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
            'label_source': 'examiner', 'reviewer_id': None, 'scored_at': None,
            'tool_assistance': None, 'blinding_status': None,
            'note': 'Copy outside this frozen run before entering scores; keep every ID.',
            'items': [{'review_id': r['review_id'], 'scores': {c: None for c in CRITERIA},
                       'naturalness': None, 'notes': '', 'control_review': None} for r in neutral]})
        atomic_write_json(run / 'language_review_template.json', {
            'note': 'Copy outside the run. First annotate error spans without the private mapping. '
                    'null means not reviewed; [] means reviewed and no errors found. '
                    'Use one focal category per occurrence; note overlaps without double-counting.',
            'allowed_categories': list(bundle['categories']) + ['OTHER'],
            'items': [{'review_id': r['review_id'], 'reviewed': False,
                       'observed_errors': None,
                       'notes': ''} for r in neutral],
            'error_record_schema': {'category_id': 'one allowed category',
                                    'quote': 'exact contiguous essay span',
                                    'start_char': 'zero-based offset in scoring_inputs essay',
                                    'suggested_correction': 'reviewer correction',
                                    'explanation': 'why this is an error; record ambiguity in notes'}})
        codebook = ['# Language observations — reviewer codebook', '',
                    'Annotate the text you see. No category is required to occur.',
                    'Not all categories are grammar: spelling/word formation concern LR, '
                    'and vague reference concerns cohesion. Score the essay before this pass.',
                    'Use one focal category for a minimal span. Prefer HOM over SPELL for a '
                    'supported homophone substitution, APOS over PUNC for an apostrophe, '
                    'and FRAG for a phrase without a complete sentence structure. '
                    'Do not automatically count every passive, contraction, or that/which choice as wrong.',
                    'Record uncertainty in notes; do not guess the intended generation condition.', '',
                    '| Code | Name | Observation area |', '|---|---|---|']
        codebook += [f'| {c["id"]} | {c["name"]} | {c["assessment_area"]} |'
                     for c in bundle['catalog']['categories']]
        codebook += ['| OTHER | Other justified language issue | Explain and quote the evidence |', '']
        atomic_write_text(run / 'language_review_codebook.md', '\n'.join(codebook))
        overlaps = []
        for index, left in enumerate(rows):
            for right in rows[index + 1:]:
                overlaps.append({'left': left['synthetic_id'], 'right': right['synthetic_id'],
                                 'same_question': left['source_prompt_id'] == right['source_prompt_id'],
                                 **fresh.text_overlap(
                                     (run / left['essay_path']).read_text(encoding='utf-8'),
                                     (run / right['essay_path']).read_text(encoding='utf-8'))})
        atomic_write_json(run / 'overlap_report.json', {
            'note': 'Researcher-only diagnostic; no automatic rejection threshold.', 'pairs': overlaps})
        exported += ['scoring_inputs.jsonl', 'essays_for_review.md', 'id_mapping_private.json',
                     'examiner_scores_template.json', 'language_review_template.json',
                     'language_review_codebook.md', 'overlap_report.json']
    manifest['exports'] = {name: sha256_file(run / name) for name in exported}
    atomic_write_json(run / 'run_manifest.json', manifest)


def run_batch(bundle: dict, settings: dict, jobs: list[dict], run: Path,
              client: Any, *, resume: bool = False) -> dict:
    run = run.resolve()
    frozen = frozen_config(bundle, settings, jobs)
    path = run / 'run_manifest.json'
    if resume:
        if not path.is_file():
            raise ValueError('No error-profile run to resume')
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
    parser.add_argument('--preview', type=Path, help='Offline requests and collapsible Markdown; no API')
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    bundle = load_bundle(args.config)
    jobs = prepare_jobs(bundle)
    settings = gen.runtime_settings(bundle['config'])
    if args.preview:
        markdown = args.preview.with_suffix('.md')
        if (args.resume or args.preview.exists() or markdown.exists()
                or args.preview.resolve() == markdown.resolve()):
            raise ValueError('Use a new preview .json path and matching .md path; no --resume')
        frozen = frozen_config(bundle, settings, jobs)
        atomic_write_json(args.preview, {'status': 'preview_only_no_generation',
            'config': frozen, 'requests': [
                {**{key: job[key] for key in ITEM_KEYS}, 'request': gen.build_request(job, settings)}
                for job in jobs]})
        lines = ['# Error-profile pilot: exact requests', '',
                 'Researcher-only preview; no essays generated.', '',
                 '<details><summary>Shared developer prompt</summary>', '', '~~~text',
                 jobs[0]['developer_prompt'], '~~~', '', '</details>', '']
        for job in jobs:
            lines += [f'<details><summary>{job["synthetic_id"]}</summary>', '', '~~~text',
                      job['user_prompt'], '~~~', '', '</details>', '']
        atomic_write_text(markdown, '\n'.join(lines))
        print(f'Saved {len(jobs)} offline requests and Markdown; no API calls')
        return 0
    run = args.run_dir or resolve_project_path(bundle['config']['recommended_run_dir'])
    if run.exists() and not args.resume:
        raise ValueError('Run directory exists; use --resume or a new --run-dir')
    if args.resume:
        manifest = json.loads((run / 'run_manifest.json').read_text(encoding='utf-8'))
        if manifest.get('run_kind') != RUN_KIND or manifest['config'] != frozen_config(bundle, settings, jobs):
            raise ValueError('Frozen configuration changed; use a new run')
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
