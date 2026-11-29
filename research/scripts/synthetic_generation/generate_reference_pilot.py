#!/usr/bin/env python3
"""Generate paired controlled essays with/without one frozen learner example.

Default: three prompts x two independent conditions = six new essays. Preview
is offline and never loads credentials or the SDK. No score labels are assigned.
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

from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path, same_run_configuration

CONFIG = ROOT / 'experiments/reference_example_pilot/v1/batch_config.json'
RUN = ROOT / 'experiments/reference_example_pilot/v1/runs/run_01'
CONDITIONS = ('controlled_no_example', 'controlled_with_example')
RUN_KIND = 'controlled_reference_example_pilot_v1'


def checked_ref(ref: dict) -> Path:
    path = resolve_project_path(ref['path'])
    if sha256_file(path) != ref['sha256']:
        raise ValueError(f'Frozen input changed: {path}')
    return path


def load_bundle(path: Path = CONFIG) -> dict:
    config = json.loads(path.read_text(encoding='utf-8'))
    if config['experiment_kind'] != RUN_KIND or config['conditions'] != list(CONDITIONS):
        raise ValueError('Unexpected experiment design')
    base = gen.load_bundle(checked_ref(config['base_generation_config']))
    seeds = [json.loads(line) for line in checked_ref(config['seed_library']).read_text().splitlines()]
    by_id = {s['record_id']: s for s in seeds}
    if len(by_id) != len(seeds):
        raise ValueError('Duplicate seed record IDs')
    selection = json.loads(checked_ref(config['reference_selection']).read_text())
    template = checked_ref(config['reference_template']).read_text()
    if selection['target_config_sha256'] != base['config_sha256']:
        raise ValueError('Reference selection is for a different target config')
    selected = {r['prompt_id']: r for r in selection['items']}
    pids = config['prompt_ids']
    if len(pids) != len(set(pids)) or set(selected) != set(pids):
        raise ValueError('Reference selection must cover each selected prompt exactly once')
    if len(selected) != len(selection['items']):
        raise ValueError('Duplicate reference selection')
    targets = {i['prompt_id']: i for i in base['config']['items']}
    cards = {c['prompt']['source_prompt_id']: c for c in base['cards']}
    references = {}
    excluded = set(config['excluded_seed_record_ids'])
    for pid in pids:
        choice = selected[pid]
        s = by_id[choice['seed_record_id']]
        target, prompt = targets[pid], cards[pid]['prompt']
        if (s['record_id'] in excluded or not s['complete_17_features'] or s['selection_flags']
                or s['selection_status'] != 'candidate_for_target_card'
                or s['provenance']['authorship_type'] != 'learner_essay'
                or s['provenance']['score_verification_status'] != 'human_verified'):
            raise ValueError(f'Ineligible reference: {s["record_id"]}')
        if float(s['overall_band']) != target['intended_overall_band']:
            raise ValueError(f'Reference band differs from intended band: {pid}')
        if (s['prompt']['canonical_prompt_id'] == prompt['canonical_prompt_id']
                or s['prompt']['prompt_primary_topic'] == prompt['primary_topic']):
            raise ValueError(f'Reference must use a different question and topic: {pid}')
        if s['prompt']['prompt_question_type'] != prompt['question_type']:
            raise ValueError(f'Reference task type differs: {pid}')
        if set(s['final_levels']) != set(gen.FEATURES) or any(
                not s['feature_evidence'][f].get('reviewed_at') for f in gen.FEATURES):
            raise ValueError(f'Reference feature review incomplete: {pid}')
        differences = {f: {'example_level': s['final_levels'][f], 'target_level': level}
                       for f, level in target['controlled_target_levels'].items()
                       if s['final_levels'][f] != level}
        if differences != choice['feature_differences']:
            raise ValueError(f'Unreviewed example/profile difference: {pid}')
        if set(choice['difference_rationales']) != set(differences):
            raise ValueError(f'Missing difference rationale: {pid}')
        if gen.sha256_text(s['essay']) != choice['essay_sha256']:
            raise ValueError(f'Reference essay changed: {pid}')
        if gen.sha256_text(s['original_prompt']) != choice['question_sha256']:
            raise ValueError(f'Reference question changed: {pid}')
        references[pid] = s
    order = config['execution_order']
    expected = {f'REF1_{pid}_{suffix}' for pid in pids for suffix in ('NOEX', 'EX')}
    if len(order) != len(expected) or set(order) != expected or config['planned_essays'] != len(expected):
        raise ValueError('Execution order must contain every pair exactly once')
    return {'config': config, 'config_sha256': sha256_file(path), 'base': base,
            'references': references, 'reference_template': template, 'selection': selection}


def prepare_jobs(bundle: dict) -> list[dict]:
    original = {j['source_prompt_id']: j for j in gen.prepare_jobs(bundle['base'])
                if j['condition'] == 'controlled'}
    jobs = {}
    for pid in bundle['config']['prompt_ids']:
        reference = bundle['references'][pid]
        # Explicit allowlist: reviewer notes, source IDs and criterion scores are
        # provenance only; they never enter the reference message.
        data = {'question': reference['original_prompt'],
                'source_reported_overall_band': float(reference['overall_band']),
                'essay': reference['essay']}
        prefix = Template(bundle['reference_template']).substitute(
            reference_json=json.dumps(data, ensure_ascii=False, indent=2))
        for condition, suffix in zip(CONDITIONS, ('NOEX', 'EX')):
            job = dict(original[pid])
            job.update(synthetic_id=f'REF1_{pid}_{suffix}', condition=condition,
                       matched_reference_record_id=reference['record_id'],
                       reference_in_input=condition == CONDITIONS[1])
            if job['reference_in_input']:
                job['user_prompt'] = prefix + '\n\n' + job['user_prompt']
            jobs[job['synthetic_id']] = job
    return [jobs[sid] for sid in bundle['config']['execution_order']]


def frozen_config(bundle: dict, settings: dict, jobs: list[dict]) -> dict:
    return {'experiment': bundle['config'], 'experiment_sha256': bundle['config_sha256'],
            'base_config_sha256': bundle['base']['config_sha256'],
            'script_sha256': sha256_file(Path(__file__)),
            'generation_helpers_sha256': sha256_file(Path(gen.__file__)),
            'generator': settings,
            'request_sha256_by_item': {j['synthetic_id']: gen.json_hash(gen.build_request(j, settings)) for j in jobs}}


def verify_run(run: Path, manifest: dict, jobs: list[dict], settings: dict) -> None:
    gen.verify_resume_files(run, manifest)
    if set(manifest['items']) != {j['synthetic_id'] for j in jobs}:
        raise ValueError('Run item IDs changed')
    for job in jobs:
        item = manifest['items'][job['synthetic_id']]
        for key in ('synthetic_id', 'condition', 'source_prompt_id', 'canonical_prompt_id',
                    'prompt_text', 'intended_overall_band', 'source_card_id',
                    'matched_reference_record_id', 'reference_in_input'):
            if item[key] != job[key]:
                raise ValueError(f'Run item provenance changed: {job["synthetic_id"]}/{key}')
        for index, attempt in enumerate(item['attempts']):
            feedback = item['attempts'][index-1].get('structural_problems') if index else None
            actual = json.loads((run/attempt['request_path']).read_text())
            if actual != gen.build_request(job, settings, feedback):
                raise ValueError('Recorded request differs from experimental condition')


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace('’', "'"))


def overlap(essay: str, reference: str) -> dict:
    a, b = tokens(essay), tokens(reference)
    ag = {tuple(a[i:i+12]) for i in range(max(0, len(a)-11))}
    bg = {tuple(b[i:i+12]) for i in range(max(0, len(b)-11))}
    return {'exact_normalized_duplicate': a == b,
            'shared_12grams': [' '.join(g) for g in sorted(ag & bg)]}


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    gen.export_candidates(run, manifest)
    rows = []
    copy_checks = []
    for item in manifest['items'].values():
        if item['status'] != gen.CANDIDATE:
            continue
        essay = (run / item['essay_path']).read_text().strip()
        rows.append({'synthetic_id': item['synthetic_id'], 'prompt': item['prompt_text'], 'essay': essay})
        copy_checks.append({'synthetic_id': item['synthetic_id'], 'condition': item['condition'],
            'references': {s['record_id']: overlap(essay, s['essay']) for s in bundle['references'].values()}})
    random.Random(bundle['config']['review_shuffle_seed']).shuffle(rows)
    neutral, mapping, md = [], [], ['# Essays for independent review', '',
        'IDs are local to this run. No reference essays, conditions or target bands are shown.', '']
    for n, row in enumerate(rows, 1):
        rid = f'R{n:03d}'
        neutral.append({'review_id': rid, 'prompt': row['prompt'], 'essay': row['essay']})
        item = manifest['items'][row['synthetic_id']]
        mapping.append({'review_id': rid, **{k: item[k] for k in (
            'synthetic_id', 'condition', 'source_prompt_id', 'intended_overall_band',
            'matched_reference_record_id', 'reference_in_input')}})
        md.extend([f'## {rid}', '', '**Question**', '', row['prompt'], '', '**Essay**', '', row['essay'], ''])
    # Neutral IDs are emitted only for a complete batch so they cannot shift on resume.
    if len(rows) == bundle['config']['planned_essays']:
        atomic_write_text(run / 'scoring_inputs.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in neutral))
        atomic_write_json(run / 'id_mapping_private.json', {'items': mapping})
        atomic_write_text(run / 'essays_for_review.md', '\n'.join(md))
    atomic_write_json(run / 'reference_overlap.json', {
        'method': 'Lowercase English tokens; exact duplicate and shared consecutive 12-token spans against all selected references, for both arms.',
        'policy': 'Review flags only. No automatic rejection, repair or claim of no paraphrase copying.',
        'items': copy_checks})


def run_batch(bundle: dict, settings: dict, jobs: list[dict], run: Path,
              client: Any, *, resume: bool = False) -> dict:
    run = run.resolve()
    frozen = frozen_config(bundle, settings, jobs)
    path = run / 'run_manifest.json'
    if resume:
        if not path.is_file():
            raise ValueError('No reference-pilot run to resume')
    else:
        run.mkdir(parents=True, exist_ok=False)
    with (run / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = json.loads(path.read_text())
            if manifest.get('run_kind') != RUN_KIND or not same_run_configuration(manifest['config'], frozen, Path(__file__)):
                raise ValueError('Frozen configuration changed; do not resume with different inputs')
            if set(manifest['items']) != {j['synthetic_id'] for j in jobs}:
                raise ValueError('Run item IDs changed')
        else:
            manifest = {'run_kind': RUN_KIND, 'created_at': gen.now_utc(), 'config': frozen,
                        'status': 'in_progress', 'items': {}}
            for j in jobs:
                item = {k: j[k] for k in ('synthetic_id', 'condition', 'source_prompt_id',
                    'canonical_prompt_id', 'prompt_text', 'intended_overall_band', 'source_card_id',
                    'matched_reference_record_id', 'reference_in_input')}
                item.update(status='pending', attempts=[], overall_band_label=None, feature_labels=None)
                manifest['items'][j['synthetic_id']] = item
            atomic_write_json(path, manifest)
        verify_run(run, manifest, jobs, settings)
        constraints = bundle['base']['config']['shared_generation_constraints']
        for job in jobs:
            item = manifest['items'][job['synthetic_id']]
            if item['status'] == gen.CANDIDATE:
                continue
            for number in range(len(item['attempts'])+1, constraints['max_attempts_per_item']+1):
                name = f"attempts/{job['synthetic_id']}_{number:02d}"
                req_path, res_path = name+'.request.json', name+'.response.json'
                if (run/req_path).exists() or (run/res_path).exists():
                    raise ValueError('Unregistered attempt exists; inspect before resuming')
                previous = item['attempts'][-1].get('structural_problems') if item['attempts'] else None
                request = gen.build_request(job, settings, previous)
                atomic_write_json(run/req_path, request)
                attempt = {'attempt': number, 'started_at': gen.now_utc(), 'status': 'in_flight',
                           'request_path': req_path, 'request_sha256': sha256_file(run/req_path)}
                item['attempts'].append(attempt)
                item['status'] = 'in_progress'
                manifest['status'] = 'in_progress'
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
                atomic_write_json(run/res_path, record)
                attempt.update(status='recorded', response_path=res_path,
                               response_sha256=sha256_file(run/res_path),
                               **{k: v for k, v in record.items() if k not in ('essay', 'essay_sha256')})
                if record['structural_problems']:
                    item['status'] = 'structural_retry_needed'
                else:
                    ep = f"essays/{job['synthetic_id']}.txt"
                    if (run/ep).exists():
                        raise ValueError('Essay already exists')
                    atomic_write_text(run/ep, record['essay']+'\n')
                    item.update(status=gen.CANDIDATE, essay_path=ep,
                                essay_sha256=sha256_file(run/ep), word_count=record['word_count'])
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
        atomic_write_json(path, manifest)
        export_outputs(run, manifest, bundle)
        return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--run-dir', type=Path, default=RUN)
    p.add_argument('--preview', type=Path, help='Offline request preview; never loads keys or calls API')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--model', help='Override model for both conditions')
    p.add_argument('--reasoning-effort', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    bundle = load_bundle(args.config)
    jobs = prepare_jobs(bundle)
    settings = gen.runtime_settings(bundle['base']['config'], args.model, args.reasoning_effort)
    if args.preview:
        if args.resume or args.preview.exists():
            raise ValueError('Preview requires a new path and cannot be combined with --resume')
        atomic_write_json(args.preview, {'status': 'preview_only_no_generation',
            'config': frozen_config(bundle, settings, jobs),
            'requests': [{'synthetic_id': j['synthetic_id'], 'condition': j['condition'],
                          'request': gen.build_request(j, settings)} for j in jobs]})
        print(f'Saved {len(jobs)} request previews; no API calls')
        return 0
    if args.run_dir.exists() and not args.resume:
        raise ValueError('Run directory exists; use --resume or choose a new --run-dir')
    if args.resume:
        manifest = json.loads((args.run_dir/'run_manifest.json').read_text())
        if manifest.get('run_kind') != RUN_KIND or not same_run_configuration(manifest['config'], frozen_config(bundle, settings, jobs), Path(__file__)):
            raise ValueError('Frozen configuration changed')
        verify_run(args.run_dir, manifest, jobs, settings)
    load_project_environment()
    key = os.getenv('OPENAI_API_KEY')
    if not key:
        raise ValueError('OPENAI_API_KEY is required in shell or project .env')
    from openai import OpenAI
    client = OpenAI(api_key=key, max_retries=0, timeout=settings['timeout_seconds'])
    result = run_batch(bundle, settings, jobs, args.run_dir, client, resume=args.resume)
    print(f"Saved {result['candidate_count']}/{len(jobs)} candidates to {args.run_dir}; no scores assigned")
    return 0 if result['candidate_count'] == len(jobs) else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f'Generation stopped: {exc}', file=sys.stderr)
        raise SystemExit(2) from exc
