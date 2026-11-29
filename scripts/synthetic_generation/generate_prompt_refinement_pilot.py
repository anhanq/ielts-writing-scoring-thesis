#!/usr/bin/env python3
"""Generate 18 L/P/LP essays; retain six historical ERROR essays as CURRENT.

No entry point has been run during preparation. --preview is offline.
Generation never labels, filters by score, or regenerates the historical essays.
"""
from __future__ import annotations

import argparse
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
from scripts.synthetic_generation import generate_error_profile_pilot as previous
from scripts.synthetic_generation import generate_prompt_bounds_pilot as bounds
from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.synthetic_generation import generate_fresh_prompt_pilot as fresh

CONFIG = ROOT / 'experiments/prompt_refinement_pilot/v1/batch_config.json'
RUN_KIND = 'prompt_refinement_historical_current_v1'
CONDITIONS = ('L', 'P', 'LP')
COMPARISON_CONDITIONS = ('CURRENT', *CONDITIONS)
CRITERIA = bounds.CRITERIA
PROMPTS = bounds.PROMPTS
ITEM_KEYS = previous.ITEM_KEYS + ('reference_id', 'lexical_applicable',
                                  'lexical_applied', 'structural_applied')


def load_bundle(path: Path = CONFIG) -> dict:
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config['experiment_kind'] != RUN_KIND
            or config['generation_conditions'] != list(CONDITIONS)
            or config['comparison_conditions'] != list(COMPARISON_CONDITIONS)
            or config['planned_new_essays'] != 18 or config['historical_reference_essays'] != 6
            or config['total_comparison_essays'] != 24
            or config['replicates_per_prompt_condition'] != 2
            or config['review_id_prefix'] != 'J'
            or type(config['review_shuffle_seed']) is not int
            or config['selection_stage']['implemented'] is not False
            or config['observed_score_labels'] is not None
            or config['observed_feature_labels'] is not None):
        raise ValueError('Expected fixed 18-new + 6-historical design, without selection')
    source = previous.load_bundle(bounds.checked_ref(config['source_config']))
    source_jobs = previous.prepare_jobs(source)
    manifest_path = bounds.checked_ref(config['source_run_manifest'])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    settings = config['generator']
    if (settings != source['config']['generator']
            or config['shared_generation_constraints'] != source['config']['shared_generation_constraints']
            or manifest['run_kind'] != previous.RUN_KIND
            or manifest['config'] != previous.frozen_config(source, settings, source_jobs)
            or manifest['candidate_count'] != 12
            or any(x['status'] != gen.CANDIDATE for x in manifest['items'].values())):
        raise ValueError('Historical run/settings/constraints changed or incomplete')
    previous.verify_run(manifest_path.parent, manifest, source_jobs, settings)
    snapshot = json.loads(bounds.checked_ref(config['current_method_snapshot']).read_text(encoding='utf-8'))
    mapping = json.loads((manifest_path.parent / 'id_mapping_private.json').read_text(encoding='utf-8'))['items']
    old_mapping = {x['review_id']: x for x in mapping}
    originals = {j['synthetic_id']: j for j in source_jobs if j['condition'] == 'ERROR'}
    references = snapshot['items']
    if (len(references) != 6
            or {r['reference_id'] for r in references} != {'H002', 'H003', 'H004', 'H009', 'H011', 'H012'}
            or len({r['mapping']['synthetic_id'] for r in references}) != 6):
        raise ValueError('CURRENT must contain exactly the six historical ERROR essays')
    for row in references:
        rid, item_map = row['reference_id'], row['mapping']
        sid = item_map['synthetic_id']
        if (row['condition'] != 'CURRENT' or row['source_condition'] != 'ERROR'
                or item_map != old_mapping[rid] or item_map['condition'] != 'ERROR'
                or sid not in originals
                or row['prompt'] != originals[sid]['prompt_text']
                or row['score_review']['review_id'] != rid
                or row['language_review']['review_id'] != rid
                or set(row['score_review']['scores']) != set(CRITERIA)
                or any(not bounds.numeric_band(v) for v in row['score_review']['scores'].values())
                or row['language_review']['reviewed'] is not True):
            raise ValueError('Historical reference identity/labels changed')
        request_path = bounds.checked_ref(row['request_ref'])
        essay_path = bounds.checked_ref(row['essay_ref'])
        recorded = manifest['items'][sid]
        if (request_path != manifest_path.parent / recorded['attempts'][0]['request_path']
                or essay_path != manifest_path.parent / recorded['essay_path']
                or json.loads(request_path.read_text(encoding='utf-8')) != gen.build_request(originals[sid], settings)
                or essay_path.read_text(encoding='utf-8').strip() != row['essay']
                or row['word_count'] != recorded['word_count']):
            raise ValueError('Reference request/essay no longer matches the source run')
    slots = {(s['prompt_id'], s['replicate']): s for s in config['slots']}
    expected_slots = {(pid, rep) for pid in PROMPTS for rep in (1, 2)}
    if len(config['slots']) != 6 or set(slots) != expected_slots:
        raise ValueError('Expected all six original prompt/replicate slots')
    refs = {r['reference_id']: r for r in references}
    for key, slot in slots.items():
        m = refs[slot['reference_id']]['mapping']
        if (key != (m['source_prompt_id'], m['replicate'])
                or slot['profile_id'] != m['assigned_profile_id']
                or slot['source_synthetic_id'] != m['synthetic_id']
                or slot['lexical_applicable'] != (slot['prompt_id'] == 'OQ_54')):
            raise ValueError('Reference pairing/profile assignment changed')
    paths = {k: bounds.checked_ref(v) for k, v in config['prompt_files'].items()}
    if set(paths) != {'lexical', 'structural', 'repertoires'}:
        raise ValueError('Missing prompt definition')
    lexical = json.loads(paths['lexical'].read_text(encoding='utf-8'))
    structural = paths['structural'].read_text(encoding='utf-8')
    repertoires = json.loads(paths['repertoires'].read_text(encoding='utf-8'))
    if (lexical['applies_to_prompt_ids'] != ['OQ_54']
            or len(lexical['replacements']) != 2 or set(repertoires) != set(source['profiles'])
            or '$profile_repertoire' not in structural):
        raise ValueError('Invalid lexical or structural specification')
    for pid, rep in repertoires.items():
        if rep['category_ids'] != source['profiles'][pid]['category_ids'] or not rep['text'].strip():
            raise ValueError('Repertoire must retain its assigned error tendencies')
    expected_jobs = {f'PRF1_{pid}_{condition}_R{rep}' for pid, rep in slots for condition in CONDITIONS}
    if len(config['execution_order']) != 18 or set(config['execution_order']) != expected_jobs:
        raise ValueError('Execution order must contain exactly 18 new calls')
    prepared = json.loads(bounds.checked_ref(config['prepared_requests']).read_text(encoding='utf-8'))['requests']
    if (len(prepared) != 18 or {r['synthetic_id'] for r in prepared} != expected_jobs):
        raise ValueError('Prepared request specification is incomplete')
    return {'config': config, 'config_sha256': sha256_file(path), 'source': source,
            'source_run': manifest_path.parent, 'originals': originals, 'slots': slots,
            'snapshot': snapshot, 'lexical': lexical, 'structural': structural,
            'repertoires': repertoires, 'catalog': source['catalog'],
            'categories': source['categories'],
            'prepared_requests': {r['synthetic_id']: r['request'] for r in prepared}}


def prepare_jobs(bundle: dict) -> list[dict]:
    jobs = {}
    for slot in bundle['slots'].values():
        original = bundle['originals'][slot['source_synthetic_id']]
        for condition in CONDITIONS:
            job = dict(original)
            applied = condition in ('L', 'LP') and slot['lexical_applicable']
            text = original['user_prompt']
            if applied:
                for replacement in bundle['lexical']['replacements']:
                    if text.count(replacement['old']) != 1 or not replacement['new'].strip():
                        raise ValueError('Lexical replacement does not uniquely match the historical prompt')
                    text = text.replace(replacement['old'], replacement['new'], 1)
                if 'required forced synonyms' in text or 'plus a short forced synonym sequence' in text:
                    raise ValueError('Obsolete lexical requirements remain')
            structural_applied = condition in ('P', 'LP')
            if structural_applied:
                text += Template(bundle['structural']).substitute(
                    profile_repertoire=bundle['repertoires'][slot['profile_id']]['text'])
            sid = f'PRF1_{slot["prompt_id"]}_{condition}_R{slot["replicate"]}'
            job.update(synthetic_id=sid, condition=condition, user_prompt=text,
                       source_synthetic_id=original['synthetic_id'],
                       reference_id=slot['reference_id'], lexical_applicable=slot['lexical_applicable'],
                       lexical_applied=applied, structural_applied=structural_applied)
            if gen.build_request(job, bundle['config']['generator']) != bundle['prepared_requests'][sid]:
                raise ValueError('Constructed request differs from the reviewed preparation artifact')
            jobs[sid] = job
    return [jobs[sid] for sid in bundle['config']['execution_order']]


def frozen_config(bundle: dict, settings: dict, jobs: list[dict]) -> dict:
    if settings != bundle['config']['generator']:
        raise ValueError('Historical model/settings must remain fixed')
    return {'experiment': bundle['config'], 'experiment_sha256': bundle['config_sha256'],
            'generator': dict(settings),
            'code_sha256': {name: sha256_file(Path(path)) for name, path in {
                'refinement_generator': __file__, 'error_generator': previous.__file__,
                'bounds_generator': bounds.__file__, 'generation_helpers': gen.__file__,
                'fresh_helpers': fresh.__file__}.items()},
            'request_sha256_by_item': {j['synthetic_id']: gen.json_hash(gen.build_request(j, settings))
                                      for j in jobs}}


def verify_run(run: Path, manifest: dict, jobs: list[dict], settings: dict) -> None:
    for item in manifest['items'].values():
        relatives = [item['essay_path']] if 'essay_path' in item else []
        relatives += [a[k] for a in item['attempts'] for k in ('request_path', 'response_path') if k in a]
        if any(not (run / rel).resolve().is_relative_to(run.resolve()) for rel in relatives):
            raise ValueError('Recorded path escapes this run')
    if any(not (run / rel).resolve().is_relative_to(run.resolve()) for rel in manifest.get('exports', {})):
        raise ValueError('Export path escapes this run')
    bounds.verify_run(run, manifest, jobs, settings)
    for job in jobs:
        if any(manifest['items'][job['synthetic_id']].get(k) != job[k] for k in ITEM_KEYS):
            raise ValueError('Refinement/pairing metadata changed')


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    gen.export_candidates(run, manifest)
    exported = ['synthetic_candidates.jsonl']
    items = [x for x in manifest['items'].values() if x['status'] == gen.CANDIDATE]
    if len(items) == bundle['config']['planned_new_essays']:
        random.Random(bundle['config']['review_shuffle_seed']).shuffle(items)
        neutral, mapping, score_rows, language_rows = [], [], [], []
        cards = {c['prompt_id']: c for c in bundle['source']['source']['config']['items']}
        guide = ['# Examiner scoring and language review — J001–J018', '',
                 'Score all essays before reviewing errors. Keep generation conditions hidden during both passes.',
                 'Use the same Task 2 rubric and half-band criterion recording convention as the H-series.',
                 'Record reviewer identity, date, tool assistance and prior exposure. Do not infer missing metadata.',
                 'Naturalness: Natural / Fairly natural / Slightly forced / Clearly forced.',
                 'After both passes are locked, request the separate private control/profile checklist.',
                 'Partial error reviews remain unreviewed in JSON until complete. No error quota applies.',
                 'Preserve accepted or uncertain cases in notes; one focal code per occurrence.', '',
                 '- Reviewer ID and date:', '- Tools/assistance:', '- Prior exposure:',
                 '- Scoring pass locked at:', '- Error-review pass locked at:', '']
        private = ['# Private control and structural-repertoire review', '',
                   'Release only after scoring and observed-error coding are locked. Never infer control success from a score.',
                   'Control: Met / Partially met / Not met / Uncertain. Structural review is Not applicable for L.',
                   'Record exact evidence; distinguish target weaknesses from unintended effects.',
                   'Do not revise independent scores merely because a weakness was intentional.', '']
        for number, item in enumerate(items, 1):
            rid = f'J{number:03d}'
            essay = (run / item['essay_path']).read_text(encoding='utf-8').strip()
            card = cards[item['source_prompt_id']]
            neutral.append({'review_id': rid, 'prompt': item['prompt_text'], 'essay': essay})
            mapping.append({'review_id': rid, **{k: item[k] for k in ITEM_KEYS if k != 'prompt_text'},
                            'component_targets': card['component_targets'], 'component_bounds': card['component_bounds']})
            score_rows.append({'review_id': rid, 'scores': {c: None for c in CRITERIA},
                               'naturalness': None, 'control_review': None, 'notes': ''})
            language_rows.append({'review_id': rid, 'reviewed': False, 'observed_errors': None, 'notes': ''})
            guide += [f'## {rid}', '', '### Question', '', item['prompt_text'], '', '### Essay', '', essay, '',
                      '### Round A — scores and naturalness', '',
                      '| Criterion | Score | Reason and evidence |', '|---|---:|---|',
                      *[f'| {c} | | |' for c in CRITERIA], '',
                      '- Naturalness:', '- Evidence:', '- Doubts:', '- Revision history:', '',
                      '### Round B — observed language errors', '',
                      '- Completeness: Not started / Partial / Complete', '',
                      '| Location | Exact quote | Code | Minimal fix | Reason / impact |',
                      '|---|---|---|---|---|', '| | | | | |', '',
                      '- Uncertain / acceptable:', '- Recurrent difficulties and correct uses:',
                      '- Distribution / voice:', '- Other:', '']
            control = (bundle['lexical']['replacements'][1]['new'] if item['lexical_applied']
                       else card['control']['instruction'])
            private += [f'## {rid}', '', f'Condition: {item["condition"]}; slot: {item["pair_id"]}.',
                        f'Historical comparator: {item["reference_id"]}.',
                        f'Lexical revision applied: {item["lexical_applied"]}.',
                        f'Structural repertoire applied: {item["structural_applied"]}.', '',
                        '**Writing control**', '', control, '',
                        '- Decision and criterion-by-criterion evidence:', '- Unintended effects:', '',
                        '**Selected error tendencies**', '',
                        *[f'- {bundle["categories"][c]["name"]}: {bundle["categories"][c]["instruction"]}'
                          for c in item['error_category_ids']], '',
                        '- Both tendencies present? Evidence:', '- Recurrence and successful uses:', '',
                        '**Structural repertoire**', '',
                        (Template(bundle['structural']).substitute(
                            profile_repertoire=bundle['repertoires'][item['assigned_profile_id']]['text'])
                         if item['structural_applied'] else 'Not applicable: no added repertoire instructions.'), '',
                        '- Reliable versus less secure constructions visible? Evidence:',
                        '- Original mixture, clarity and strengths preserved?',
                        '- Keep / Reconsider / Exclude, with reasons:', '- Reviewer/date/assistance:', '']
        guide += ['## Neutral error codebook', '', '| Code | Name | Area |', '|---|---|---|']
        guide += [f'| {c["id"]} | {c["name"]} | {c["assessment_area"]} |' for c in bundle['catalog']['categories']]
        guide += ['| OTHER | Other contextual issue; explain | Context-dependent |', '',
                  'Passive voice, contractions and that/which are not automatically errors. Do not count secondary overlap twice.', '']
        atomic_write_text(run / 'scoring_inputs.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in neutral))
        atomic_write_text(run / 'examiner_scoring_guide.md', '\n'.join(guide))
        atomic_write_text(run / 'after_scoring_control_review.md', '\n'.join(private))
        atomic_write_json(run / 'id_mapping_private.json', {'items': mapping})
        atomic_write_json(run / 'current_method_reference_private.json', bundle['snapshot'])
        atomic_write_json(run / 'examiner_scores_template.json', {
            'label_source': 'examiner', 'reviewer_id': None, 'scored_at': None, 'tool_assistance': None,
            'blinding_status': None, 'note': 'Copy outside the run before filling. New essays only; CURRENT scores are historical.',
            'items': score_rows})
        atomic_write_json(run / 'language_review_template.json', {
            'note': 'Copy outside the run. null means unreviewed; [] means completely reviewed with no errors.',
            'allowed_categories': list(bundle['categories']) + ['OTHER'], 'items': language_rows,
            'error_record_schema': {'category_id': 'allowed code', 'quote': 'exact contiguous span',
                                    'start_char': 'zero-based character offset in essay', 'suggested_correction': 'minimal fix or —',
                                    'explanation': 'reason/impact'}})
        all_texts = [(x['synthetic_id'], x['source_prompt_id'], (run / x['essay_path']).read_text(encoding='utf-8')) for x in items]
        all_texts += [(x['reference_id'], x['mapping']['source_prompt_id'], x['essay']) for x in bundle['snapshot']['items']]
        overlap = [{'left': a[0], 'right': b[0], 'same_question': a[1] == b[1], **fresh.text_overlap(a[2], b[2])}
                   for i, a in enumerate(all_texts) for b in all_texts[i + 1:]]
        atomic_write_json(run / 'overlap_report.json', {'note': '24-text diagnostic only; no automatic rejection.', 'pairs': overlap})
        exported += ['scoring_inputs.jsonl', 'examiner_scoring_guide.md', 'after_scoring_control_review.md',
                     'id_mapping_private.json', 'current_method_reference_private.json',
                     'examiner_scores_template.json', 'language_review_template.json', 'overlap_report.json']
    manifest['exports'] = {name: sha256_file(run / name) for name in exported}
    atomic_write_json(run / 'run_manifest.json', manifest)


def run_batch(bundle: dict, settings: dict, jobs: list[dict], run: Path,
              client: Any, *, resume: bool = False) -> dict:
    run = run.resolve()
    frozen = frozen_config(bundle, settings, jobs)
    path = run / 'run_manifest.json'
    if resume:
        if not path.is_file():
            raise ValueError('No prompt-refinement run to resume')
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
        if args.preview.resolve().is_relative_to(bundle['source_run'].resolve()):
            raise ValueError('Preview cannot be written inside the historical run')
        frozen = frozen_config(bundle, settings, jobs)
        atomic_write_json(args.preview, {'status': 'preview_only_no_generation',
            'config': frozen, 'requests': [
                {**{key: job[key] for key in ITEM_KEYS}, 'request': gen.build_request(job, settings)}
                for job in jobs]})
        lines = ['# Prompt-refinement pilot: exact requests', '',
                 'Researcher-only preview; 18 new requests and six historical references. No essays generated.', '',
                 '<details><summary>Shared developer prompt</summary>', '', '~~~text',
                 jobs[0]['developer_prompt'], '~~~', '', '</details>', '']
        for job in jobs:
            lines += [f'<details><summary>{job["synthetic_id"]}</summary>', '', '~~~text',
                      job['user_prompt'], '~~~', '', '</details>', '']
        atomic_write_text(markdown, '\n'.join(lines))
        print(f'Saved {len(jobs)} offline requests and Markdown; no API calls')
        return 0
    run = args.run_dir or resolve_project_path(bundle['config']['recommended_run_dir'])
    if run.resolve().is_relative_to(bundle['source_run'].resolve()):
        raise ValueError('New outputs cannot be written inside the historical run')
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
