"""Apply the confirmed exclusion rule to the reviewed 1,279-candidate inventory."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.student_training import prepare_synthetic_train as audit

PARENT = audit.DEST
DEST = PARENT.with_name('synthetic_release_v2')
PROTECTED = ('shared_dev', 'cambridge_reserve')


def equivalent_question(record):
    return any(record[role]['same_family'] for role in PROTECTED)


def evaluation_ids(dev, kaggle_train, cambridge):
    previous = audit.read_json(PARENT / 'evaluation_guard_PRIVATE.json')
    details = previous['cambridge_guard_details']
    dev_conflicts = {i for i, matches in details.items() if matches['shared_dev']['same_family']}
    seed_exposure = {i for i, matches in details.items() if matches['seed']['same_family']}
    kaggle_conflicts = [r for r in previous['kaggle_training_rows_flagged_with_same_guard']
                        if equivalent_question(r)]
    blocked = {r['id'] for r in kaggle_conflicts}
    return {
        'dev_ids': [r['id'] for r in dev],
        'cambridge_prompt_ids_reserved_from_synthetic_train': sorted(details),
        'cambridge_ineligible_for_test_against_shared_dev': sorted(dev_conflicts),
        'cambridge_with_seed_family_exposure': sorted(seed_exposure),
        'cambridge_guard_details': details,
        'cambridge_numeric_candidate_ids_after_dev_and_seed_guards': sorted(
            r['prompt_id'] for r in cambridge
            if r['essay'].strip() and r['answer_type'].strip() == 'candidate_answer'
            and r['band_numeric'].strip() and r['prompt_id'] not in dev_conflicts | seed_exposure
        ),
        'kaggle_training_rows_flagged_with_same_guard': kaggle_conflicts,
        'kaggle_training_ids_passing_same_guard': [r['id'] for r in kaggle_train if r['id'] not in blocked],
        'note': 'The same_family field determines exclusion. Precautionary links document related prompts. Cambridge membership is a screening list pending the final test lock.',
    }


def freeze(destination):
    parent_manifest = audit.read_json(PARENT / 'manifest.json')
    for base, hashes in ((ROOT, parent_manifest['inputs']), (PARENT, parent_manifest['files'])):
        for name, digest in hashes.items():
            if audit.kaggle.digest(base / name) != digest:
                raise ValueError(f'Frozen audit input changed: {name}')

    synthetic, dev, kaggle_train, cambridge, seed, _ = audit.collect()
    questions = audit.question_inventory(synthetic, dev, kaggle_train, cambridge, seed)
    rows = audit.indexed(synthetic, 'id')
    decisions = audit.lines(PARENT / 'candidate_audit_PRIVATE.jsonl')
    prior_train = set(audit.indexed(audit.lines(PARENT / 'train.jsonl'), 'id'))
    families = audit.lines(PARENT / 'question_family_audit_PRIVATE.jsonl')
    assert rows.keys() == audit.indexed(decisions, 'id').keys()
    for family in families:
        assert questions[family['question_id']] == family['prompt']
        family['guard'] = 'same_family' if equivalent_question(family) else None

    train = []
    returned = []
    for record in decisions:
        i = record['id']
        candidate = rows[i]
        assert record['question_id'] == candidate['question_id']
        assert record['overall'] == candidate['overall']
        normalized = audit.kaggle.normalize_prompt(candidate['essay']).encode()
        assert sha256(normalized).hexdigest() == record['normalized_essay_sha256']
        if equivalent_question(record):
            record['decision'] = 'same_family_held_out_question'
        elif i != record['essay_representative']:
            record['decision'] = 'related_essay_version'
        else:
            if record['decision'] == 'precautionary_held_out_question':
                returned.append(i)
            record['decision'] = 'train'
            train.append(dict(candidate, family_id=record['family_id'], split='train'))
    released = set(audit.indexed(train, 'id'))
    assert released == prior_train | set(returned)
    assert len(returned) == 234 and len(released) == 1245
    counts = Counter(r['decision'] for r in decisions)
    assert counts == {'train': 1245, 'same_family_held_out_question': 17, 'related_essay_version': 17}
    guard = evaluation_ids(dev, kaggle_train, cambridge)
    matched_size = len(guard['kaggle_training_ids_passing_same_guard'])

    def jsonl(records):
        return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode()

    def pretty(value):
        return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()

    files = {
        'train.jsonl': jsonl(train),
        'dev.jsonl': (PARENT / 'dev.jsonl').read_bytes(),
        'candidate_audit_PRIVATE.jsonl': jsonl(decisions),
        'question_family_audit_PRIVATE.jsonl': jsonl(families),
        'evaluation_guard_PRIVATE.json': pretty(guard),
    }
    manifest = {
        'version': 'synthetic_release_v2',
        'freeze_date': '2026-11-25',
        'parent_release': PARENT.name,
        'question_exclusion_rule': 'Equivalent family in shared Kaggle dev or the Cambridge reserve.',
        'essay_exclusion_rule': 'Keep one representative from each reviewed near-duplicate group.',
        'candidates': len(decisions),
        'decision_counts': counts,
        'restored_related_prompt_rows': len(returned),
        'released_synthetic_questions': len({r['question_id'] for r in train}),
        'released_question_families': len({r['family_id'] for r in train}),
        'cohorts': Counter(r['cohort'] for r in train),
        'score_sources': Counter(r['numerical_label_source'] for r in train),
        'achieved_overall_distribution': dict(sorted(Counter(r['overall'] for r in train).items())),
        'eligible_kaggle_training_rows': matched_size,
        'matched_synthetic_arm_size': matched_size,
        'splits': {'train': {'rows': len(train)}, 'dev': {'rows': len(dev)}},
        'files': {name: sha256(content).hexdigest() for name, content in files.items()},
        'inputs': {str(p.relative_to(ROOT)): audit.kaggle.digest(p)
                   for p in (PARENT / 'manifest.json', Path(__file__).resolve())},
    }
    files['manifest.json'] = pretty(manifest)
    destination.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        path = destination / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f'Different frozen file at {path}')
    for name, content in files.items():
        path = destination / name
        if not path.exists():
            path.write_bytes(content)
    print(json.dumps({'decisions': counts, 'matched_size': matched_size, 'labels': manifest['score_sources']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    freeze(parser.parse_args().output)
