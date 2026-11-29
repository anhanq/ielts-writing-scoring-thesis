"""Read-only research audit; writes only thesis/generated. No model/API calls."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'thesis/generated'
OUT.mkdir(exist_ok=True)
sources = []

def track(path, role):
    p = ROOT / path
    sources.append({'path': path, 'role': role, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    return p

def rows(path, role):
    with track(path, role).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def data(path, role):
    return json.loads(track(path, role).read_text())

def jsonlines(path, role):
    return [json.loads(s) for s in track(path, role).read_text().splitlines() if s.strip()]

def half(value):
    return float((Decimal(str(value)) * 2).quantize(Decimal('1'), rounding=ROUND_HALF_UP) / 2)

def three_decimals(value):
    return str(Decimal(str(value)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))

def tex(s):
    return str(s).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')

def table(name, lines):
    (OUT / name).write_text('\n'.join(' & '.join(map(tex, row)) + r' \\' for row in lines) + '\n')

corpus = rows('data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv', 'Current corpus counts and label provenance')
metadata = rows('data/ielts_writing_seed/essay_prompt_metadata/v4/essay_prompt_metadata.csv', 'Eligibility and historical-field reconciliation')
prompts = rows('data/ielts_writing_seed/prompts/frozen/v1/canonical_prompts.csv', 'Active canonical prompt count')
external = rows('data/external_prompts/selected_prompts.csv', 'External prompt pool')
labels = rows('experiments/band_annotation/final_snapshot_v1/final_feature_labels.csv', 'Final reviewed feature labels')
schema = rows('resources/schemas/band_feature_schema/v2/feature_levels.csv', 'Allowed ordinal levels and polarity')
notes = rows('experiments/reviewer_note_coding/v2/reviewer_note_final_review_1023.csv', 'Final reviewer-note coding')
profiles = rows('experiments/profile_library/v1/criterion_profiles.csv', 'Criterion profile counts')
contexts = rows('experiments/profile_library/v1/profile_contexts.csv', 'Context profile counts')
profile_manifest = data('experiments/profile_library/v1/manifest.json', 'Full-profile and caution counts')
prompt_metrics = data('experiments/prompt_annotation/reports/protocol_v2.1_high_full/annotation_metrics.json', 'Prompt annotation report')
assert len(profiles) == profile_manifest['metrics']['criterion_profiles']
assert len(contexts) == profile_manifest['metrics']['context_profiles']
assert sum(int(r['record_count']) for r in profiles) == profile_manifest['metrics']['criterion_records']
assert dict(Counter(r['evidence_status'] for r in profiles)) == profile_manifest['metrics']['profile_evidence']

pilot_one = {}
for stage in ['evaluation', 'evaluation_human_verified']:
    report = data(f'experiments/pilot_01/{stage}/pilot_01_results.json', 'Pilot 01 evaluation layer and registered denominators')
    review_path = 'experiments/pilot_01/annotation_run/human_review/' + Path(report['review_sheet']).name
    track(review_path, 'Pilot 01 original or informed-review labels')
    assert report['review_sha256'] == sources[-1]['sha256']
    pairs = report['per_pair']
    assert len(pairs) == report['results']['target_direction']['n'] == 8
    assert sum(r['direction_ok'] for r in pairs) == report['results']['target_direction']['pass_count']
    assert sum(r['fidelity_ok_registered'] for r in pairs) == report['results']['target_fidelity_registered_rule']['pass_count']
    assert sum(r['nontarget_cells'] for r in pairs) == report['results']['non_target_stability']['cells'] == 124
    assert sum(r['nontarget_stable'] for r in pairs) == report['results']['non_target_stability']['stable_cells']
    pilot_one[stage] = report['results']

allowed = defaultdict(set)
for r in schema:
    allowed[r['feature_id']].add(int(r['level_ordinal']))
assert len({(r['record_id'], r['feature_id']) for r in labels}) == len(labels)
assert all(int(r['final_level']) in allowed[r['feature_id']] for r in labels)
raw_lookup = {}
blank_rows = 0
for name in ['task_response', 'coherence_cohesion', 'lexical_resource', 'grammatical_range_accuracy']:
    for r in rows(f'data/ielts_writing_seed/human_review/review_{name}.csv', 'Original human-review export'):
        if not r.get('record_id', '').strip():
            blank_rows += 1
            continue
        key = (r['record_id'], r['feature_id'])
        assert key not in raw_lookup
        raw_lookup[key] = r
assert len(raw_lookup) == len(labels)
for r in labels:
    raw = raw_lookup[(r['record_id'], r['feature_id'])]
    for k in ['llm_level', 'final_level', 'agreement', 'quote_placement', 'reviewer_note']:
        assert r[k] == raw[k], (r['record_id'], r['feature_id'], k)

feature_metrics = []
for f in allowed:
    sub = [r for r in labels if r['feature_id'] == f]
    feature_metrics.append({'feature': f, 'n': len(sub),
        'accept': sum(r['agreement'] == 'accept' for r in sub),
        'revise': sum(r['agreement'] == 'revise' for r in sub),
        'down': sum(int(r['final_level']) < int(r['llm_level']) for r in sub),
        'up': sum(int(r['final_level']) > int(r['llm_level']) for r in sub),
        'well_placed': sum(r['quote_placement'] == 'well_placed' for r in sub)})
table('feature_review_rows.tex', [[r['feature'], r['n'], f"{100*r['accept']/r['n']:.1f}", r['down'], r['up'], f"{100*r['well_placed']/r['n']:.1f}"] for r in feature_metrics])
table('feature_schema_rows.tex', [[f, min(v), max(v), 'More dependence' if f=='LR4' else 'Stronger performance'] for f,v in allowed.items()])

corpus_lookup = {r['record_id']:r for r in corpus}
label_mismatches = [r['record_id'] for r in metadata if r['label_type'] != corpus_lookup[r['record_id']]['label_type']]
corpus_summary = {'n':len(corpus), 'sources':dict(Counter(r['source_code'] for r in corpus)),
    'authorship':dict(Counter(r['authorship_type'] for r in corpus)),
    'label_type':dict(Counter(r['label_type'] for r in corpus)),
    'criterion_scale':dict(Counter(r['criterion_scale'] for r in corpus)),
    'underlength':sum(r['underlength_flag']=='True' for r in corpus),
    'source_prompt_ids':len({r['prompt_id'] for r in corpus}),
    'active_canonical_prompts':len(prompts), 'external_prompts':len(external),
    'metadata_label_type_mismatches':len(label_mismatches)}
source_labels = {'ielts_center_1':'MS', 'ielts_center_2':'HF', 'ielts_center_3':'IA', 'ielts_center_4':'CHI'}
table('corpus_rows.tex', [[source_labels[s],len(sub),sum(r['underlength_flag']=='True' for r in sub),sub[0]['criterion_scale'].replace('_',' ')] for s in source_labels for sub in [[r for r in corpus if r['source_code']==s]]])

feature_summary = {'n':len(labels), 'essays':len({r['record_id'] for r in labels}),
    'agreement':dict(Counter(r['agreement'] for r in labels)),
    'quote_placement':dict(Counter(r['quote_placement'] for r in labels)),
    'down':sum(r['down'] for r in feature_metrics), 'up':sum(r['up'] for r in feature_metrics),
    'blank_rows_excluded':blank_rows, 'matches_all_original_review_rows':True}
note_summary = {'n':len(notes), 'taxonomy_status':dict(Counter(r['final_taxonomy_status'] for r in notes)),
    'issue_codes':dict(Counter(r['final_issue_code'] for r in notes)),
    'human_verified':dict(Counter(r['human_verified_coding'] for r in notes))}

fresh = data('experiments/fresh_prompt_pilot/v1/examiner_review_run_01/examiner_scores.json', 'User-supplied examiner scores and provenance')
fresh_summary = data('experiments/fresh_prompt_pilot/v1/examiner_review_run_01/comparison_metrics.json', 'Prompt and condition mapping for fresh pilot')
mapping = {r['review_id']:r for r in fresh_summary['items']}
fresh_rows = []
for r in fresh['items']:
    m=mapping[r['review_id']]
    assert r['scores']==m['scores']
    value=mean(r['scores'].values())
    assert value == m['mean_raw'] and half(value)==m['overall_derived']
    fresh_rows.append({**m,'mean_raw':value,'overall_derived':half(value)})
fresh_groups={}
for condition in ['conventional','controlled']:
    sub=[r for r in fresh_rows if r['condition']==condition]
    fresh_groups[condition]={'n':len(sub),'mean_raw':mean(r['mean_raw'] for r in sub),
        'mean_derived':mean(r['overall_derived'] for r in sub),
        'mae_raw_target':mean(abs(r['mean_raw']-r['intended_overall_band']) for r in sub),
        'mae_derived_target':mean(abs(r['overall_derived']-r['intended_overall_band']) for r in sub),
        'exact_target':sum(r['overall_derived']==r['intended_overall_band'] for r in sub),
        'within_half_target':sum(abs(r['overall_derived']-r['intended_overall_band'])<=.5 for r in sub),
        'naturalness':dict(Counter(r['naturalness'] for r in sub))}
table('fresh_rows.tex',[[r['review_id'],r['source_prompt_id'], 'Conv.' if r['condition']=='conventional' else 'Ctrl.', f"{r['intended_overall_band']:.1f}", f"{r['mean_raw']:.3f}", f"{r['overall_derived']:.1f}"] for r in fresh_rows])
machine=jsonlines('experiments/fresh_prompt_pilot/v1/scoring_run_01/provisional_scores.jsonl','Completed provisional labeler outputs')
machine_lookup={r['review_id']:r for r in machine}
assert len(machine_lookup)==len(fresh_rows)==10
labeler={}
for field in ['TR','CC','LR','GRA','mean','derived']:
    delta=[]
    for r in fresh_rows:
        m=machine_lookup[r['review_id']]
        ms={k:v['band'] for k,v in m['criteria'].items()}
        if field=='mean': a,b=mean(ms.values()),r['mean_raw']
        elif field=='derived':a,b=half(mean(ms.values())),r['overall_derived']
        else:a,b=ms[field],r['scores'][field]
        delta.append(a-b)
    labeler[field]={'n':len(delta),'mae':mean(map(abs,delta)),'bias':mean(delta),'exact':sum(d==0 for d in delta),'within_half':sum(abs(d)<=.5 for d in delta)}
table('labeler_rows.tex',[[k,f"{r['mae']:.3f}",f"{r['bias']:+.3f}",f"{r['exact']}/10",f"{r['within_half']}/10"] for k,r in labeler.items()])

bounds=data('experiments/prompt_bounds_pilot/v1/comparison_run_01/comparison.json','Bounds pilot comparison and frozen targets')
bounds_scores=data('experiments/prompt_bounds_pilot/v1/examiner_review_run_01/examiner_scores_run_01.json','Bounds pilot examiner scores')
score_source = next(r for r in bounds['source_files'] if Path(r['path']).name == 'examiner_scores_run_01.json')
assert score_source['sha256'] == sources[-1]['sha256']
bs_lookup={r['review_id']:r for r in bounds_scores['items']}
bounds_metrics={}
for condition in ['P0','P1','P2','P3']:
    sub=[r for r in bounds['items'] if r['condition']==condition]
    for r in sub: assert r['scores']==bs_lookup[r['review_id']]['scores']
    errors=[abs(r['scores'][k]-r['targets'][k]) for r in sub for k in ['TR','CC','LR','GRA']]
    mae=mean(errors)
    assert abs(mae-bounds['metrics_by_condition'][condition]['component_mae'])<1e-12
    bounds_metrics[condition]={'n':len(sub),'mae':mae,'components':{k:mean(abs(r['scores'][k]-r['targets'][k]) for r in sub) for k in ['TR','CC','LR','GRA']},
        'all_within':sum(all(r['bounds'][k]['lower']<=r['scores'][k]<=r['bounds'][k]['upper'] for k in r['scores']) for r in sub),
        'control_reviewed':sum(r['control_review'] is not None for r in sub)}
table('bounds_rows.tex',[[k,r['n'],f"{r['mae']:.3f}",*[f"{r['components'][c]:.3f}" for c in ['TR','CC','LR','GRA']],f"{r['all_within']}/6"] for k,r in bounds_metrics.items()])

run_status={}
for label,path in [('batch_v2_2','experiments/generation_batch_v2/runs/run_v2_2/run_manifest.json'),('error_profile','experiments/error_profile_pilot/v1/runs/run_01/run_manifest.json')]:
    d=data(path,'Generation completed; review status is separate')
    run_status[label]={'status':d['status'],'candidate_count':d['candidate_count']}
error_scores=data('thesis/sources/error_profile_review_snapshot_20261016/examiner_scores.json','Frozen partial error-profile scores; original path in snapshot manifest')
error_language=data('thesis/sources/error_profile_review_snapshot_20261016/language_review.json','Frozen partial error-profile language review; original path in snapshot manifest')
snapshot=data('thesis/sources/error_profile_review_snapshot_20261016/manifest.json','Capture time and original locations of the mutable review files')
assert all(hashlib.sha256((ROOT/r['snapshot']).read_bytes()).hexdigest()==r['sha256'] for r in snapshot['files'])
run_status['error_profile']['scored']=sum(all(v is not None for v in r['scores'].values()) for r in error_scores['items'])
run_status['error_profile']['language_reviewed']=sum(r['reviewed'] for r in error_language['items'])
run_status['error_profile']['review_snapshot_at_utc']=snapshot['captured_at_utc']
run_status['error_profile']['partial_scores']=[{'review_id':r['review_id'],'scores':r['scores'],'mean_raw':mean(r['scores'].values()),'derived':half(mean(r['scores'].values())),'naturalness':r['naturalness']} for r in error_scores['items'] if all(v is not None for v in r['scores'].values())]
run_status['error_profile']['language_error_counts']={r['review_id']:len(r['observed_errors']) for r in error_language['items'] if r['reviewed']}

criteria = ('TR', 'CC', 'LR', 'GRA')
history = {}
for name, path, n in [
    ('TN08', 'error_profile_pilot/v1/comparison_run_01/comparison.json', 12),
    ('TN09', 'prompt_refinement_pilot/v1/comparison_run_01/comparison.json', 24),
]:
    comparison = data(f'experiments/{path}', f'{name} complete examiner comparison')
    assert len(comparison['items']) == n
    assert comparison['status'] == 'complete_scores'
    history[name] = comparison['metrics_by_condition']

tn10 = data('experiments/score_overshoot_diagnostic/v1/comparison_run_01/metrics.json', 'TN10 examiner comparisons to stored and fresh source scores')
assert len(tn10['per_essay']) == 24
table('tn10_rows.tex', [
    [condition, group['n'], three_decimals(group['stored_reference']['component_mae']),
     three_decimals(group['fresh_reference']['component_mae']),
     f"{group['observed_mean']['GRA']:.3f}",
     f"{100 * group['language']['complex_accuracy']:.1f}%"]
    for condition, group in tn10['arms'].items()
])

tn11 = data('experiments/profile_realisation_followup/v1/review_run_01/round_abc_comparison_metrics.json', 'TN11 examiner scores, naturalness and fidelity')
tn11_groups = tn11['round_a_b']['groups']
tn11_controls = tn11['round_c']['groups']
assert sum(group['n'] for group in tn11_groups.values()) == 48
table('tn11_rows.tex', [
    [condition, group['n'], three_decimals(group['stored_component_mae']),
     three_decimals(group['fresh_component_mae']),
     '/'.join(str(group['naturalness'].get(label, 0)) for label in ('Natural', 'Fairly natural', 'Slightly forced')),
     f"{tn11_controls[condition]['features']['GRA2'].get('M', 0)}/12",
     f"{tn11_controls[condition]['features']['GRA3'].get('M', 0)}/12",
     f"{tn11_controls[condition]['features']['LR4'].get('M', 0)}/12"]
    for condition, group in tn11_groups.items()
])

offset_rows = []
for name, experiment, count in [('TN12', 'band_offset_pilot', 12), ('TN13', 'controlled_band_offset_pilot', 36)]:
    comparison = data(f'experiments/{experiment}/v1/comparison_run_01/comparison_metrics.json', f'{name} offset comparison against the desired band')
    assert len(comparison['rows']) == count
    history[name] = comparison['arms']
    for condition, group in comparison['arms'].items():
        sub = [row for row in comparison['rows'] if row['condition'] == condition]
        gaps = [abs(mean(row['component_scores'].values()) - row['desired_overall_band']) for row in sub]
        assert len(sub) == group['n'] and abs(mean(gaps) - group['raw_mean_mae_to_desired']) < 1e-12
        offset_rows.append([
            name, {'PROFILE_ONLY': 'Profile only', 'DIRECT': 'Direct', 'OFFSET_MINUS_05': 'Offset'}[condition],
            len(sub), three_decimals(mean(gaps)), sum(gap <= 0.5 for gap in gaps),
            f"{group['naturalness'].get('Natural', 0)}/{group['naturalness'].get('Fairly natural', 0)}",
        ])
table('offset_rows.tex', offset_rows)

tn14 = data('experiments/score_spectrum_qualification/v1/medium_analysis_run_01/metrics.json', 'TN14 target-stratified generation and scoring agreement')
paired = tn14['paired_records_PRIVATE']
assert len(paired) == tn14['examiner_n'] == 66
assert sum(row['expansion_weight'] for row in paired) == tn14['model_n'] == 150
table('tn14_target_rows.tex', [
    ['Descriptor' if row['branch'] == 'DESCRIPTOR_DERIVED' else 'Profile only',
     f"{row['target']:g}", f"{row['examiner_n']}/{row['pool_n']}", f"{row['examiner_mean']:.3f}",
     f"{row['examiner_raw_mean_target_mae']:.3f}", f"{row['teacher_mean_in_audit']:.3f}"]
    for row in tn14['target_strata']
])
upper = [row for row in paired if row['target_stratum'] in (8, 9)]
assert len(upper) == 12 and all(all(score == 9 for score in row['examiner'].values()) for row in upper)

# Squared distances on a common half-band grid give the quadratic weights.
# Their common normalising factor cancels from the observed/expected ratio.
qwk = {}
for criterion in criteria:
    examiner_marginal = Counter()
    model_marginal = Counter()
    observed = 0.0
    for row in paired:
        w = row['expansion_weight']
        human, model = row['examiner'][criterion], row['teacher'][criterion]
        examiner_marginal[human] += w
        model_marginal[model] += w
        observed += w * (human - model) ** 2
    expected = sum(a * b * (human - model) ** 2
                   for human, a in examiner_marginal.items() for model, b in model_marginal.items()) / tn14['model_n']
    qwk[criterion] = 1 - observed / expected
agreement = tn14['pool_weighted_agreement']
table('tn14_agreement_rows.tex', [
    [criterion, f"{agreement['criteria'][criterion]['mae']:.3f}",
     f"{agreement['criteria'][criterion]['bias_model_minus_examiner']:+.3f}",
     f"{100 * agreement['criteria'][criterion]['within_half_fraction']:.1f}%", f'{qwk[criterion]:.3f}']
    for criterion in criteria
])

for path,role in [
('docs/research/14_PILOT_01_CONSOLIDATED_REPORT.md','Pilot 01 registered and post-review results'),
('data/ielts_writing_seed/corpus/frozen/v3/AMENDMENT.md','Current exact-label amendment'),
('experiments/fresh_prompt_pilot/v1/batch_config.json','Concrete target-card configuration'),
('experiments/fresh_prompt_pilot/v1/examiner_review_run_01/review_provenance.json','Examiner-record provenance'),
('experiments/reference_example_pilot/v1/review_run_01/human_review.md','Qualitative reference-example review'),
('docs/research/17_PROGRESS_REPORT_AFTER_BAND_ANNOTATION_VI.md','Historical A/B/C design dated 9 October'),
('experiments/generation_batch_v2/examiner_review_v1/examiner_scores.csv','First external-prompt batch scores'),
('experiments/generation_batch_v2/examiner_review_v2_1/examiner_scores.csv','Revised batch scores'),
('experiments/reference_example_pilot/v1/examiner_review_run_01/comparison_metrics.json','Reference-example pilot comparison'),
('experiments/reference_example_pilot/v1/method_decision.md','Decision not to use reference essays by default'),
('experiments/scorer_calibration/hj_v1/comparison_run_01/claude_vs_examiner.json','Active H/J comparison against original examiner scores'),
('experiments/scorer_calibration/hj_v1/reference_selection.json','Original examiner ratings selected for the H/J reference'),
('experiments/score_overshoot_diagnostic/v1/comparison_run_01/interpretation_EN.md','TN10 source rereads, review conditions and limitations'),
('experiments/profile_realisation_followup/v1/review_run_01/TN11_Results_ABC_EN.md','TN11 interpretation and assessor provenance'),
('experiments/band_offset_pilot/v1/comparison_run_01/TN12_Results_EN.md','TN12 within-pilot interpretation and assessor provenance'),
('experiments/controlled_band_offset_pilot/v1/comparison_run_01/TN13_Results_EN.md','TN13 within-pilot interpretation and assessor provenance'),
('experiments/score_spectrum_qualification/v1/medium_analysis_run_01/TN14_Examiner_and_Claude_Analysis_EN.md','TN14 stratified audit, review limits and scoring disagreements'),
('experiments/score_spectrum_qualification/v1/profile_diagnostic_01/TN14_Profile_Audit_EN.md','TN14 profile-specific discrepancies and confounds'),
('experiments/upper_band_generator_comparison/v1/DESIGN_EN.md','Original upper-band design before the expanded comparison'),
('experiments/upper_band_generator_comparison/v1/PROMPTS_EN.md','Proposed shared band-8/9 prompt and worked example'),
('experiments/student_training/smoke_test_v1/README_EN.md','Prepared student smoke-test protocol; no execution claim'),
('cambridge_ielts/data/corpus/v1/prompts_and_sample_answers.csv','Cambridge prompt, essay and score inventory; not a locked test split'),
('Huong-dan-viet-thesis/HD viet Thesis','Supplied thesis writing guide; formatting and scientific writing requirements'),
('thesis/sources/hust_thesis_format_2023.pdf','Official HUST formatting reference')]: track(path,role)

student_root = 'experiments/student_training/'
arms = {}
for name, release in [('A', 'modernbert_kaggle_v3'), ('B', 'synthetic_matched_v1'), ('C', 'synthetic_release_v2')]:
    prefix = student_root + release + '/'
    arm = jsonlines(prefix + 'train.jsonl', 'Frozen training arm ' + name)
    manifest = data(prefix + 'manifest.json', 'Training arm manifest ' + name)
    assert hashlib.sha256((ROOT / (prefix + 'train.jsonl')).read_bytes()).hexdigest() == manifest['files']['train.jsonl']
    arms[name] = arm
dev = jsonlines(student_root + 'modernbert_kaggle_v3/dev.jsonl', 'Common development reference')
test = data(student_root + 'cambridge_test_v1/manifest.json', 'Locked Cambridge eligibility and band counts')
assert [len(v) for v in arms.values()] == [541, 541, 1245] and len(dev) == 88 and test['count'] == 52
assert Counter(r['overall'] for r in arms['A']) == Counter(r['overall'] for r in arms['B'])
assert {r['id'] for r in arms['B']} <= {r['id'] for r in arms['C']}
sources_full = Counter(r['numerical_label_source'] for r in arms['C'])
assert sources_full == {'examiner': 468, 'gemini_provisional': 777}
constant = {k: median(r['overall'] for r in arm) for k, arm in arms.items()}
assert set(constant.values()) == {6.5}
baseline = mean(abs(r['overall'] - 6.5) for r in dev)
assert abs(baseline - 0.8295454545454546) < 1e-9
for path, role in [
    ('experiments/upper_band_generator_comparison/v1/examiner_review/ROUND_AB_MODEL_FINDINGS_PRIVATE_EN.md', 'Examiner generator comparison'),
    ('experiments/upper_band_generator_comparison/v1/scorer_comparison/v1/comparison_PRIVATE/INTERPRETATION_EN.md', 'Three-grader comparison on the same 72 examiner references'),
    ('experiments/generator_routing_pilot/v1/runs/run_01/analysis_descriptive_20261120/REPORT_EN.md', 'Matched low-band generator routing pilot'),
    ('experiments/low_band_prompt_polish/v1/runs/run_01/examiner_review_20261121/metrics_PRIVATE.json', 'Examiner-rated low-band prompt trial'),
    ('experiments/scorer_validation/claude_gemini_existing24/v1/claude_gui/review_20261123/REPORT_EN.md', 'Paired scoring conditions and observed calibration'),
    ('docs/research/24_MASS_LABELING_AND_STUDENT_COMPARISON_EN.md', 'Mass adjudication and updated student design'),
    ('notebooks/student_training/modernbert_locked_arms_colab.ipynb', 'ModernBERT training settings'),
    ('notebooks/student_training/gliclass_locked_arms_colab.ipynb', 'GLiClass training settings')]:
    track(path, role)

student_eval = student_root + 'locked_student_evaluation_v1/'
direct = data(student_eval + 'metrics.json', 'Six development-selected checkpoints, metrics and paired intervals')
paired_path = student_eval + 'paired_predictions_PRIVATE.jsonl'
paired = jsonlines(paired_path, 'Common question IDs, references and continuous direct estimates')
assert sources[-1]['sha256'] == direct['paired_predictions_sha256']
gold = jsonlines(student_root + 'cambridge_test_v1/overall_labels_PRIVATE.jsonl', 'Frozen Cambridge score key')
assert sources[-1]['sha256'] == direct['design']['test_sha256']
test_rows = [r for r in paired if r['split'] == 'cambridge']
dev_rows = [r for r in paired if r['split'] == 'dev']
assert len(test_rows) == len({r['question_group'] for r in test_rows}) == 52
assert {r['id']: r['reference'] for r in test_rows} == {r['id']: r['overall'] for r in gold}
assert len(dev_rows) == len(dev) and {r['id']: r['reference'] for r in dev_rows} == {r['id']: r['overall'] for r in dev}
names = {'modernbert': 'ModernBERT', 'gliclass': 'GLiClass'}
direct_table = []
contrasts_table = []
for student, title in names.items():
    for arm in arms:
        run = f'{student}_{arm}'
        development = direct['dev']['scores'][run]
        scored = direct['cambridge']['scores'][run]
        config = direct['provenance'][run]['config']
        assert config['seed'] == 42 and config['epochs'] == 3 and config['batch_size'] * config['accumulation'] == 16
        assert abs(development['mae'] - mean(abs(r['predictions'][run] - r['reference']) for r in dev_rows)) < 1e-8
        curve = direct['epoch_dev_mae'][run]
        epoch = curve.index(min(curve)) + 1
        assert direct['provenance'][run]['best']['checkpoint'] == f'epoch_{epoch:03d}'
        errors = [r['predictions'][run] - r['reference'] for r in test_rows]
        within = sum(abs(half(r['predictions'][run]) - r['reference']) <= 0.5 for r in test_rows)
        assert abs(scored['mae'] - mean(map(abs, errors))) < 1e-8 and abs(scored['bias'] - mean(errors)) < 1e-8
        assert within == round(scored['within_half_band'] * len(errors))
        direct_table.append([title, arm, epoch, three_decimals(development['mae']), three_decimals(scored['mae']),
                             f"{scored['bias']:+.3f}", three_decimals(scored['qwk']), f"{within}/52"])
for a, b in [('B', 'A'), ('C', 'B'), ('C', 'A')]:
    row = [f'{a} minus {b}']
    for student in names:
        first, second = f'{student}_{a}', f'{student}_{b}'
        contrast = direct['cambridge']['contrasts'][f'{first} minus {second}']
        delta = direct['cambridge']['scores'][first]['mae'] - direct['cambridge']['scores'][second]['mae']
        assert abs(delta - contrast['delta_mae']) < 1e-8
        lo, hi = contrast['ci95']
        row.append(f'${delta:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]')
    contrasts_table.append(row)
table('student_direct_rows.tex', direct_table)
table('student_contrast_rows.tex', contrasts_table)
d1_dir = student_root + 'd1_locked_evaluation_v1/'
d1_eval = data(d1_dir + 'metrics.json', 'D1-2B verified development, Cambridge and paired contrasts')
assert d1_eval['reference_sha256'] == direct['design']['test_sha256']
track(d1_dir + 'evaluate.py', 'Offline evaluation of the three D1-2B runs')
d1_sources = data(d1_dir + 'run_sources.json', 'Source links for full D1-2B Colab runs')
for source in d1_sources['files']:
    track(d1_dir + 'runs/' + source['path'], 'D1-2B full run evidence')
d1_rows = []
for arm in arms:
    stats = d1_eval['cambridge'][arm]
    records = {r['id']: r for r in map(json.loads, (ROOT / d1_dir / 'runs' / arm /
               'cambridge_predictions.jsonl').read_text().splitlines())}
    assert records.keys() == {r['id'] for r in gold} and len(records) == 52
    assert abs(mean(abs(records[r['id']]['predicted'] - r['overall']) for r in gold) - stats['mae']) < 1e-8
    selected = d1_eval['epoch_selection'][arm]['selected']
    dev_file = ROOT / d1_dir / 'runs' / arm / f'epoch_{selected:03d}' / 'dev_predictions.jsonl'
    dev_d1 = {r['id']: r for r in map(json.loads, dev_file.read_text().splitlines())}
    assert dev_d1.keys() == {r['id'] for r in dev_rows}
    for split_rows, estimates in [(dev_rows, dev_d1), (test_rows, records)]:
        for row in split_rows:
            row['predictions']['d1_' + arm] = estimates[row['id']]['predicted']
    d1_rows.append([arm, f'{len(arms[arm]):,}', d1_eval['epoch_selection'][arm]['selected'],
                    three_decimals(d1_eval['dev'][arm]['mae']), three_decimals(stats['mae']),
                    f"{stats['bias']:+.3f}", three_decimals(stats['qwk']), f"{stats['within_half']}/52"])
table('d1_direct_rows.tex', d1_rows)
for filename, role in [
    ('modernbert_trait_overall_bc_colab.ipynb', 'Prepared four-criterion ModernBERT B/C protocol'),
    ('gliclass_trait_overall_bc_colab.ipynb', 'Prepared four-criterion GLiClass B/C protocol'),
    ('qwen35_4b_locked_arms_colab.ipynb', 'Completed Qwen language-model training protocol'),
    ('d1_2b_locked_arms_t4_colab.ipynb', 'Completed D1-2B decision-model training protocol')]:
    track('notebooks/student_training/' + filename, role)
track('scripts/student_training/train_trait_overall.py', 'Criterion targets, losses and overall readout')
track('scripts/student_training/compare_trait_overall.py', 'Paired follow-up evaluation specification')

from student_diagnostics import run_diagnostics
followup = run_diagnostics(ROOT, arms, dev_rows, test_rows, corpus, track, table)

from review3_diagnostics import run as review3_checks
followup['third_review'] = review3_checks(ROOT, arms, corpus, test_rows, tn14["paired_records_PRIVATE"], table, track)

# Keep the original three-model rank diagnostics frozen. Join Qwen for the four-model MAE analysis.
qwen_dir = student_root + 'qwen35_locked_evaluation_v1/'
qwen_eval = data(qwen_dir + 'metrics.json', 'Verified Qwen H200 evaluation and paired contrasts')
assert qwen_eval['test_sha256'] == direct['design']['test_sha256']
track(qwen_dir + 'evaluate.py', 'Offline Qwen probability, checkpoint and split verification')
qwen_rows = []
for arm, record in qwen_eval['scores'].items():
    estimates = jsonlines(qwen_dir + 'runs/' + arm + '/cambridge_predictions.jsonl', 'Blind Qwen Cambridge predictions')
    by_id = {r['id']: r['predicted'] for r in estimates}
    assert len(estimates) == len(by_id) == 52 and by_id.keys() == {r['id'] for r in test_rows}
    for r in test_rows:
        r['predictions']['qwen_' + arm] = by_id[r['id']]
    stats = record['cambridge']
    assert abs(mean(abs(by_id[r['id']] - r['reference']) for r in test_rows) - stats['mae']) < 1e-8
    epoch = record['selected_epoch']
    qwen_rows.append([arm, f"{record['train_n']:,}", epoch, three_decimals(record['dev_by_epoch'][epoch-1]['mae']),
                      three_decimals(stats['mae']), f"{stats['bias']:+.3f}", three_decimals(stats['qwk']),
                      f"{stats['within_half']}/52"])
table('qwen_direct_rows.tex', qwen_rows)
bc_rows = []
for model, name in [('modernbert','ModernBERT'),('gliclass','GLiClass'),('d1','D1-2B'),('qwen','Qwen3.5-4B')]:
    values = [name]
    for lo, hi, count in [(4,6,25),(6.5,8,27)]:
        group = [r for r in test_rows if lo <= r['reference'] <= hi]
        assert len(group) == count
        maes = [mean(abs(r['predictions'][model+'_'+a] - r['reference']) for r in group) for a in 'BC']
        values.append(r'$\to$'.join(f'{m:.3f}' for m in maes))
    lower = sum(r['predictions'][model+'_C'] < r['predictions'][model+'_B'] for r in test_rows)
    bc_rows.append(values + [f'{lower}/52'])
table('bc_cambridge_strata_rows.tex', bc_rows)

result={'review_diagnostics': followup, 'snapshot_date_local':'2026-11-26', 'student_comparison': {'arm_sizes': {k: len(v) for k, v in arms.items()}, 'development': len(dev), 'test': test['count'], 'synthetic_label_sources': dict(sources_full), 'baseline_dev_mae': baseline, 'completed_direct_runs': len(direct_table) + len(d1_rows) + len(qwen_rows), 'qwen_cambridge_mae': {k:v['cambridge']['mae'] for k,v in qwen_eval['scores'].items()}, 'd1_cambridge_mae': {k: v['mae'] for k, v in d1_eval['cambridge'].items()}, 'baseline_cambridge_mae': direct['cambridge']['baseline']['mae'], 'criterion_followup_status': 'Prepared; four full runs pending'},'timezone':'Asia/Ho_Chi_Minh',
    'corpus':corpus_summary,'feature_review':feature_summary,'feature_metrics':feature_metrics,
    'notes':note_summary,'profiles':profile_manifest['metrics'],'pilot_one':pilot_one,'fresh_groups':fresh_groups,
    'fresh_labeler_comparison':labeler,'bounds':bounds_metrics,'run_status':run_status,
    'later_pilots': {**history, 'TN10': tn10['arms'], 'TN11': tn11_groups,
                     'TN14': {'model_n': tn14['model_n'], 'examiner_n': tn14['examiner_n'],
                              'weighted_agreement': agreement, 'criterion_weighted_qwk': qwk}},
    'discrepancies':['Corpus v3 has 288 exact labels; metadata v4 retains 50 historical interval label_type values.',
        'The corpus v3 QC prose is inherited from an older version; current CSV and amendment govern counts.',
        'The October error-profile snapshot contains two reviews; the later completed TN08 comparison covers all 12 essays.',
        'The fresh-pilot scoring README says not run; ten provisional score records are present.',
        'The 7 October research-plan summary describes augmentation; the 9 October decision uses three separate training sources A/B/C.'],
    'sources':sources}
(OUT/'evidence_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
with (OUT/'source_ledger.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['path','role','sha256']);w.writeheader();w.writerows(sources)
with (OUT/'feature_revision_plot.dat').open('w') as f:
    f.write('feature revision\n')
    for r in feature_metrics:f.write(f"{r['feature']} {100*r['revise']/r['n']:.6f}\n")
print(json.dumps({k:v for k,v in result.items() if k not in ['sources','feature_metrics']},ensure_ascii=False,indent=2))
