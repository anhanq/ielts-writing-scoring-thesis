"""Descriptive follow-ups to the locked training evaluation, using only local records."""
from ast import literal_eval
from collections import Counter, defaultdict
from itertools import combinations
from csv import DictReader
from hashlib import sha256
import json
import re
from statistics import mean, median
from math import sqrt


def ranks(values):
    counts = Counter(values)
    lookup, offset = {}, 0
    for value, n in sorted(counts.items()):
        lookup[value] = offset + (n + 1) / 2
        offset += n
    return [lookup[v] for v in values]


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    mx, my = mean(a), mean(b)
    return sum((u-mx)*(v-my) for u, v in zip(a, b)) / sqrt(sum((u-mx)**2 for u in a)*sum((v-my)**2 for v in b))


def run_diagnostics(root, arms, dev_rows, test_rows, seed_rows, track, table):
    counts = {}
    for receipt, role in [
        ('experiments/mass_generation/v3/batch_005/mass/recipe_selection_PRIVATE.json', 'Batch 005 selected low-band prompts'),
        ('experiments/scorer_validation/claude_gemini_existing24/v1/claude_gui/review_20261123/REPORT_EN.md', 'Claude and Gemini configuration, calibration and referral'),
        ('experiments/scorer_validation/claude_gemini_existing24/v1/examiner_reread/CV012_PRIVATE.json', 'Blind same-rater reread'),
        ('experiments/mass_generation/scoring_claude_gemini/examiner_review_001_to_006_20261125/examiner_return_PRIVATE.json', 'Rater procedure in final production review'),
        ('experiments/score_spectrum_qualification/v1/review_run_01/TN14_Examiner_Review_Receipt_EN.md', 'TN14 blind rater receipt'),
        ('scripts/student_training/train_modernbert_overall.py','Training loss, optimisation and target transform'),
        ('scripts/student_training/colab_students.py','GLiClass training loss and inference')]:
        track(receipt, role)
    cal = []
    for model, title in [('modernbert','ModernBERT'), ('gliclass','GLiClass'), ('d1','D1-2B')]:
        for arm in 'ABC':
            key = f'{model}_{arm}'
            bias = mean(r['predictions'][key]-r['reference'] for r in dev_rows)
            y = [r['reference'] for r in test_rows]
            pred = [r['predictions'][key] for r in test_rows]
            rho = spearman(pred, y)
            errs = [p-v for p,v in zip(pred,y)]
            cal.append((title, arm, f'{bias:+.3f}', f'{rho:.3f}', f'{mean(map(abs,errs)):.3f}', f'{mean(abs(e-bias) for e in errs):.3f}'))
    table('calibration_rows.tex', cal)
    floor_counts = {}
    for arm in 'BC':
        original = Counter(r['overall'] for r in arms[arm])
        assert all(r['overall'] == int(r['mean_raw'] * 2 + .5) / 2 for r in arms[arm])
        ties = [r for r in arms[arm] if r['mean_raw'] % .5 == .25]
        new = original.copy()
        for r in ties:
            new[r['overall']] -= 1
            new[r['overall']-.5] += 1
        floor_counts[arm] = {'ties':len(ties), 'half_up': dict(original), 'half_down':dict(new)}
    counts['rounding'] = floor_counts
    hist = []
    for i in range(4,19):
        b = i/2
        hist.append([f'{b:.1f}', *(floor_counts[a][rule].get(b,0) for a in 'BC' for rule in ['half_up','half_down'])])
    table('rounding_rows.tex',hist)

    # Use common achieved bands in the two equal-size arms. Heuristics are applied identically.
    def measures(text):
        words = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", text.lower())
        spans = [s for s in re.split(r'[.!?]+', text) if re.search(r'[A-Za-z]',s)]
        triples = list(zip(words,words[1:],words[2:]))
        return len(words), len(words)/max(1,len(spans)), 100*(len(triples)-len(set(triples)))/max(1,len(triples))
    styles, overlap = [], []
    def lexical_pattern(row):
        words = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", row['essay'].lower())
        trigrams = frozenset(zip(words, words[1:], words[2:]))
        marker = re.search(r'\b(?:can|could|must|should|would|may|might|will)\s+(?:not\s+)?(?:making|getting|going|borrowing|earning|spending|checking|choosing)\b', row['essay'], re.I)
        question = ' '.join(row['prompt'].casefold().split())
        return question, trigrams, bool(marker)

    for lo,hi in [(3,5.5),(6,6.5),(7,7.5),(8,9)]:
        for source,rows in [('Kaggle A',arms['A']),('Synthetic B',arms['B']),('Seed learners',[{'overall':float(r['band_exact']), 'essay':r['essay'], 'prompt':r['prompt']} for r in seed_rows if r['authorship_type']=='learner_essay' and r['band_exact']])]:
            sample = [measures(r['essay']) for r in rows if lo<=r['overall']<=hi]
            patterns = [lexical_pattern(r) for r in rows if lo <= r['overall'] <= hi]
            jaccard = [100 * len(a & b) / len(a | b) for (qa,a,_), (qb,b,_) in combinations(patterns,2) if qa != qb and (a or b)]
            overlap.append([f'{lo:.1f}--{hi:.1f}', source, len(patterns), len(jaccard), f'{mean(jaccard):.3f}' if jaccard else '---', sum(x[2] for x in patterns)])
            if sample:styles.append([f'{lo:.1f}--{hi:.1f}',source,len(sample),*(f'{median(v):.1f}' for v in zip(*sample))])
    table('style_rows.tex',styles)
    table('overlap_rows.tex',overlap)
    # Feature tuples are the only predictors; each test prompt is held out for all traits.
    path=track('experiments/profile_library/v1/criterion_profile_records.csv','Reviewed rubric feature tuples and original criterion labels for prompt-held-out diagnostic')
    with path.open() as f: records=list(DictReader(f))
    assert len(records)==1043 and all(r['canonical_prompt_id'] for r in records)
    trait_rows=[]
    for name,short in [('task_response','TR'),('coherence_cohesion','CC'),('lexical_resource','LR'),('grammatical_range_accuracy','GRA')]:
        pts=[(r['canonical_prompt_id'],literal_eval(r['profile_tuple']),float(r['criterion_band'])) for r in records if r['criterion']==name]
        errors=[];base_errors=[]
        for group in sorted({g for g,_,_ in pts}):
            fit=[(v,y) for g,v,y in pts if g!=group]
            base=median(y for _,y in fit)
            for g,features,y in pts:
                if g!=group: continue
                distances=[sum(a!=b for a,b in zip(features,v,strict=True)) for v,_ in fit]
                closest=min(distances)
                guess=mean(target for (_,target),d in zip(fit,distances) if d==closest)
                errors.append(abs(guess-y));base_errors.append(abs(base-y))
        trait_rows.append((short,len(pts),len({g for g,_,_ in pts}),f'{mean(base_errors):.3f}',f'{mean(errors):.3f}'))
    assert sum(r[1] for r in trait_rows)==1043
    table('feature_prediction_rows.tex',trait_rows)

    audit_file = track('experiments/student_training/synthetic_release_v2/candidate_audit_PRIVATE.jsonl','Mass retention and final leakage screen')
    audit={r['id']:r for r in map(json.loads,audit_file.open()) if r['cohort']!='historical'}
    released={r['id']:r for r in arms['C'] if r['cohort']!='historical'}
    base='experiments/mass_generation/'
    mass_rows, totals, recipes, recipe_by_batch, targets, received, inputs, pairs=[],Counter(),Counter(),{},Counter(),Counter(),{},defaultdict(dict)
    for batch in range(1,8):
        cohort=f'batch_{batch:03d}'
        folder=base+('v2/' if batch==1 else 'v3/')+cohort+('/waves/wave_001' if batch==7 else '')
        plan=json.loads(track(folder+'/plan_PRIVATE.json','Generation request plan, '+cohort).read_text())
        jobs={j['review_id']:j for j in plan['jobs']}
        paths=[p for p in (root/folder).rglob('results/N*.json') if 'generation' in p.relative_to(root/folder).parts and 'revisions' not in p.relative_to(root/folder).parts]
        assert len(paths)==len(jobs) and {p.stem for p in paths}==jobs.keys()
        c=Counter(); methods=Counter()
        for p in sorted(paths):
            rid=p.stem;j=jobs[rid];o=json.loads(p.read_text())
            assert o['status']=='completed' and o['essay'].strip()
            track(str(p.relative_to(root)), 'Completed generation outcome, ' + rid)
            series=sorted((p.parent.parent/'attempts').glob(rid+'_*.request.json'))
            requests=[json.loads(track(str(a.relative_to(root)), 'Executed generation request, ' + rid).read_text()) for a in series]
            assert requests and all(req==requests[0] for req in requests)
            c['saved_requests'] += len(requests)
            request=requests[0]
            method=j['prompt_family'] if batch==1 else j['recipe']
            if request!=j['request']:
                assert batch==5 and request==plan['mass_mixed_alternatives'][rid]
                method='MIXED_INTEGER_ANCHORS'
            method={'direct_band':'BAND_ONLY','revised_upper_8':'UPPER_REVISED','descriptor_midpoint_3.5':'DESCRIPTOR_MIDPOINT'}.get(method,method)
            target=float(j.get('target',j.get('target_band')))
            inputs[rid]=sha256(series[0].read_bytes()).hexdigest()
            targets[target]+=1;c['generated']+=1
            if rid in audit:c['eligible']+=1
            if rid in released:
                row=released[rid]
                assert row['cohort']==cohort and row['generator_models']==[o['model']]
                assert ' '.join(o['essay'].split())==' '.join(row['essay'].split())
                c[o['model']]+=1;c['kept']+=1
                methods[method]+=1;recipes[method]+=1;received[target]+=1
                if batch==1:pairs[j['pair_id']][j['arm']]=(target,j['question_id'],row['mean_raw'],method)
        recipe_by_batch[cohort]=dict(methods)
        totals.update(c)
        mass_rows.append([f'{batch:03d}',c['generated'],c['eligible'],c['kept'],c['gpt-6.1-sol'],c['qwen3.8-max-0902'],c['generated']-c['kept']])
    assert (totals['generated'],totals['eligible'],totals['kept'])==(915,890,880)
    assert totals['kept']==totals['gpt-6.1-sol']+totals['qwen3.8-max-0902']
    mass_rows.append(['Total',915,890,880,totals['gpt-6.1-sol'],totals['qwen3.8-max-0902'],35])
    table('mass_batch_rows.tex',mass_rows)
    table('mass_recipe_rows.tex',[[k[-3:],*(v.get(i,0) for i in ['BAND_ONLY','PROFILE_ONLY','DESCRIPTOR_ONLY','DESCRIPTOR_MIDPOINT','MIXED_INTEGER_ANCHORS','UPPER_REVISED'])] for k,v in recipe_by_batch.items()]+[['Total',*(recipes[i] for i in ['BAND_ONLY','PROFILE_ONLY','DESCRIPTOR_ONLY','DESCRIPTOR_MIDPOINT','MIXED_INTEGER_ANCHORS','UPPER_REVISED'])]])
    achieved=Counter(r['overall'] for r in released.values())
    table('mass_band_rows.tex',[[f'{i/2:.1f}',targets[i/2],received[i/2],achieved[i/2]] for i in range(4,19)])
    assert len(pairs)==40 and all(p['B'][:2]==p['C'][:2] and p['B'][3]=='BAND_ONLY' for p in pairs.values())
    compares=[]
    for title,sub in [('All pairs',list(pairs.values())),('Profile-only pairs',[p for p in pairs.values() if p['C'][3]=='PROFILE_ONLY'])]:
        ea=[abs(p['B'][2]-p['B'][0]) for p in sub];eb=[abs(p['C'][2]-p['C'][0]) for p in sub]
        compares.append([title,len(sub),f'{mean(ea):.4f}',f'{mean(eb):.4f}',sum(b<a for a,b in zip(ea,eb)),sum(b==a for a,b in zip(ea,eb)),sum(b>a for a,b in zip(ea,eb))])
    table('mass_pairs_rows.tex',compares)
    assert Counter(r['decision'] for r in audit.values()) == {'train': 880, 'same_family_held_out_question': 10}
    assert totals['saved_requests'] == 915
    counts.update(saved_generation_requests=totals['saved_requests'], generated=915, eligible=890, retained=880, retained_recipes=dict(recipes), executed_request_ensemble_sha256=sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest())
    return counts
