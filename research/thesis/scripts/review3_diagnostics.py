"""Post-hoc analyses of frozen predictions and data. Requires NumPy; no external services."""
from ast import literal_eval
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import re

import numpy as np


def ridge_predict(x, y, test):
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y-y.mean()))
    return (test-center)/scale @ beta + y.mean()


def rank_matrix(x):
    """Average ranks at ties, including repeated indices in a bootstrap sample."""
    return ((x[..., None, :] < x[..., :, None]).sum(-1)
            + 0.5*(x[..., None, :] == x[..., :, None]).sum(-1) + 0.5)


def correlation(a, b):
    x = a - a.mean(axis=-1, keepdims=True)
    y = b - b.mean(axis=-1, keepdims=True)
    return (x*y).sum(-1) / np.sqrt((x*x).sum(-1)*(y*y).sum(-1))


def bounds(x):
    return tuple(float(i) for i in np.quantile(x, [.025, .975]))


def interval(x):
    return '[%+.3f, %+.3f]' % bounds(x)


def group_difference_ci(groups, differences, rng):
    keys, idx = np.unique(groups, return_inverse=True)
    sums = np.bincount(idx, weights=differences)
    sizes = np.bincount(idx)
    draws = rng.integers(0,len(keys),(5000,len(keys)))
    return interval(sums[draws].sum(1)/sizes[draws].sum(1))


def feature_checks(records, rng, table):
    out=[]
    for key, code in [('task_response','TR'),('coherence_cohesion','CC'),('lexical_resource','LR'),('grammatical_range_accuracy','GRA')]:
        r=[a for a in records if a['criterion']==key]
        x=np.array([literal_eval(a['profile_tuple']) for a in r])
        y=np.array([float(a['criterion_band']) for a in r])
        src=np.array([a['source_code'] for a in r])
        group=np.array([a['canonical_prompt_id'] for a in r])
        pred=np.zeros_like(y); base=np.zeros_like(y)
        for g in np.unique(group):
            test=group==g
            pred[test]=ridge_predict(x[~test],y[~test],x[test])
            for s in np.unique(src[test]):
                train=(~test)&(src==s)
                base[test&(src==s)]=np.median(y[train]) if train.any() else np.median(y[~test])
        err=np.abs(pred-y); ref=np.abs(base-y)
        out.append([code,len(y),f'{ref.mean():.3f}',f'{err.mean():.3f}',f'{100*(1-err.mean()/ref.mean()):.1f}',f'{correlation(rank_matrix(y),rank_matrix(pred)):.3f}',group_difference_ci(group,err-ref,rng)])
    table('ordered_feature_rows.tex',out)


def rank_checks(test, rng, table):
    y=np.array([r['reference'] for r in test])
    draws=rng.integers(0,len(y),(5000,len(y)))
    out=[]
    for label,model in [('ModernBERT','modernbert'),('GLiClass','gliclass'),('D1-2B','d1')]:
        p=np.array([[r['predictions'][model+'_'+a] for r in test] for a in 'ABC'])
        diffs=[]
        for part in np.array_split(draws,50):
            yr=rank_matrix(y[part])
            res=np.array([correlation(rank_matrix(row[part]),yr) for row in p])
            diffs.append([res[2]-res[1],res[2]-res[0]])
        bc,ac=np.concatenate(diffs,axis=1)
        point=[correlation(rank_matrix(row),rank_matrix(y)) for row in p]
        out.append([label,f'{point[2]-point[1]:+.3f}',interval(bc),f'{point[2]-point[0]:+.3f}',interval(ac)])
    table('rank_difference_rows.tex',out)


def n80(root, arms, rng, table):
    rel={r['id']:r for r in arms['C'] if r['cohort']=='batch_001'}
    jobs=json.loads((root/'experiments/mass_generation/v2/batch_001/plan_PRIVATE.json').read_text())['jobs']
    pairs=defaultdict(dict)
    essay_rows=[]
    for j in jobs:
        r=rel[j['review_id']]
        t=float(j['target_band'])
        error=r['mean_raw']-t
        pairs[j['pair_id']][j['arm']]=(t,j['question_id'],error,r['numerical_label_source'])
        essay_rows.append((j['arm'],r['numerical_label_source'],error))
    out=[]
    for title,lo,hi in [('All',0,9),('2.0--4.5',2,4.5),('5.0--7.5',5,7.5),('8.0--9.0',8,9)]:
        rows=[p for p in pairs.values() if lo<=p['B'][0]<=hi]
        if not rows:continue
        a=np.array([p['B'][2] for p in rows]); b=np.array([p['C'][2] for p in rows])
        g=[p['B'][1] for p in rows]
        out.append([title,len(rows),len(set(g)),f'{a.mean():+.3f}',f'{b.mean():+.3f}',f'{(np.abs(b)-np.abs(a)).mean():+.3f}',group_difference_ci(g,np.abs(b)-np.abs(a),rng)])
    table('n80_band_diagnostic_rows.tex',out)
    labels=[]
    for arm in ['B','C']:
        for source in ['examiner','gemini_provisional']:
            e=np.array([v for a,s,v in essay_rows if a==arm and s==source])
            labels.append(['Band only' if arm=='B' else 'Controlled','Study rater' if source=='examiner' else 'Gemini',len(e),f'{e.mean():+.3f}',f'{np.abs(e).mean():.3f}'])
    table('n80_label_diagnostic_rows.tex',labels)


def audit14(rows, rng, table):
    w=np.array([r['expansion_weight'] for r in rows])
    y=np.array([[r['examiner'][c] for c in ['TR','CC','LR','GRA']] for r in rows])
    p=np.array([[r['teacher'][c] for c in ['TR','CC','LR','GRA']] for r in rows])
    mask=np.array([4<=r['examiner_study_band']<=8 for r in rows])
    rw=np.tile(w,(5000,1))
    strata=defaultdict(list)
    for i,r in enumerate(rows):strata[(r['branch'],r['target_stratum'])].append(i)
    for ids in strata.values():
        n=len(ids); N=rows[ids[0]]['stratum_pool_n']
        if n!=N:
            assert n>1
            mult=rng.multinomial(n,[1/n]*n,len(rw))
            rw[:,ids]*=mult
    def kappa(weight,a,b):
        weight=weight/weight.sum(axis=-1,keepdims=True)
        expected=weight@(a*a+b*b)-2*(weight@a)*(weight@b)
        return 1-(weight@((a-b)**2))/expected
    scores=[]
    for i,c in enumerate(['TR','CC','LR','GRA']):
        a,b=y[:,i],p[:,i]
        scores.append([c,f'{kappa(w,a,b):.3f}',interval(kappa(rw,a,b)),f'{kappa(w[mask],a[mask],b[mask]):.3f}',interval(kappa(rw[:,mask],a[mask],b[mask]))])
    table('tn14_uncertainty_rows.tex',scores)
    loss=np.abs(y-p).mean(1); bias=(p-y).mean(1)
    return dict(neff=float(w.sum()**2/(w@w)),mid_n=int(mask.sum()),mae_ci=bounds(rw@loss/rw.sum(1)),bias_ci=bounds(rw@bias/rw.sum(1)))


ERROR_PATTERNS=[
    r'\b(?:can|could|must|should|would|may|might|will)\s+(?:not\s+)?(?:making|getting|going|borrowing|earning|spending|checking|choosing)\b',
    r'\b(?:informations|advices|equipments|homeworks)\b',
    r"\b(?:he|she|it)\s+(?:do not|don['’]t|have been|are going)\b",
]


def source_check(arms, seeds, table):
    sources=[arms['A'],arms['B'],[{'essay':r['essay'],'overall':float(r['band_exact'])} for r in seeds if r['authorship_type']=='learner_essay' and r['band_exact']]]
    # Merge families connected by identical normalised prompt text across the two sources.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for z,rows in enumerate(sources[:2]):
        for r in rows:
            a=find((z,r['family_id']))
            b=find(' '.join(re.findall(r"\w+",r['prompt'].casefold())))
            parent[a]=b
    def style(s):
        w=re.findall(r"[a-z]+(?:['’][a-z]+)*",s.lower())
        spans=[x for x in re.split(r'[.!?]+',s) if re.search('[A-Za-z]',x)]
        tri=list(zip(w,w[1:],w[2:])); n=max(1,len(w))
        return [n,n/max(1,len(spans)),len(set(w))/n,(len(tri)-len(set(tri)))/max(1,len(tri)),s.count(',')/n]
    out=[]; markers=[]
    for lo,hi in [(3,5.5),(6,6.5),(7,7.5),(8,9)]:
        name=f'{lo:.1f}--{hi:.1f}'
        xx=[];yy=[];group=[]
        for z,rows in enumerate(sources):
            sub=[r for r in rows if lo<=r['overall']<=hi]
            markers.append([name,['Kaggle','Synthetic','Seed learner'][z],len(sub),*(sum(bool(re.search(pattern,r['essay'],re.I)) for r in sub) for pattern in ERROR_PATTERNS)])
            if z<2:
                xx.extend(style(r['essay']) for r in sub);yy.extend([z]*len(sub))
                group.extend(find((z,r['family_id'])) for r in sub)
        x=np.array(xx);y=np.array(yy)
        fold=np.array([int(sha256(str(g).encode()).hexdigest(),16)%5 for g in group])
        preds=np.empty(len(y))
        for f in range(5):
            mask=fold==f
            assert len(set(y[~mask]))==2
            preds[mask]=ridge_predict(x[~mask],y[~mask],x[mask])
        ranks=rank_matrix(preds); n=sum(y==1);m=sum(y==0)
        auc=(ranks[y==1].sum()-n*(n+1)/2)/(n*m)
        out.append([name,m,n,f'{auc:.3f}'])
    table('source_discrimination_rows.tex',out);table('error_marker_rows.tex',markers)


def review_provenance(root, training, track):
    cohorts = {
        'fresh_prompt_pilot': 'fresh_prompt_pilot/v1',
        'prompt_bounds_pilot': 'prompt_bounds_pilot/v1',
        'error_profile_pilot': 'error_profile_pilot/v1',
        'prompt_refinement_pilot': 'prompt_refinement_pilot/v1',
        'score_overshoot_diagnostic': 'TN10_score_overshoot_diagnostic',
        'profile_realisation_followup': 'TN11_profile_realisation_followup',
    }
    requests_with_block = {}
    retained = {ref: row['id'] for row in training for ref in row['review_ids']}
    unique_rows = set()
    for folder, prefix in cohorts.items():
        run_dir = root / 'experiments' / folder / 'v1/runs/run_01'
        mapping = track(str((run_dir / 'id_mapping_private.json').relative_to(root)), 'Pilot neutral-ID mapping')
        found = 0
        for item in json.loads(mapping.read_text())['items']:
            ref = prefix + ':' + item['review_id']
            if ref not in retained:
                continue
            rid = item.get('synthetic_id') or item['item_id']
            files = sorted((run_dir / 'attempts').glob(rid + '_*.request.json'))
            assert files, ref
            flags = set()
            for path in files:
                request = track(str(path.relative_to(root)), 'Executed pilot prompt with recorded rubric controls').read_text()
                flags.add(any(title in request for title in ('REQUIRED WRITING PATTERN', 'LOCAL WRITING PATTERN')))
            assert len(flags) == 1, ref
            if flags.pop():
                found += 1
                unique_rows.add(retained[ref])
        requests_with_block[folder] = found
    assert sum(requests_with_block.values()) == len(unique_rows) == 64
    batch = 'experiments/mass_generation/scoring_claude_gemini/batch_006/'
    track(batch + 'claude_handoff/TASK2_PROTOCOL_BATCH_006.txt', 'Blind scoring instructions as delivered in Claude GUI')
    track(batch + 'requests.jsonl', 'Gemini scoring prompt and generation settings')
    track('experiments/mass_generation/scoring_claude_gemini/examiner_review_001_to_006_20261125/summary_PRIVATE.json', 'Frozen retention status of 915 mass essays')
    scores_changed = []
    for index in range(1, 8):
        rid = f'M{index:03d}'
        base = 'experiments/mass_generation/v1/pilot_run_01/'
        gui = json.loads(track(base + f'claude_gui_overlap/responses/{rid}.json', 'GUI score in seven-essay overlap').read_text())
        api = json.loads(track(base + f'claude/results/{rid}.json', 'API score in seven-essay overlap').read_text())
        for criterion in ('TR', 'CC', 'LR', 'GRA'):
            difference = gui['criteria'][criterion]['band'] - api['scores'][criterion]
            if difference:
                scores_changed.append([rid, criterion, difference])
    assert scores_changed == [['M002', 'TR', 0.5], ['M003', 'GRA', -0.5], ['M007', 'CC', -0.5]]
    return dict(explicit_local_block_by_cohort=requests_with_block, claude_gui_vs_api_changed=scores_changed)


def run(root,arms,seeds,test,tn14,table,track):
    rng=np.random.default_rng(20261125)
    with (root/'experiments/profile_library/v1/criterion_profile_records.csv').open() as f:
        feature_checks(list(csv.DictReader(f)),rng,table)
    rank_checks(test,rng,table)
    n80(root,arms,rng,table)
    source_check(arms,seeds,table)
    return {**audit14(tn14,rng,table), **review_provenance(root,arms["C"],track)}
