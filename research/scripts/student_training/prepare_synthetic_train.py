"""Freeze synthetic training rows against the shared Kaggle dev and Cambridge reserve."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.student_training import prepare_modernbert_kaggle as kaggle
from scripts.synthetic_generation.compare_three_graders import stable_hash
from scripts.synthetic_generation.score_fresh_prompt_pilot import task2_scores

REUSE = ROOT / 'experiments/data_reuse/v1'
MASS = ROOT / 'experiments/mass_generation'
SCORING = MASS / 'scoring_claude_gemini'
SEED = ROOT / 'data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv'
DEST = ROOT / 'experiments/student_training/synthetic_release_v1'
REVIEW = Path(__file__).with_name('synthetic_split_review_v1.json')
HANDOFFS = [
    ('v1/n80_gemini_run_01/paired_mass', 'N*-N*.json'),
    ('n92', 'group_*.json'), ('batch_004', 'batch_004_group_*.json'),
    ('batch_005_pilot', 'N*-N*.json'), ('batch_005_mass', 'N*-N*.json'),
    ('batch_006', 'N*-N*.json'), ('batch_007/wave_001', 'N*-N*.json'),
]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def indexed(rows, key):
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {key}')
    return result


def collect():
    sources = []
    def use(path):
        sources.append(path)
        return path

    accepted = {r['content_id'] for r in kaggle.rows(use(REUSE/'retention_decisions_PRIVATE.csv'))
                if r['retention_decision'] == 'accept'}
    old = lines(use(REUSE/'explicitly_accepted_human_PRIVATE.jsonl'))
    other = lines(use(REUSE/'other_human_nonforced_candidates_PRIVATE.jsonl'))
    assert len(old) == 54 and len(accepted) == 335 and accepted == {r['content_id'] for r in other}
    result = []
    for r in old + other:
        label = r['examiner_label']
        aliases = r['review_ids']
        result.append(dict(id='H-'+r['content_id'], review_ids=aliases, cohort='historical',
                           prompt=r['display_text']['prompt'], essay=r['display_text']['essay'],
                           scores=label['scores'], overall=label['study_rounded_band'],
                           mean_raw=label['raw_mean'], numerical_label_source='examiner',
                           generator_models=r['generator_models'], source_experiments=r['datasets']))
    text = indexed([r for folder, pattern in HANDOFFS
                    for p in sorted((SCORING/folder/'claude_handoff').glob(pattern))
                    for r in read_json(use(p))], 'review_id')
    plans = {}
    for num in range(1,8):
        batch = f'batch_{num:03}'
        folder = MASS/('v2' if num == 1 else 'v3')/batch
        if num == 7:
            folder = folder/'waves/wave_001'
        for j in read_json(use(folder/'plan_PRIVATE.json'))['jobs']:
            plans[j['review_id']] = (batch, j['request']['model'], j.get('recipe',j.get('arm')))
    ledgers = ['examiner_review_001_to_006_20261125/candidate_labels_N001_N605_PRIVATE.jsonl',
               'batch_007/wave_001/examiner_review/candidate_labels_PRIVATE.jsonl']
    mass = indexed([r for p in ledgers for r in lines(use(SCORING/p))], 'review_id')
    assert mass.keys() == text.keys() == plans.keys() and len(mass) == 915
    for i, label in sorted(mass.items()):
        if not label['labels_eligible_for_pool']:
            continue
        r = text[i]
        assert label['candidate_status'] == 'candidate' and stable_hash(r) == label['input_sha256']
        batch, model, recipe = plans[i]
        result.append(dict(id=i, review_ids=[i], cohort=batch, prompt=r['prompt'], essay=r['essay'],
                           scores=label['scores'], mean_raw=label['mean_raw'], overall=label['overall'],
                           numerical_label_source=label['numerical_label_source'],
                           generator_models=[model], generation_recipe=recipe))
    assert len(indexed(result,'id')) == 1279
    assert all(task2_scores(r['scores']) == (r['mean_raw'],r['overall']) for r in result)
    manifest = read_json(use(kaggle.DATA/'manifest.json'))
    dev_path,train_path = (use(kaggle.DATA/k) for k in ['dev.jsonl','train.jsonl'])
    for p in (dev_path,train_path):
        assert kaggle.digest(p)==manifest['files'][p.name]
    assert kaggle.digest(use(kaggle.CAMBRIDGE))==manifest['reserved_source_sha256']
    dev, other_train = lines(dev_path), lines(train_path)
    cam,seed = kaggle.rows(kaggle.CAMBRIDGE),kaggle.rows(use(SEED))
    return result,dev,other_train,cam,seed,sources


def question_inventory(syn,dev,ktrain,cam,seed):
    qs = {}
    canon = lambda s: kaggle.normalize_prompt(kaggle.question(s))
    texts = {canon(r['prompt']):r['prompt'] for r in syn}
    syn_q = {q:f'SQ{n:03}' for n,q in enumerate(sorted(texts),1)}
    for q,i in syn_q.items():
        qs[i]=texts[q]
    for r in syn:
        r['question_id']=syn_q[canon(r['prompt'])]
    for r in dev + ktrain:
        qs[r['question_id']]=r['prompt']
    for r in cam:
        qs[r['prompt_id']]=r['prompt']
    for r in seed:
        qs[r['prompt_id']]=r['prompt']
    return qs


def essay_pairs(syn,dev,ktrain,cam,seed):
    """Count common shingles exactly using postings; no top-k truncation."""
    import difflib
    records = {r['id']:('synthetic',r['essay']) for r in syn}
    for source, rows, field in [('dev',dev,'id'),('kaggle_train',ktrain,'id'),
                                ('cambridge',cam,'prompt_id'),('seed',seed,'record_id')]:
        for r in rows:
            if r['essay'].strip():
                assert r[field] not in records
                records[r[field]]=(source,r['essay'])
    # Keep the first member synthetic for synthetic-vs-reference comparisons.
    ids=list(records)
    words=[kaggle.normalize_prompt(records[i][1]).split() for i in ids]
    postings=defaultdict(list)
    triple_postings=defaultdict(list)
    lengths=[]
    trigram_lengths=[]
    pairs=[]
    for b,(i,tokens) in enumerate(zip(ids,words)):
        five=set(zip(tokens,tokens[1:],tokens[2:],tokens[3:],tokens[4:]))
        three=set(zip(tokens,tokens[1:],tokens[2:]))
        counts=Counter(a for shingle in five for a in postings[shingle])
        common_three=Counter(a for shingle in three for a in triple_postings[shingle])
        for a,n3 in common_three.items():
            j=ids[a]
            sa,sb=records[j][0],records[i][0]
            if sa!='synthetic' and {sa,sb} not in ({'dev','cambridge'},{'kaggle_train','dev'},{'kaggle_train','cambridge'}):
                continue
            share=counts[a]/max(1,min(len(five),lengths[a]))
            tri_share=n3/min(len(three),trigram_lengths[a])
            if share < .10 and tri_share < .20 and counts[a] < 18:
                continue
            seq=difflib.SequenceMatcher(None,words[a],tokens,autojunk=False)
            blocks=seq.get_matching_blocks()
            span=max(m.size for m in blocks)
            smaller=min(len(tokens),len(words[a]))
            order=sum(m.size for m in blocks)/smaller
            if share >= .35 or tri_share >= .50 or (order >= .70 and tri_share >= .35) or span >= 30 or (order >= .40 and tri_share >= .20 and span >= 12):
                pairs.append(dict(left=j,right=i,left_source=sa,right_source=sb,
                                  exact=words[a]==tokens,five_gram_containment=round(share,8),
                                  three_gram_containment=round(tri_share,8),matched_in_order=round(order,8),
                                  longest_identical_run=span,shorter_words=smaller))
        for shingle in three:
            triple_postings[shingle].append(b)
        for shingle in five:
            postings[shingle].append(b)
        lengths.append(len(five))
        trigram_lengths.append(len(three))
    return sorted(pairs, key=lambda pair: (pair["left"], pair["right"]))


class Groups:
    def __init__(self, ids):
        self.parent = {i:i for i in ids}

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def link(self, ids):
        roots = {self.root(i) for i in ids}
        keep = min(roots)
        for i in roots:
            self.parent[i] = keep


def family_guard(qs, dev, ktrain, cam, seed, config):
    g = Groups(qs)
    base = defaultdict(list)
    for r in dev + ktrain:
        base[r['family_id']].append(r['question_id'])
    for ids in base.values():
        g.link(ids)
    clean = {i:kaggle.question(q) for i,q in qs.items()}
    feats, weights = kaggle.prompt_features(clean)
    for a,b in combinations(sorted(qs),2):
        if (kaggle.normalize_prompt(clean[a]) == kaggle.normalize_prompt(clean[b])
            or kaggle.similarity(feats[a],feats[b],weights) >= .57):
            g.link([a,b])
    for match in config['same_family']:
        g.link(match['ids'])
    for match in config['related_distinct']:
        a,b = match['ids']
        assert g.root(a)!=g.root(b)
    close = defaultdict(lambda:defaultdict(list))
    for match in config['precautionary']:
        a,b = (g.root(i) for i in match['ids'])
        close[a][b].append(match)
        close[b][a].append(match)
    roles = [('shared_dev', {r['question_id'] for r in dev}),
             ('cambridge_reserve',{r['prompt_id'] for r in cam}),
             ('kaggle_train',{r['question_id'] for r in ktrain}),
             ('seed',{r['prompt_id'] for r in seed})]
    def matches(i, role):
        direct = []
        near = []
        for j in sorted(dict(roles)[role]):
            if g.root(i)==g.root(j):
                direct.append(j)
            elif g.root(j) in close[g.root(i)]:
                near.append(j)
        return dict(same_family=direct,precautionary=near)
    audit={}
    for i in sorted(qs):
        audit[i]=dict(family_id=g.root(i),**{role:matches(i,role) for role,_ in roles})
    return audit


def freeze(destination):
    syn,dev,ktrain,cam,seed,sources = collect()
    qs=question_inventory(syn,dev,ktrain,cam,seed)
    cfg=read_json(REVIEW)
    if stable_hash(qs) != cfg['question_inventory_sha256']:
        raise ValueError('Question inventory changed. Recheck the family decisions.')
    families=family_guard(qs,dev,ktrain,cam,seed,cfg)
    evidence=essay_pairs(syn,dev,ktrain,cam,seed)
    judged={frozenset([p['left'],p['right']]):p for p in cfg['reviewed_essay_pairs']}
    observed={frozenset([p['left'],p['right']]) for p in evidence}
    if observed!=set(judged):
        raise ValueError('Similarity candidates differ from the reviewed snapshot.')
    syn_by_id=indexed(syn,'id')
    norm_seen={}
    for r in syn:
        key=kaggle.normalize_prompt(r['essay'])
        if not key or key in norm_seen:
            raise ValueError('An exact duplicate needs review before rebuilding this version.')
        norm_seen[key]=r['id']
    for i,essay in [(r['id'],r['essay']) for r in dev+ktrain]+[(r['prompt_id'],r['essay']) for r in cam]+[(r['record_id'],r['essay']) for r in seed]:
        if kaggle.normalize_prompt(essay) in norm_seen:
            raise ValueError(f'Exact overlap with reference {i}')
    similar=Groups(syn_by_id)
    for pair in evidence:
        decision=judged[frozenset([pair['left'],pair['right']])]
        assert decision['decision']=='group_related_versions'
        similar.link([pair['left'],pair['right']])
        pair.update(reason=decision['reason'],aliases=decision['aliases'])
    clusters=defaultdict(list)
    for r in syn:
        clusters[similar.root(r['id'])].append(r)
    def guard(q):
        for k in ['same_family','precautionary']:
            if any(families[q][p][k] for p in ['shared_dev','cambridge_reserve']):
                return k
        return None
    representatives={}
    for members in clusters.values():
        winner=min(members,key=lambda r:(bool(guard(r['question_id'])),r['numerical_label_source']!='examiner',sorted(r['review_ids']),r['id']))
        for r in members:
            representatives[r['id']]=winner['id']
    train=[]
    audit=[]
    for r in sorted(syn,key=lambda r:r['id']):
        i,q=r['id'],r['question_id']
        flag=guard(q)
        reason=f'{flag}_held_out_question' if flag else 'train'
        if reason=='train' and representatives[i]!=i:
            reason='related_essay_version'
        audit.append(dict(id=i,review_ids=r['review_ids'],cohort=r['cohort'],overall=r['overall'],
                          question_id=q,family_id=families[q]['family_id'],decision=reason,
                          essay_representative=representatives[i],shared_dev=families[q]['shared_dev'],
                          cambridge_reserve=families[q]['cambridge_reserve'],
                          normalized_essay_sha256=sha256(kaggle.normalize_prompt(r['essay']).encode()).hexdigest()))
        if reason=='train':
            train.append(dict(**r,family_id=families[q]['family_id'],split='train'))
    disposition=Counter(x['decision'] for x in audit)
    assert sum(disposition.values())==1279
    assert len({similar.root(r['id']) for r in train})==len(train)
    assert all(not guard(r['question_id']) for r in train)
    counts=Counter(r['question_id'] for r in syn)
    qlog=[dict(question_id=q,prompt=qs[q],candidates=counts[q],**families[q],guard=guard(q)) for q in sorted(counts)]
    # The shared dev file takes precedence. These are masks, not reassignments.
    def risk(i,role):
        return any(families[i][role].values())
    cam_dev=[r['prompt_id'] for r in cam if risk(r['prompt_id'],'shared_dev')]
    cam_seed=[r['prompt_id'] for r in cam if risk(r['prompt_id'],'seed')]
    kguard=[dict(id=r['id'],question_id=r['question_id'],**{k:families[r['question_id']][k] for k in ['shared_dev','cambridge_reserve']})
            for r in ktrain if guard(r['question_id'])]
    eval_guard=dict(
        dev_ids=[r['id'] for r in dev],
        cambridge_prompt_ids_reserved_from_synthetic_train=sorted(r['prompt_id'] for r in cam),
        cambridge_ineligible_for_test_against_shared_dev=sorted(cam_dev),
        cambridge_with_seed_family_exposure=sorted(cam_seed),
        cambridge_guard_details={i:{k:families[i][k] for k in ['shared_dev','seed','kaggle_train']}
                                 for i in sorted({r['prompt_id'] for r in cam})},
        kaggle_training_rows_flagged_with_same_guard=kguard,
        kaggle_training_ids_passing_same_guard=[r['id'] for r in ktrain if not guard(r['question_id'])],
        cambridge_numeric_candidate_ids_after_dev_and_seed_guards=sorted(r['prompt_id'] for r in cam
            if r['answer_type'].strip()=='candidate_answer' and r['band_numeric'].strip() and r['essay'].strip()
            and r['prompt_id'] not in set(cam_dev+cam_seed)))
    eval_guard['note']='The Cambridge IDs are a screening list. Original scripts, scores and final test membership stay in the reserved corpus. The Kaggle mask applies the same question guard to the pre-existing training arm.'
    assert set(eval_guard['cambridge_numeric_candidate_ids_after_dev_and_seed_guards']).isdisjoint(cam_dev)
    train_q={r['question_id'] for r in train}
    report=dict(candidates=len(syn),decision_counts=dict(disposition),historical_and_mass=Counter('historical' if r['cohort']=='historical' else 'mass' for r in train),
                score_sources=Counter(r['numerical_label_source'] for r in train),
                achieved_overall_distribution=dict(sorted(Counter(r['overall'] for r in train).items())),
                submitted_synthetic_questions=len(qlog),released_synthetic_questions=len(train_q),
                released_question_families=len({families[q]['family_id'] for q in train_q}),
                question_family_status=Counter(guard(q) or 'train_clear' for q in counts),
                essay_pair_candidates_reviewed=len(evidence),related_version_groups=sum(len(m)>1 for m in clusters.values()),
                exact_duplicate_essays=0,held_out_essay_matches=0,seed_essay_matches=0,
                cambridge_reserved_prompts=len(cam),cambridge_reserved_essays=sum(bool(r['essay'].strip()) for r in cam),
                shared_dev_rows=len(dev),shared_dev_original_families=len({r['family_id'] for r in dev}),
                cambridge_dev_family_conflicts=cam_dev,
                kaggle_training_pre_guard=len(ktrain),kaggle_training_passing_same_guard=len(ktrain)-len(kguard),
                seed_essays_checked=len(seed),remaining_to_1200=max(0,1200-len(train)))
    def jsonl(data):return ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data).encode()
    def pretty(data):return (json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode()
    files={'train.jsonl':jsonl(train),'dev.jsonl':(kaggle.DATA/'dev.jsonl').read_bytes(),
           'candidate_audit_PRIVATE.jsonl':jsonl(audit),'question_family_audit_PRIVATE.jsonl':jsonl(qlog),
           'related_essay_pairs_PRIVATE.jsonl':jsonl(evidence),'evaluation_guard_PRIVATE.json':pretty(eval_guard)}
    report['same_family_only_sensitivity_count']=len(train)+disposition['precautionary_held_out_question']
    manifest=dict(version='synthetic_release_v1',freeze_date='2026-11-25',**report,
                  splits={'train':{'rows':len(train)},'dev':{'rows':len(dev)}},
                  files={n:sha256(raw).hexdigest() for n,raw in files.items()},
                  inputs={str(p.relative_to(ROOT)):kaggle.digest(p) for p in [*sources,REVIEW,Path(__file__).resolve()]})
    files['manifest.json']=pretty(manifest)
    destination.mkdir(parents=True,exist_ok=True)
    for name,raw in files.items():
        p=destination/name
        if p.exists() and p.read_bytes()!=raw:
            raise ValueError(f'Different frozen file already present: {p}')
    for name,raw in files.items():
        p=destination/name
        if not p.exists():
            p.write_bytes(raw)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEST)
    freeze(parser.parse_args().output)
