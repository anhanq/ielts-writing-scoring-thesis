"""Build the overall-band Kaggle arm from the recorded Mazlum CSV snapshot."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import log
from pathlib import Path
import random
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ielts_writing_seed.prompt_deduplication.detect_prompt_near_duplicates import normalize_prompt

DATA = ROOT / "experiments/student_training/modernbert_kaggle_v1"
CAMBRIDGE = ROOT / "cambridge_ielts/data/corpus/v1/prompts_and_sample_answers.csv"
SOURCE_SHA = "b124ddecc8ebb98a50a243a0b8d262d1d4e46eb3b9f6ddf06722f994b44f5450"
SEED = 42
TRAITS = ("Task_Response", "Coherence_Cohesion", "Lexical_Resource", "Range_Accuracy")
# Verified offsets are one-based CSV data records, stable under SOURCE_SHA.
FEEDBACK = {1342, 1345, *range(1348, 1387), 1404, 1410, 1431, 1433, 1435}
STOP = set("a an the i if their that this those these other others some many much more most few as why how what which when who it they them we there your you s should could would might give agree disagree advantages disadvantages discuss views view opinion example examples reasons positive negative development extent topic answer to of for at and or with than in on from by about into between because instead is do are be been was were have has can people think believe say today nowadays following both following own experience knowledge include relevant society discuss".split())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def question(text):
    text = re.sub(r"^\s*(?:Write about the following topic[.:]?|IELTS Essay, topic:)\s*", "", text.strip(), flags=re.I)
    return re.split(r"Give reasons for your answer,?\s+and include any relevant examples|\(from Target Band", text, flags=re.I)[0].strip()


def shingles(text, n):
    words = normalize_prompt(text).split()
    return set(zip(*(words[i:] for i in range(n))))


def overlap(a, b):
    return len(a & b) / min(len(a), len(b)) if a and b else 0.


def terms(s):
    return {re.sub(r"(?:ing|s)$", "", w) for w in normalize_prompt(s).split() if w not in STOP and len(w)>2}


def prompt_features(prompts):
    features = {i: terms(q) for i,q in prompts.items()}
    df = Counter(w for words in features.values() for w in words)
    weights = {w: 1 + log((len(prompts)+1)/(n+1)) for w,n in df.items()}
    return features, weights


def similarity(a, b, weights):
    shared = sum(weights[t] for t in sorted(a & b))
    denominator = sum(weights[t] for t in sorted(a | b))
    return shared / denominator if denominator else 0.


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records), encoding="utf-8")


def split_groups(groups):
    # Fixed search for a group split close to 15% of rows in each observed band.
    # Singleton bands remain in training where possible.
    totals = Counter(r["overall"] for group in groups.values() for r in group)
    hist = {k:Counter(r["overall"] for r in group) for k,group in groups.items()}
    rng = random.Random(SEED)
    ids = sorted(groups)
    best = None
    for _ in range(1500):
        shuffled = rng.sample(ids, len(ids))
        current = Counter()
        selection = []
        for k in shuffled:
            if current.total() >= .15*totals.total():
                break
            if any(n == totals[b] for b,n in hist[k].items()):
                continue
            selection.append(k)
            current.update(hist[k])
        score = sum((current[b]-.15*n)**2/max(.15*n, 1) for b,n in totals.items())
        if best is None or score < best[0]:
            best = score, set(selection)
    return best[1]


def build(source, directory):
    if digest(source) != SOURCE_SHA:
        raise ValueError("Different source snapshot. Review the version-specific exclusions first.")
    raw = rows(source)
    cam = rows(CAMBRIDGE)
    ledger, candidates, seen = {}, {}, {}
    # Keep an explicit decision for each Task 2 source row.
    for i,r in enumerate(raw, 1):
        if r["Task_Type"].strip() != "2":
            continue
        q, essay, y = question(r["Question"]), r["Essay"].strip(), float(r["Overall"])
        if not q or not essay or not (0 <= y <= 9 and y*2 == int(2*y)):
            raise ValueError(f"Invalid Kaggle input at record {i}")
        key = normalize_prompt(essay)
        if key in seen:
            if seen[key][1:] != (normalize_prompt(q), y):
                raise ValueError(f"Conflicting duplicate at record {i}")
            ledger[i] = f"exact_duplicate_of_{seen[key][0]}"
            continue
        seen[key] = (i, normalize_prompt(q), y)
        if normalize_prompt(q) == "previous":
            ledger[i] = "missing_question_navigation_text"
            continue
        if i in FEEDBACK or (r["Examiner_Commen"].strip() and r["Examiner_Commen"].strip() in essay):
            ledger[i] = "embedded_feedback"
            continue
        candidates[i] = {"id":f"K{i:04}", "prompt":q, "essay":essay, "overall":y}

    # Remove near-identical scripts rather than counting two editions as independent examples.
    cam_texts = [shingles(r["essay"], 5) for r in cam if r["essay"].strip()]
    accepted = {}
    for i,r in candidates.items():
        s = shingles(r["essay"], 5)
        if any(overlap(s,other)>=.65 for other in cam_texts):
            ledger[i] = "reserved_essay_overlap"
            continue
        earlier = next((k for k,x in accepted.items() if overlap(s,x)>=.75), None)
        if earlier is not None:
            ledger[i] = f"near_duplicate_of_{earlier}"
            continue
        accepted[i] = s
    qids, prompts = {}, {}
    for i in accepted:
        q = candidates[i]["prompt"]
        key = normalize_prompt(q)
        qid = qids.setdefault(key, f"KQ{i:04}")
        prompts[qid] = q
        candidates[i]["question_id"] = qid
    prompts.update({r["prompt_id"]:question(r["prompt"]) for r in cam})
    features, weights = prompt_features(prompts)
    root = {k:k for k in prompts}
    def group(k):
        while root[k] != k:
            k = root[k]
        return k
    # Group likely paraphrases. Shared Cambridge groups are quarantined in their entirety.
    def union(a,b):
        a,b = sorted((group(a),group(b)))
        root[b] = a
    for a,b in combinations(prompts,2):
        if similarity(features[a],features[b],weights) >= .57:
            union(a,b)
    for ids in MANUAL_FAMILIES:
        for b in ids[1:]:
            if ids[0] in root and b in root:
                union(ids[0],b)
    blocked = {group(r["prompt_id"]) for r in cam}
    blocked_ids = defaultdict(list)
    for r in cam:
        blocked_ids[group(r["prompt_id"])].append(r["prompt_id"])
    reserved_matches = {}
    groups = defaultdict(list)
    for i in accepted:
        r = candidates[i]
        family = group(r["question_id"])
        if family in blocked:
            ledger[i] = "reserved_question_family"
            reserved_matches[i] = sorted(blocked_ids[family])
            continue
        r["family_id"] = family
        groups[family].append(r)
    dev = split_groups(groups)
    sets = {"train":[], "dev":[]}
    for family, members in groups.items():
        split = "dev" if family in dev else "train"
        sets[split].extend(members)
        for r in members:
            ledger[int(r["id"][1:])] = split
    directory.mkdir(parents=True, exist_ok=True)
    for name, records in sets.items():
        write_jsonl(directory/(name+".jsonl"), sorted(records,key=lambda r:r["id"]))
    write_jsonl(directory/"row_audit.jsonl", ({"source_row":i,"decision":ledger[i],
                **({"reserved_prompt_ids":reserved_matches[i]} if i in reserved_matches else {})}
                for i in sorted(ledger)))
    summary = {
        "source":"https://www.kaggle.com/datasets/mazlumi/ielts-writing-scored-essays-dataset",
        "source_file":source.name, "source_sha256":SOURCE_SHA,"reserved_source_sha256":digest(CAMBRIDGE),
        "seed":SEED, "raw_rows":len(raw), "task2_rows":len(ledger),
        "trait_nonempty_task2":{k:sum(bool(r[k].strip()) for r in raw if r["Task_Type"]=="2") for k in TRAITS},
        "dispositions":dict(Counter(v.split("_of_")[0] for v in ledger.values())),
        "splits":{k:{"rows":len(rr),"families":len({r["family_id"] for r in rr}),
                     "bands":dict(sorted(Counter(r["overall"] for r in rr).items()))} for k,rr in sets.items()},
        "files":{name:digest(directory/name) for name in ("train.jsonl","dev.jsonl","row_audit.jsonl")},
    }
    (directory/"manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def package(directory):
    runner = Path(__file__).with_name("train_modernbert_overall.py")
    paths = [directory/n for n in ("train.jsonl","dev.jsonl","manifest.json","row_audit.jsonl")]
    archive = directory/"modernbert_kaggle_colab.zip"
    temporary = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temporary,"w") as z:
        for path in [*paths,runner]:
            # Stable timestamps allow the notebook to verify the exact bundle.
            info = zipfile.ZipInfo(path.name, date_time=(2026,1,1,0,0,0))
            z.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    temporary.replace(archive)
    print(f"Colab bundle SHA-256 {digest(archive)}")


# Wording-level review of variants missed by the lexical pass. Related prompts
# with the same underlying proposition stay together even if task instructions vary.
MANUAL_FAMILIES = [
    ("KQ1104","C7_T1"), ("KQ1327","C6_T3"), ("KQ1032","C3_T2"),
    ("KQ0274","KQ1323","C8_T3"), ("KQ0096","KQ1387","C5_T2"),
    ("KQ0002","KQ1285","C1_T2","C3_T4"), ("KQ0664","KQ1340","C21_T1"),
    ("KQ1054","KQ1309","C6_T2"), ("KQ0824","C18_T3"),
    ("KQ1294","C14_T4"), ("KQ1286","C15_T1"),
    ("KQ0704","KQ0870"), ("KQ0392","KQ0574","KQ1326"),
    ("KQ0018","KQ0350"), ("KQ0308","KQ0702","KQ1321"),
    ("KQ0714","KQ1319"), ("KQ0136","KQ1301"),
    ("KQ0690","KQ0796","KQ1401"), ("KQ0630","KQ1316"),
    ("KQ0338","KQ1190","KQ1272","KQ1421"), ("KQ1210","KQ1423"),
    ("KQ0054","KQ1044"),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=DATA)
    args = parser.parse_args()
    print(json.dumps(build(args.source,args.output),indent=2))
    package(args.output)
