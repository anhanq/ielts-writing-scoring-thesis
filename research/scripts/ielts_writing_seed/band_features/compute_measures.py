#!/usr/bin/env python3
"""Compute the deterministic measures of the step-3 feature schema.

These are the measures that must never be sent to a model: they are cheap,
exactly reproducible, and they give the band profiles a quantitative backbone
that depends on no judgement.

Note on lexical diversity: raw type-token ratio falls as texts get longer, so on
a corpus spanning 50-411 words it would largely measure length. MATTR (moving
average TTR over a fixed window) is reported instead, with raw TTR kept only for
comparison.
"""
from __future__ import annotations
import argparse, csv, json, re, statistics
from pathlib import Path

import spacy

# Subordinating conjunctions and relativisers, used only as a fallback check;
# the dependency parse is the primary source for subordination.
SUBORDINATORS = {
    "after", "although", "as", "because", "before", "if", "once", "since", "than",
    "that", "though", "unless", "until", "when", "whenever", "where", "whereas",
    "wherever", "whether", "while", "who", "whom", "whose", "which",
}

# Cohesive devices grouped by Halliday & Hasan's relation types. Multi-word
# items are matched first so "in addition" is not counted as "in" plus a miss.
CONNECTIVES = [
    # additive
    "in addition", "furthermore", "moreover", "besides", "what is more", "as well as",
    "also", "additionally", "similarly", "likewise",
    # adversative
    "however", "nevertheless", "nonetheless", "on the other hand", "in contrast",
    "by contrast", "conversely", "whereas", "although", "though", "even though",
    "despite", "in spite of", "but", "yet", "on the contrary",
    # causal
    "therefore", "thus", "hence", "consequently", "as a result", "because",
    "since", "due to", "owing to", "so that", "for this reason", "accordingly",
    # temporal / sequential
    "first", "firstly", "second", "secondly", "third", "thirdly", "finally",
    "lastly", "then", "next", "afterwards", "meanwhile", "subsequently",
    # exemplifying / restating
    "for example", "for instance", "such as", "in other words", "that is",
    "namely", "in particular", "specifically",
    # concluding
    "in conclusion", "to conclude", "to sum up", "in summary", "overall",
    "all in all", "on balance",
]
CONNECTIVES.sort(key=len, reverse=True)
CONNECTIVE_RE = re.compile(
    r"(?<![a-z])(" + "|".join(re.escape(c) for c in CONNECTIVES) + r")(?![a-z])",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[A-Za-z']+")
MATTR_WINDOW = 50


def words(text: str) -> list[str]:
    return [w.lower().strip("'") for w in WORD_RE.findall(text) if w.strip("'")]


def mattr(toks: list[str], window: int = MATTR_WINDOW) -> float | None:
    """Moving-average type-token ratio. None when the text is shorter than one
    window, which is honest about there being too little text to measure."""
    if len(toks) < window:
        return None
    ratios = [len(set(toks[i:i + window])) / window for i in range(len(toks) - window + 1)]
    return sum(ratios) / len(ratios)


def paragraph_count(text: str) -> int:
    blocks = re.split(r"\n\s*\n", text.strip())
    if len(blocks) == 1:
        blocks = [b for b in text.strip().split("\n") if b.strip()]
    return len([b for b in blocks if b.strip()])


def ngram_overlap(essay: str, prompt: str, n: int = 5) -> float:
    e, p = words(essay), words(prompt)
    if len(e) < n or len(p) < n:
        return 0.0
    eg = [tuple(e[i:i + n]) for i in range(len(e) - n + 1)]
    pg = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    return sum(1 for g in eg if g in pg) / len(eg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--essays", type=Path, required=True)
    ap.add_argument("--join", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    join = {r["record_id"]: r for r in csv.DictReader(args.join.open(encoding="utf-8"))}
    essays = [r for r in csv.DictReader(args.essays.open(encoding="utf-8"))
              if join.get(r["record_id"], {}).get("feature_extraction_status") == "eligible"]

    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    rows = []
    for r in essays:
        text = r["essay"]
        j = join[r["record_id"]]
        toks = words(text)
        doc = nlp(text)
        sents = [s for s in doc.sents if any(t.is_alpha for t in s)]
        # Subordinate clauses = tokens heading a clausal dependency. `mark` is
        # reported separately because it usually co-occurs with `advcl` and
        # counting both inflates the ratio; the two variants correlate almost
        # identically with the GRA band, so the cleaner count is primary.
        clausal = {"advcl", "ccomp", "xcomp", "csubj", "csubjpass", "acl", "relcl"}
        sub = sum(1 for t in doc if t.dep_ in clausal)
        sub_marked = sum(1 for t in doc if t.dep_ in clausal or t.dep_ == "mark")
        finite = sum(1 for t in doc if t.pos_ in {"VERB", "AUX"})
        conn = len(CONNECTIVE_RE.findall(text))
        rows.append({
            "record_id": r["record_id"],
            "tr_score": r["tr_score"], "cc_score": r["cc_score"],
            "lr_score": r["lr_score"], "gra_score": r["gra_score"],
            "M1_word_count": len(toks),
            "M2_underlength_flag": "true" if len(toks) < 250 else "false",
            "M3_paragraph_count": paragraph_count(text),
            "M4_connective_density": round(conn / len(toks) * 100, 3) if toks else 0.0,
            "M5_mattr_50": round(mattr(toks), 4) if mattr(toks) is not None else "",
            "M5b_raw_ttr": round(len(set(toks)) / len(toks), 4) if toks else "",
            "M6_prompt_ngram_overlap": round(ngram_overlap(text, j["canonical_prompt"]), 4),
            "M7_subordination_ratio": round(sub / len(sents), 3) if sents else 0.0,
            "M7b_subordination_ratio_with_mark": round(sub_marked / len(sents), 3) if sents else 0.0,
            "M7c_finite_verbs_per_sentence": round(finite / len(sents), 3) if sents else 0.0,
            "M8_mean_sentence_length": round(len(toks) / len(sents), 2) if sents else 0.0,
            "M8b_sentence_length_sd": round(statistics.pstdev(
                [len(words(s.text)) for s in sents]), 2) if len(sents) > 1 else 0.0,
            "sentence_count": len(sents),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
