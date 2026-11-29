#!/usr/bin/env python3
"""Freeze an offline, paired 24-essay Gemini validation using existing Claude labels."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.shared import file_io
from scripts.synthetic_generation import score_existing_reference_validation as runner
from scripts.synthetic_generation import score_mass_production_gemini as google

RUN = runner.DEFAULT_RUN
INVENTORY = ROOT / "experiments/data_inventory/20261121"
SELECTION = RUN / "selection.py"
CRITERIA = ("TR", "CC", "LR", "GRA")


def selection_module():
    spec = importlib.util.spec_from_file_location("existing24_selection", SELECTION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_text(value):
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", value.replace("\\r\\n", "\n").replace("\\n", "\n")).split())


def read_historical(item):
    """Use the exact question/essay actually sent to Claude, with its completed attempt."""
    label_path = ROOT / item["claude_label_path"]
    folder = label_path.parent.parent
    journal_path = folder / "run_manifest.json"
    journal = file_io.read_json(journal_path)
    state = journal["items"][item["original_review_id"]]
    if state["status"] != "completed":
        raise ValueError("Historical Claude attempt is not complete")
    attempt = state["attempts"][-1] if isinstance(state["attempts"], list) else state
    request_path = folder / attempt["request_path"]
    response_path = folder / attempt["response_path"]
    for path, digest in ((request_path, attempt["request_sha256"]),
                         (response_path, attempt["response_sha256"]),
                         (label_path, state["label_sha256"])):
        if file_io.sha256_file(path) != digest:
            raise ValueError(f"Historical artifact changed: {path}")
    request = file_io.read_json(request_path)
    if request["model"] != "claude-opus-5-5" or request["output_config"]["effort"] != "medium":
        raise ValueError("Expected Claude Opus 5.5 API medium")
    if len(request["messages"]) != 1 or request["messages"][0]["role"] != "user":
        raise ValueError("Expected independent single-essay request")
    row = json.loads(request["messages"][0]["content"])
    if set(row) != {"review_id", "prompt", "essay"} or row["review_id"] != item["original_review_id"]:
        raise ValueError("Historical input is not neutral")
    for field in ("prompt", "essay"):
        if canonical_text(row[field]) != canonical_text(item[f"inventory_{field}"]):
            raise ValueError("Historical scoring input differs from selected content")
    label = file_io.read_json(label_path)
    scores = label.get("scores") or {c:label["criteria"][c]["band"] for c in CRITERIA}
    nat = label["naturalness"]
    if isinstance(nat, dict):nat = nat["category"]
    baseline = {"scores":scores, "naturalness":nat,
        "needs_adjudication":label.get("needs_adjudication", False),
        "model":"claude-opus-5-5", "effort":"medium", "channel":"api",
        "label_path":str(label_path.relative_to(ROOT)),
        "request_path":str(request_path.relative_to(ROOT)),
        "response_path":str(response_path.relative_to(ROOT))}
    sources = {str(p.relative_to(ROOT)):file_io.sha256_file(p)
               for p in (journal_path, label_path, request_path, response_path)}
    return row, request["system"], baseline, sources


def prepare(run=RUN):
    run = Path(run).resolve()
    module = selection_module()
    selected = module.select()
    selected.sort(key=lambda r: hashlib.sha256(("existing24-neutral-order-v1|"+r["content_id"]).encode()).hexdigest())
    if len(selected) != 24 or len({r["content_id"] for r in selected}) != 24:
        raise ValueError("Selection must contain 24 unique contents")
    neutral, references, sources = [], [], {}
    protocol_signature = None
    for rid, item in zip(runner.IDS, selected):
        row, historical_prompt, baseline, hashes = read_historical(item)
        signature = module.normalized_protocol(historical_prompt)
        if protocol_signature is None:
            protocol_signature = signature
            prefix, tail = historical_prompt.split("OUTPUT SCHEMA", 1)
            schema = json.loads(tail.strip())
            schema["properties"]["review_id"]["enum"] = list(runner.IDS)
            prompt = prefix.rstrip()+"\n\nOUTPUT SCHEMA\n"+json.dumps(schema,ensure_ascii=False,indent=2)+"\n"
            if module.normalized_protocol(prompt) != signature:
                raise ValueError("Neutral ID substitution changed the scoring protocol")
        elif signature != protocol_signature:
            raise ValueError("Historical Claude rubrics differ; do not pool this selection")
        row["review_id"] = rid
        neutral.append(row)
        references.append({k:v for k,v in item.items() if k not in {"inventory_prompt","inventory_essay"}} |
                          {"review_id":rid,"claude":baseline})
        sources.update(hashes)
        for lab in item["preferred_examiner_labels"]:
            source = lab["source_path"]
            sources[source] = file_io.sha256_file(ROOT/source)
    for name in ("synthetic_occurrences_PRIVATE.jsonl","synthetic_inventory_PRIVATE.csv","summary.json"):
        path=INVENTORY/name;sources[str(path.relative_to(ROOT))]=file_io.sha256_file(path)
    sources[str(SELECTION.relative_to(ROOT))]=file_io.sha256_file(SELECTION)
    requests = google.make_requests(neutral, prompt, schema, google.CONFIG)
    texts = {"scoring_inputs.jsonl":"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in neutral),
             "scoring_prompt.txt":prompt,
             "scoring_schema.json":json.dumps(schema,ensure_ascii=False,indent=2)+"\n",
             "scoring_requests.jsonl":"".join(json.dumps({"review_id":rid,"request":req},ensure_ascii=False)+"\n" for rid,req in requests.items())}
    private = {"prepared_date":"2026-11-22", "selection":module.selection_metadata(),
               "records":references,"sources_sha256":sources,
               "preparation_script_sha256":file_io.sha256_file(Path(__file__)),
               "status":"existing development references; no new human scores or acceptance decisions"}
    private_path=run/"reference_PRIVATE.json"
    packet=run/"neutral_packet"
    with google.run_state.exclusive_run_lock(packet/"packet_manifest.json"):
        if (packet/"packet_manifest.json").exists():
            runner.load_packet(run)
            if file_io.read_json(private_path)!=private:
                raise ValueError("Frozen private reference or source changed; use a new version")
            for name,text in texts.items():
                if (packet/name).read_text()!=text:raise ValueError("Existing packet changed")
        else:
            if private_path.exists() or any((packet/n).exists() for n in texts) or (run/"gemini/run_manifest.json").exists():
                raise ValueError("Unregistered artifacts; inspect before preparation")
            file_io.atomic_write_json(private_path,private)
            for name,text in texts.items():file_io.atomic_write_text(packet/name,text)
            file_io.atomic_write_json(packet/"packet_manifest.json", {
                "version":runner.VERSION,"count":24,"ids":list(runner.IDS),"config":google.CONFIG,
                "files":{n:file_io.sha256_file(packet/n) for n in texts},"code_sha256":runner.code_hashes(),
                "input_policy":"Only neutral ID, question and essay; shared historical rubric with IDs replaced. No labels, targets or generator identities sent.",
                "prepared_date":"2026-11-22"})
            file_io.atomic_write_json(run/"reference_lock_PRIVATE.json", {
                "reference_sha256":file_io.sha256_file(private_path),
                "packet_manifest_sha256":file_io.sha256_file(packet/"packet_manifest.json")})
    runner.load_packet(run)
    print(f"Prepared 24 Gemini high requests, reusing 24 Claude medium labels. No API calls. {run}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    prepare(parser.parse_args().run)
