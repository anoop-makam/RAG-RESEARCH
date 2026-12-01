"""Step 3: development claim verification; dry-run unless --execute-api."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from dataclasses import replace
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path

from cs388.config import ROOT, artifact_path
from cs388.data import CorpusStore, canonical_hash, file_sha256
from cs388.llm import configuration
from cs388.retrieval import ClaimRetriever
from cs388.schemas import seal_record, verify_record, write_once, write_jsonl_once
from cs388.verification import (LABELS, VERSION, SYSTEM_PROMPT, VerificationClient,
                                 evidence_records, verify_claim)

STEP_CONFIG = ROOT / "cs388/step3_v1/config.json"
HUMAN_FIELDS = ["human_label", "human_uncertain", "quotes_support_judgment", "extraction_faithful",
                "entity_and_time_scope_correct", "reviewer", "review_notes", "reviewed"]


def load_inputs():
    """Check frozen/recovered lineage and return all 21 unchanged pilot claims."""
    protocol_path = ROOT / "cs388/data/protocol_v1.json"
    frozen_path = ROOT / "cs388/data/configuration_frozen_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if canonical_hash(frozen) != protocol["configuration_sha256"]:
        raise ValueError("Frozen configuration checksum differs.")
    for name, digest in protocol["code_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError("Frozen Step 2 implementation changed.")
    recovered = ROOT / "cs388/results/span_alignment/cs388-exact-span-alignment-v1" / protocol["protocol_id"]
    paths = [protocol_path, frozen_path, recovered / "manifest.json", recovered / "claims.jsonl",
             recovered / "per_question.jsonl", recovered / "development_review.csv"]
    recovery = json.loads(paths[2].read_text(encoding="utf-8"))
    if recovery["original_protocol_sha256"] != file_sha256(protocol_path):
        raise ValueError("Recovery references another protocol.")
    if recovery["processor_sha256"] != file_sha256(ROOT / "cs388/experiments/recover_claim_spans.py"):
        raise ValueError("Recovery implementation checksum differs.")
    for name, digest in recovery["source_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError("Original pilot source artifact changed.")
    claims = [json.loads(s) for s in paths[3].read_text(encoding="utf-8").splitlines()]
    rows = [json.loads(s) for s in paths[4].read_text(encoding="utf-8").splitlines()]
    if [c for row in rows for c in row["extraction"]["claims"]] != claims:
        raise ValueError("Recovered claims JSONL differs from its parent records.")
    expected = set(protocol["selection"]["development_question_ids"])
    if len(rows) != 10 or {r["question_id"] for r in rows} != expected:
        raise ValueError("Expected exactly the ten frozen development questions.")
    if len(claims) != 21 or len({c["claim_id"] for c in claims}) != 21 or recovery["claims"] != 21:
        raise ValueError("Expected exactly 21 unique recovered claims.")
    with paths[5].open(encoding="utf-8", newline="") as handle:
        reviews = list(csv.DictReader(handle))
    if len(reviews) != 10 or {r["question_id"] for r in reviews} != expected:
        raise ValueError("Development review question set differs.")
    reviews = {r["question_id"]: r for r in reviews}
    flags = {}
    for row in rows:
        answer = verify_record(row["answer"])
        extraction = verify_record(row["extraction"])
        if extraction["parent_answer_id"] != answer["answer_id"] or row["question_id"] != answer["question_id"]:
            raise ValueError("Recovered parent answer identity differs.")
        source_review = reviews[row["question_id"]]
        if source_review["answer_id"] != answer["answer_id"] or json.loads(source_review["claims_json"]) != extraction["claims"]:
            raise ValueError("Worksheet original content/lineage differs.")
        for claim in extraction["claims"]:
            if (claim["question_id"] != row["question_id"] or claim["parent_answer_id"] != answer["answer_id"]
                    or claim["question_id"] not in expected
                    or answer["answer_text"][claim["start"]:claim["end"]] != claim["original_span"]):
                raise ValueError("Claim identity or original span differs.")
            review_fields = {k: v for k, v in source_review.items() if k in {
                "answer_addresses_question", "relevant_factual_content", "claims_atomic", "extraction_added_content",
                "entities_dates_qualifiers_preserved", "important_claims_omitted", "reviewer", "review_notes", "reviewed"}}
            flags[claim["claim_id"]] = {
                "claim_extraction_status": claim["extraction_status"], "claim_issues": deepcopy(claim["issues"]),
                "claim_uncertainty": claim["uncertainty"], "batch_extraction_status": extraction["status"],
                "batch_uncertainties": deepcopy(extraction["uncertainties"]),
                "requires_extraction_review": bool(claim["issues"] or claim["uncertainty"] or extraction["status"] == "needs_review"),
                "human_extraction_review_pending": source_review["reviewed"].strip().lower() not in {"true", "yes", "1"},
                "source_development_review": review_fields,
                "warning": "Structure and exact span matching do not establish faithfulness, atomicity or truth."}
    hashes = {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in paths}
    hashes.update(recovery["source_sha256"])
    return claims, flags, frozen, protocol, hashes


def freeze_manifest(claims, frozen, protocol, source_hashes, settings):
    root = artifact_path(settings["output_root"])
    model = replace(configuration(frozen["generation"], api_key=""), max_output_tokens=settings["max_output_tokens"])
    manifest = {"version": VERSION, "parent_protocol_id": protocol["protocol_id"],
                "claim_ids": [c["claim_id"] for c in claims], "scope": "development only; no evaluation or revision",
                "source_sha256": source_hashes, "settings": settings, "model_settings": model.public_settings(),
                "prompt_sha256": canonical_hash({"version": VERSION, "system": SYSTEM_PROMPT}),
                "retrieval": {"method": "semantic", "top_k": 3, "embedding": frozen["embedding_model"],
                              "corpus_sha256": frozen["dataset"]["corpus_sha256"]},
                "code_sha256": {p: file_sha256(ROOT / p) for p in (
                    "cs388/verification.py", "cs388/experiments/run_verification.py", "cs388/step3_v1/config.json")}}
    manifest["run_id"] = "verification_" + canonical_hash(manifest)
    run_root = artifact_path(root / manifest["run_id"])
    path = run_root / "manifest.json"
    manifest["frozen_at_utc"] = (json.loads(path.read_text())["frozen_at_utc"] if path.exists()
                                  else datetime.now(timezone.utc).isoformat())
    write_once(path, manifest)
    write_once(run_root / "prompt.json", {"version": VERSION, "system_prompt": SYSTEM_PROMPT})
    return manifest, run_root


def write_review(path, records):
    path = artifact_path(path)
    fields = ["claim_id", "parent_answer_id", "question_id", "claim_text", "verification_id",
              "extraction_review_json", "retrieved_evidence_json", "status", "predicted_label",
              "citations_json", "explanation", "uncertainty_reason", "error_json"] + HUMAN_FIELDS
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError("Unexpected verification worksheet schema.")
            for row in reader:
                if row["claim_id"] in previous:
                    raise ValueError("Duplicate review claim.")
                previous[row["claim_id"]] = row
    output = []
    for record in records:
        item = {k: record[k] for k in ("claim_id", "parent_answer_id", "question_id", "claim_text", "verification_id", "status")}
        item.update(extraction_review_json=json.dumps(record["extraction_review"], ensure_ascii=False, sort_keys=True),
                    retrieved_evidence_json=json.dumps(record["evidence"], ensure_ascii=False, sort_keys=True),
                    predicted_label=record["label"] or "", citations_json=json.dumps(record["citations"], ensure_ascii=False, sort_keys=True),
                    explanation=record["explanation"] or "", uncertainty_reason=record["uncertainty_reason"] or "",
                    error_json=json.dumps(record["error"], sort_keys=True))
        old = previous.get(record["claim_id"])
        if old and any(old[k] != str(item[k]) for k in fields if k not in HUMAN_FIELDS):
            raise ValueError("Worksheet claim, evidence or prediction changed; refusing reassociation.")
        item.update({k: old[k] if old else "" for k in HUMAN_FIELDS})
        output.append(item)
    if previous and set(previous) != {r["claim_id"] for r in records}:
        raise ValueError("Worksheet claim set changed.")
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != stream.getvalue():
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(stream.getvalue())


def process_claims(claims, flags, corpus, client, run_root, *, retriever=None,
                   retriever_factory=None, dry_run=True, max_output_tokens=1536):
    """Reusable core with injected clients/retrieval for offline tests."""
    run_root = artifact_path(run_root)
    output = run_root / ("dry_run" if dry_run else "pilot")
    records = []
    for index, claim in enumerate(claims, 1):
        cid = claim["claim_id"]
        record_path, evidence_path = output / "records" / f"{cid}.json", run_root / "evidence" / f"{cid}.json"
        if record_path.exists():
            record = verify_record(json.loads(record_path.read_text(encoding="utf-8")))
            if record["source_claim_sha256"] != canonical_hash(claim):
                raise ValueError("Original claim changed since verification.")
            if record["extraction_review"] != flags[cid]:
                raise ValueError("Extraction review metadata changed.")
        else:
            try:
                if evidence_path.exists():
                    evidence = verify_record(json.loads(evidence_path.read_text(encoding="utf-8")))
                    if (evidence["claim_id"] != cid or evidence["query"] != claim["claim_text"]
                            or evidence["corpus_sha256"] != corpus.sha256):
                        raise ValueError("Stored evidence identity changed.")
                    passages = evidence["passages"]
                else:
                    if retriever is None:
                        retriever = retriever_factory()
                    passages = retriever.retrieve(claim["claim_text"], top_k=3)
                evidence_records(passages)
                if len(passages) != 3 or any(p["text"] != corpus.get_text(p["passage_id"]) for p in passages):
                    raise ValueError("Claim retrieval must return three exact corpus passages.")
                evidence = seal_record({"claim_id": cid, "query": claim["claim_text"],
                                        "corpus_sha256": corpus.sha256, "passages": passages})
                write_once(evidence_path, evidence)
            except (ValueError, KeyError, OSError, RuntimeError):
                # Retrieval failures are not evidence of factual insufficiency.
                record = {"schema_version": "cs388-verification-records-v1", "record_type": "claim_verification",
                          **{k: claim[k] for k in ("claim_id", "parent_answer_id", "question_id", "experiment_id", "claim_text")},
                          "source_claim_sha256": canonical_hash(claim), "extraction_review": deepcopy(flags[cid]),
                          "status": "retrieval_error", "label": None, "explanation": None, "uncertainty_reason": None,
                          "citations": [], "error": {"type": "retrieval_failed_or_invalid_evidence"},
                          "llm": None, "evidence": [], "retrieval_latency_ms": None}
            else:
                record = verify_claim(claim, passages, client, extraction_review=flags[cid],
                                      max_output_tokens=max_output_tokens, dry_run=dry_run)
            record["verification_id"] = "verification_record_" + canonical_hash({
                "run": run_root.name, "claim_id": cid, "mode": output.name, "record": record})
            record = seal_record(record)
            write_once(record_path, record)
        records.append(record)
        print(f"{index}/{len(claims)} {cid} status={record['status']} label={record['label']}")
        if dry_run:
            print(json.dumps({"claim_id": cid, "planned_payload": (record["llm"] or {}).get("payload")}, ensure_ascii=False))
    write_jsonl_once(output / "verification_results.jsonl", records)
    write_review(output / "verification_review.csv", records)
    calls = [r["llm"] for r in records if r["llm"]]
    summary = {"version": VERSION, "mode": output.name, "claims": len(records),
               "statuses": dict(sorted(Counter(r["status"] for r in records).items())),
               "accepted_label_counts": {label: sum(r["status"] == "judged" and r["label"] == label for r in records) for label in sorted(LABELS)},
               "judgments_observed": not dry_run and any(r["status"] in {"judged", "uncertain"} for r in records),
               "claims_requiring_extraction_review": sum(r["extraction_review"]["requires_extraction_review"] for r in records),
               "claims_pending_human_extraction_review": sum(r["extraction_review"]["human_extraction_review_pending"] for r in records),
               "historical_recorded_request_attempts": sum(c["request_attempts"] for c in calls),
               "known_input_tokens": sum(c["input_tokens"] for c in calls if c["input_tokens"] is not None),
               "known_output_tokens": sum(c["output_tokens"] for c in calls if c["output_tokens"] is not None),
               "records_missing_token_usage": sum(c["input_tokens"] is None or c["output_tokens"] is None for c in calls),
               "evaluation_questions_executed": 0,
               "note": "Dry-run zeros are not observed labels. Usage/timings describe saved records, not new billing on resume. Quote matching validates provenance, not entailment or truth."}
    write_once(output / "summary.json", summary)
    return summary, output


def run_pilot(*, execute_api=False):
    claims, flags, frozen, protocol, hashes = load_inputs()
    settings = json.loads(STEP_CONFIG.read_text(encoding="utf-8"))
    if (settings["version"] != VERSION or settings["prompt_version"] != VERSION
            or settings["top_k"] != 3 or settings["retrieval_method"] != "semantic"):
        raise ValueError("Unexpected Step 3 configuration.")
    config = configuration(frozen["generation"])
    if execute_api:
        config.require_key()
    manifest, root = freeze_manifest(claims, frozen, protocol, hashes, settings)
    corpus = CorpusStore(ROOT / frozen["dataset"]["corpus_path"], frozen["dataset"]["corpus_sha256"])
    client = VerificationClient(config, root / "cache/claim_verification", execute_api=execute_api)
    retrieval_config = deepcopy(frozen)
    retrieval_config["artifacts"]["embedding_cache"] = str(root / "cache/embeddings")
    summary, output = process_claims(claims, flags, corpus, client, root,
                                    retriever_factory=lambda: ClaimRetriever(retrieval_config), dry_run=not execute_api,
                                    max_output_tokens=settings["max_output_tokens"])
    if any(file_sha256(ROOT / path) != digest for path, digest in hashes.items()):
        raise ValueError("Original pilot/recovery files changed during verification.")
    return summary, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["pilot"], default="pilot")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute-api", action="store_true", help="Explicit authorization for development-only paid calls")
    args = parser.parse_args()
    try:
        summary, output = run_pilot(execute_api=args.execute_api)
    except (ValueError, OSError, RuntimeError, PermissionError) as exc:
        parser.exit(1, f"Step 3 setup/integrity failure ({type(exc).__name__}); no raw provider error is printed.\n")
    print(json.dumps({"summary": summary, "output_dir": str(output)}, indent=2))
    return int(any(summary["statuses"].get(s, 0) for s in ("api_error", "truncated", "invalid_response", "retrieval_error")))


if __name__ == "__main__":
    raise SystemExit(main())
