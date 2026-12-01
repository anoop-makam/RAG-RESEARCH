"""Offline Step 3 validation recovery; originals and predictions are immutable."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path

from cs388.config import ROOT, artifact_path
from cs388.data import file_sha256, canonical_hash
from cs388.schemas import seal_record, verify_record, write_once, write_jsonl_once
from cs388.verification import validate_judgment, VerificationError
from cs388.verification_recovery import (VERSION, align_quote, ellipsis_review_candidate,
                                         recover_json, support_review_flags)

BASE = ROOT / "cs388/results/verification_recovery" / VERSION
HUMAN_FIELDS = ["human_label", "quote_alignment_acceptable", "full_claim_supported",
                "external_factual_truth", "reviewer", "review_notes", "reviewed"]


def recover_record(original):
    """Return an explicit derivation, never mutate a judgment/claim or relabel it."""
    original = deepcopy(original)
    api = original.get("llm") or {}
    result = {"schema_version": "cs388-verification-recovery-records-v1", "version": VERSION,
              "record_type": "derived_verification_recovery",
              **{k: original[k] for k in ("claim_id", "claim_text", "parent_answer_id", "question_id")},
              "original_verification": {k: original.get(k) for k in (
                  "verification_id", "status", "label", "error", "citations", "record_sha256")},
              "original_response": {"raw_text": api.get("text"), "finish_reason": api.get("finish_reason"),
                                    "input_tokens": api.get("input_tokens"), "output_tokens": api.get("output_tokens"),
                                    "cache_key": api.get("cache_key"), "response_id": api.get("response_id")},
              "evidence": deepcopy(original["evidence"]), "extraction_review": deepcopy(original["extraction_review"]),
              "status": "unresolved", "label": None, "raw_model_proposed_label": None,
              "explanation": None, "citations": [], "uncertainty_reason": None,
              "json_recovery": None, "quotation_recovery": [], "unresolved_reason": None,
              "support_review": support_review_flags(original), "api_calls_during_recovery": 0}
    if original["status"] in {"judged", "uncertain"}:
        result.update(status="unchanged_judgment", label=original["label"],
                      raw_model_proposed_label=original["label"], explanation=original["explanation"],
                      citations=deepcopy(original["citations"]), uncertainty_reason=original["uncertainty_reason"])
        return seal_record(result)
    if (original["status"] != "invalid_response" or api.get("status") != "completed"
            or api.get("truncated") or api.get("finish_reason") not in {"stop", "end_turn", "stop_sequence"}):
        result["unresolved_reason"] = "not_a_complete_invalid_verification_response"
        return seal_record(result)
    parsed = recover_json(api.get("text"))
    result["json_recovery"] = {k: v for k, v in parsed.items() if k != "parsed"}
    if parsed["status"] == "unresolved":
        result["unresolved_reason"] = parsed["reason"]
        return seal_record(result)
    judgment = parsed["parsed"]
    if not isinstance(judgment, dict) or not isinstance(judgment.get("citations"), list):
        result["unresolved_reason"] = "invalid_original_judgment_schema"
        return seal_record(result)
    # Informational only; never confused with a pipeline-accepted label.
    result["raw_model_proposed_label"] = judgment.get("label")
    corrected = deepcopy(judgment)
    by_id = {p["passage_id"]: p for p in original["evidence"]}
    unresolved = False
    for index, citation in enumerate(judgment["citations"]):
        if (not isinstance(citation, dict) or not isinstance(citation.get("passage_id"), str)
                or citation["passage_id"] not in by_id or not isinstance(citation.get("quote"), str)):
            unresolved = True
            result["quotation_recovery"].append({"citation_index": index, "status": "unresolved",
                                                  "reason": "invalid_citation_or_unretrieved_passage"})
            continue
        passage = by_id[citation["passage_id"]]
        alignment = align_quote(citation["quote"], passage["text"])
        alignment.update(citation_index=index, passage_id=passage["passage_id"], rank=passage["rank"],
                         relation=citation.get("relation"))
        if alignment["status"] == "unresolved":
            unresolved = True
            alignment["source_context_candidate"] = ellipsis_review_candidate(citation["quote"], passage["text"])
        else:
            corrected["citations"][index]["quote"] = alignment["recovered_quote"]
        result["quotation_recovery"].append(alignment)
    if unresolved:
        result["unresolved_reason"] = "one_or_more_quotations_not_conservatively_recoverable"
        return seal_record(result)
    try:
        validated = validate_judgment(json.dumps(corrected, ensure_ascii=False), original["evidence"])
    except VerificationError as exc:
        result["unresolved_reason"] = exc.code
        return seal_record(result)
    # Only citation formatting may differ; all substantive model output is retained.
    if any(validated[k] != judgment[k] for k in ("label", "uncertain", "uncertainty_reason", "explanation")):
        raise ValueError("Recovery must not change judgment meaning.")
    result.update(status="recovered_judgment", label=validated["label"], explanation=validated["explanation"],
                  citations=validated["citations"], uncertainty_reason=validated["uncertainty_reason"])
    return seal_record(result)


def write_review(path, records, prior_reviews):
    path = artifact_path(path)
    fields = ["claim_id", "claim_text", "parent_answer_id", "original_status", "original_label",
              "raw_model_proposed_label", "derived_status", "derived_label", "original_citations_json",
              "derived_citations_json", "quotation_recovery_json", "retrieved_evidence_json",
              "support_review_json", "extraction_review_json", "prior_human_review_json"] + HUMAN_FIELDS
    old_rows = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError("Unexpected recovery review schema.")
            for row in reader:
                if row["claim_id"] in old_rows:
                    raise ValueError("Duplicate recovery review row.")
                old_rows[row["claim_id"]] = row
    rows = []
    for record in records:
        old = record["original_verification"]
        row = {"claim_id": record["claim_id"], "claim_text": record["claim_text"],
               "parent_answer_id": record["parent_answer_id"], "original_status": old["status"],
               "original_label": old["label"] or "", "raw_model_proposed_label": record["raw_model_proposed_label"] or "",
               "derived_status": record["status"], "derived_label": record["label"] or ""}
        for field, value in {
            "original_citations_json": old["citations"], "derived_citations_json": record["citations"],
            "quotation_recovery_json": record["quotation_recovery"], "retrieved_evidence_json": record["evidence"],
            "support_review_json": record["support_review"], "extraction_review_json": record["extraction_review"],
            "prior_human_review_json": prior_reviews.get(record["claim_id"], {})}.items():
            row[field] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        previous = old_rows.get(record["claim_id"], {})
        if previous and any(row[k] != previous[k] for k in fields if k not in HUMAN_FIELDS):
            raise ValueError("Recovery review identity or evidence changed.")
        row.update({k: previous.get(k, "") for k in HUMAN_FIELDS})
        rows.append(row)
    if old_rows and set(old_rows) != {r["claim_id"] for r in records}:
        raise ValueError("Recovery review claim set changed.")
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != buffer.getvalue():
        with path.open("w", newline="", encoding="utf-8") as handle:
            handle.write(buffer.getvalue())


def recover(source_run):
    source_run = artifact_path(source_run)
    source_manifest = source_run / "manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source_run.name != manifest["run_id"] or len(manifest["claim_ids"]) != 21:
        raise ValueError("Expected the 21-claim Step 3 development run.")
    for relative, digest in manifest["code_sha256"].items():
        if file_sha256(ROOT / relative) != digest:
            raise ValueError("Original Step 3 implementation changed.")
    for relative, digest in manifest["source_sha256"].items():
        if file_sha256(ROOT / relative) != digest:
            raise ValueError("Frozen Step 3 source changed.")
    source_hashes = {source_manifest.relative_to(ROOT).as_posix(): file_sha256(source_manifest)}
    results_path = source_run / "pilot/verification_results.jsonl"
    review_path = source_run / "pilot/verification_review.csv"
    summary_path = source_run / "pilot/summary.json"
    for path in (results_path, review_path, summary_path):
        source_hashes[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    originals = [verify_record(json.loads(s)) for s in results_path.read_text(encoding="utf-8").splitlines()]
    if len(originals) != 21 or {r["claim_id"] for r in originals} != set(manifest["claim_ids"]):
        raise ValueError("Original judgment claim set differs.")
    with review_path.open(newline="", encoding="utf-8") as handle:
        prior_rows = list(csv.DictReader(handle))
    if len(prior_rows) != 21 or {r["claim_id"] for r in prior_rows} != set(manifest["claim_ids"]):
        raise ValueError("Original worksheet claim set differs.")
    prior_reviews = {r["claim_id"]: {k: v for k, v in r.items() if k in {
        "human_label", "human_uncertain", "quotes_support_judgment", "extraction_faithful",
        "entity_and_time_scope_correct", "reviewer", "review_notes", "reviewed"}} for r in prior_rows}
    output = artifact_path(BASE / manifest["run_id"])
    derived, diagnostics = [], []
    for record in originals:
        path = source_run / "pilot/records" / (record["claim_id"] + ".json")
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError("Original JSONL and per-claim record differ.")
        source_hashes[path.relative_to(ROOT).as_posix()] = file_sha256(path)
        api = record.get("llm") or {}
        cache = source_run / "cache/claim_verification/atomic_claim_extraction" / (api["cache_key"] + ".json")
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if any(cached.get(k) != api.get(k) for k in ("text", "cache_key", "payload", "finish_reason", "input_tokens", "output_tokens", "response_id")):
            raise ValueError("Original API response/cache mismatch.")
        source_hashes[cache.relative_to(ROOT).as_posix()] = file_sha256(cache)
        recovered = recover_record(record)
        write_once(output / "records" / path.name, recovered)
        derived.append(recovered)
        if record["status"] == "invalid_response":
            diagnostic = {"claim_id": record["claim_id"], "claim_text": record["claim_text"],
                          "original_error": record["error"], "original_api_response": recovered["original_response"],
                          "raw_response_matches_cache": True, "cache_path": cache.relative_to(ROOT).as_posix(),
                          "retrieved_evidence": record["evidence"], "json_recovery": recovered["json_recovery"],
                          "quotation_recovery": recovered["quotation_recovery"], "derived_status": recovered["status"],
                          "unresolved_reason": recovered["unresolved_reason"]}
            write_once(output / "diagnostics" / path.name, diagnostic)
            diagnostics.append(diagnostic)
    write_jsonl_once(output / "recovered_verification_results.jsonl", derived)
    write_jsonl_once(output / "invalid_response_diagnostics.jsonl", diagnostics)
    write_review(output / "verification_review.csv", derived, prior_reviews)
    invalid_ids = {r["claim_id"] for r in originals if r["status"] == "invalid_response"}
    summary = {"version": VERSION, "original_claims": len(originals),
               "original_statuses": dict(Counter(r["status"] for r in originals)),
               "derived_statuses": dict(Counter(r["status"] for r in derived)),
               "recovered_claim_ids": [r["claim_id"] for r in derived if r["claim_id"] in invalid_ids and r["status"] == "recovered_judgment"],
               "unresolved_claim_ids": [r["claim_id"] for r in derived if r["status"] == "unresolved"],
               "derived_model_label_counts": dict(Counter(r["label"] for r in derived if r["label"] is not None)),
               "targeted_support_review_claim_ids": [r["claim_id"] for r in derived if r["support_review"]["requires_targeted_support_review"]],
               "new_api_calls": 0, "evaluation_questions_executed": 0,
               "note": "Recovered representation is not new inference or proof of support; original statuses and labels remain unchanged."}
    write_once(output / "summary.json", summary)
    audit = {"version": VERSION, "source_run_id": manifest["run_id"], "source_sha256": source_hashes,
             "code_sha256": {p: file_sha256(ROOT / p) for p in (
                 "cs388/verification_recovery.py", "cs388/experiments/recover_verification.py")},
             "policy": {"formatting": "unique literal or narrowly normalized span only; preserve original quote",
                        "ellipsis": "unresolved; unique enclosing source context is review-only",
                        "json": "delete stray quote-value delimiter escapes only; no missing content insertion",
                        "labels": "preserve all model judgment values; no automatic support/factuality correction"}}
    audit["derivation_id"] = canonical_hash(audit)
    write_once(output / "manifest.json", audit)
    if any(file_sha256(ROOT / p) != digest for p, digest in source_hashes.items()):
        raise ValueError("Original response artifacts changed during recovery.")
    return summary, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    args = parser.parse_args()
    source = args.source_run
    if source is None:
        candidates = list((ROOT / "cs388/results/verification/cs388-claim-verification-v1").glob("verification_*/pilot/verification_results.jsonl"))
        if len(candidates) != 1:
            parser.error("Specify --source-run when there is not exactly one live pilot.")
        source = candidates[0].parent.parent
    summary, output = recover(source)
    print(json.dumps({"summary": summary, "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
