"""Step 4 pilot: pair ten frozen original answers with selective revisions."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from dataclasses import replace
from datetime import datetime, timezone
from io import StringIO
import json

from cs388.config import ROOT, artifact_path
from cs388.data import canonical_hash, file_sha256
from cs388.experiments.run_verification import load_inputs as load_verification_inputs
from cs388.llm import configuration
from cs388.revision import VERSION, SYSTEM_PROMPT, RevisionClient, revise_answer, revision_input_hash
from cs388.schemas import seal_record, verify_record, write_once, write_jsonl_once

CONFIG_PATH = ROOT / "cs388/step4_v1/config.json"
CLAIM_HUMAN_FIELDS = ["human_extraction_faithfulness", "human_evidence_support", "human_factuality",
                      "human_citation_adequacy", "reviewer", "reviewer_notes", "review_status"]
ANSWER_HUMAN_FIELDS = ["human_original_factuality", "human_revised_factuality", "human_false_correction",
                       "human_claim_coverage", "human_new_claims_verified", "reviewer", "reviewer_notes", "review_status"]


def _reviews(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {r["claim_id"]: r for r in rows}


def load_inputs():
    claims, _, frozen, protocol, hashes = load_verification_inputs()
    step3_root = ROOT / "cs388/results/verification/cs388-claim-verification-v1"
    live = list(step3_root.glob("verification_*/pilot/verification_results.jsonl"))
    if len(live) != 1:
        raise ValueError("Step 4 v1 expects exactly one original live Step 3 pilot.")
    run_id = live[0].parent.parent.name
    recovery_root = ROOT / "cs388/results/verification_recovery/cs388-step3-validation-recovery-v1" / run_id
    recovery_manifest_path = recovery_root / "manifest.json"
    recovery_manifest = json.loads(recovery_manifest_path.read_text(encoding="utf-8"))
    for path, digest in {**recovery_manifest["source_sha256"], **recovery_manifest["code_sha256"]}.items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError("Original Step 3/recovery provenance changed.")
    hashes.update(recovery_manifest["source_sha256"])
    paths = [live[0], recovery_manifest_path, recovery_root / "recovered_verification_results.jsonl",
             recovery_root / "verification_review.csv"]
    hashes.update({p.relative_to(ROOT).as_posix(): file_sha256(p) for p in paths})
    original_v = {r["claim_id"]: verify_record(r) for r in map(json.loads, paths[0].read_text().splitlines())}
    derived_v = {r["claim_id"]: verify_record(r) for r in map(json.loads, paths[2].read_text().splitlines())}
    if len(original_v) != 21 or set(original_v) != set(derived_v) or set(original_v) != {c["claim_id"] for c in claims}:
        raise ValueError("Expected the same 21 original and recovered verification claims.")
    prior_reviews = _reviews(paths[3])
    if set(prior_reviews) != set(derived_v):
        raise ValueError("Recovered review worksheet claim set differs.")
    model_v, review_context = {}, {}
    for cid, derived in derived_v.items():
        original = original_v[cid]
        if (derived["original_verification"]["record_sha256"] != original["record_sha256"]
                or derived["claim_text"] != original["claim_text"]
                or derived["parent_answer_id"] != original["parent_answer_id"]):
            raise ValueError("Verification recovery lineage mismatch.")
        model_v[cid] = {"claim_id": cid, "original_status": original["status"], "original_label": original["label"],
                        "processing_status": derived["status"], "effective_label": derived["label"],
                        "verification_id": original["verification_id"], "derived_record_id": derived["record_sha256"],
                        "explanation": derived["explanation"] or derived["unresolved_reason"],
                        "evidence": deepcopy(derived["evidence"]), "citations": deepcopy(derived["citations"])}
        review_context[cid] = {"claim_text": derived["claim_text"],
                               "original_model_status": original["status"], "original_model_label": original["label"],
                               "derived_processing_status": derived["status"], "recovered_model_label": derived["label"],
                               "support_review_flags": deepcopy(derived["support_review"]),
                               "extraction_review_flags": deepcopy(derived["extraction_review"]),
                               "evidence": deepcopy(derived["evidence"]), "citations": deepcopy(derived["citations"]),
                               "unresolved_quote_context": deepcopy(derived["quotation_recovery"]),
                               "prior_independent_review": {k: v for k, v in prior_reviews[cid].items()
                                   if k in {"human_label", "quote_alignment_acceptable", "full_claim_supported",
                                            "external_factual_truth", "reviewer", "review_notes", "reviewed"}}}
    parent = ROOT / "cs388/results/span_alignment/cs388-exact-span-alignment-v1" / protocol["protocol_id"]
    rows = [json.loads(s) for s in (parent / "per_question.jsonl").read_text().splitlines()]
    by_qid = {r["question_id"]: r for r in rows}
    bundles = []
    for qid in protocol["selection"]["development_question_ids"]:
        row = by_qid[qid]
        answer = verify_record(row["answer"])
        verify_record(row["extraction"])
        original_path = ROOT / "cs388/results/pilot" / protocol["protocol_id"] / "answers" / (answer["cs388_question_id"] + ".json")
        if json.loads(original_path.read_text()) != answer:
            raise ValueError("Original Step 2 answer differs from recovered parent.")
        answer_claims = row["extraction"]["claims"]
        if any(derived_v[c["claim_id"]]["parent_answer_id"] != answer["answer_id"] for c in answer_claims):
            raise ValueError("Claim-to-answer lineage mismatch.")
        bundles.append({"question": row["question"], "original": {k: answer[k] for k in ("answer_id", "answer_text", "question_id")},
                        "claims": deepcopy(answer_claims), "verifications": {c["claim_id"]: model_v[c["claim_id"]] for c in answer_claims}})
    if len(bundles) != 10 or sum(len(b["claims"]) for b in bundles) != 21:
        raise ValueError("Step 4 v1 requires ten original pilot answers and 21 unchanged claims.")
    return bundles, review_context, frozen, hashes


def write_review_csv(path, rows, id_field, human_fields):
    """Create independent annotation fields, preserve user entries on resume."""
    path = artifact_path(path)
    if not rows:
        raise ValueError("Review rows must not be empty.")
    fields = list(rows[0]) + human_fields
    previous = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError("Review schema changed.")
            for old in reader:
                if old[id_field] in previous:
                    raise ValueError("Duplicate review identity.")
                previous[old[id_field]] = old
    output = []
    for row in rows:
        old = previous.get(str(row[id_field]), {})
        normalized = {k: str(v) for k, v in row.items()}
        if old and any(old[k] != v for k, v in normalized.items()):
            raise ValueError("Review source/prediction changed; refusing reassociation.")
        normalized.update({k: old.get(k, "") for k in human_fields})
        output.append(normalized)
    if previous and set(previous) != {str(r[id_field]) for r in rows}:
        raise ValueError("Review identity set changed.")
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != stream.getvalue():
        with path.open("w", newline="", encoding="utf-8") as handle:
            handle.write(stream.getvalue())


def freeze_protocol(bundles, frozen, hashes, settings):
    manifest = {"version": VERSION, "scope": "ten existing development answers only",
                "original_answer_ids": [b["original"]["answer_id"] for b in bundles], "source_sha256": hashes,
                "settings": settings, "model_settings": replace(configuration(frozen["generation"], api_key=""),
                    max_output_tokens=settings["max_output_tokens"]).public_settings(),
                "prompt_sha256": canonical_hash({"version": VERSION, "system_prompt": SYSTEM_PROMPT}),
                "code_sha256": {p: file_sha256(ROOT / p) for p in (
                    "cs388/revision.py", "cs388/experiments/run_revision.py", "cs388/step4_v1/config.json")}}
    manifest["run_id"] = "revision_protocol_" + canonical_hash(manifest)
    root = artifact_path(ROOT / settings["output_root"] / manifest["run_id"])
    path = root / "manifest.json"
    manifest["frozen_at_utc"] = json.loads(path.read_text())["frozen_at_utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    write_once(path, manifest)
    write_once(root / "prompt.json", {"version": VERSION, "system_prompt": SYSTEM_PROMPT})
    return root


def process_pilot(bundles, client, settings, root, *, dry_run=True):
    output = artifact_path(root) / ("dry_run" if dry_run else "pilot")
    records = []
    for index, bundle in enumerate(bundles, 1):
        path = output / "records" / (bundle["original"]["answer_id"] + ".json")
        if path.exists():
            record = verify_record(json.loads(path.read_text()))
            if record["original_answer_id"] != bundle["original"]["answer_id"] or record["original_text"] != bundle["original"]["answer_text"]:
                raise ValueError("Stored original answer changed.")
            if record["original_input_sha256"] != revision_input_hash(bundle["question"], bundle["original"], bundle["claims"], bundle["verifications"]):
                raise ValueError("Stored revision model inputs changed.")
        else:
            record = revise_answer(bundle["question"], bundle["original"], bundle["claims"],
                                   bundle["verifications"], client, settings, dry_run=dry_run)
            write_once(path, record)
        records.append(record)
        print(f"{index + 1}/{len(bundles)} {record['original_answer_id']} {record['status']}")
        if record["status"] == "dry_run_pending_revision":
            print(json.dumps({"planned_payload": record["llm"]["payload"]}, ensure_ascii=False))
    write_jsonl_once(output / "before_after_pairs.jsonl", records)
    answer_rows = [{"original_answer_id": r["original_answer_id"], "revised_answer_id": r["revised_answer_id"] or "",
                    "question": r["question"], "original_text": r["original_text"], "revised_text": r["revised_text"] if r["revised_text"] is not None else "",
                    "status": r["status"], "trace_json": json.dumps(r["claim_trace"], ensure_ascii=False, sort_keys=True),
                    "new_claims_json": json.dumps(r["new_claims"], ensure_ascii=False, sort_keys=True),
                    "error_json": json.dumps(r["error"], sort_keys=True)} for r in records]
    write_review_csv(output / "before_after_review.csv", answer_rows, "original_answer_id", ANSWER_HUMAN_FIELDS)
    calls = [r["llm"] for r in records if r["llm"]]
    summary = {"version": VERSION, "mode": output.name, "pilot_answers": len(records),
               "answers_with_actionable_model_outcomes": sum(bool(r["plan"]["actionable_claim_ids"]) for r in records),
               "answers_eligible_for_revision_api": sum(r["plan"]["requires_api"] for r in records),
               "answers_preserved_unchanged": sum(r["status"] == "preserved_unchanged" for r in records),
               "answer_statuses": dict(Counter(r["status"] for r in records)),
               "claim_trace_counts": dict(Counter(t["action"] for r in records for t in r["claim_trace"])),
               "new_factual_claim_candidates": sum(len(r["new_claims"]) for r in records),
               "historical_request_attempts_in_records": sum(c["request_attempts"] for c in calls),
               "actual_revision_requests_recorded": sum(c["new_request_attempts"] for c in calls),
               "known_input_tokens": sum(c["input_tokens"] for c in calls if c["input_tokens"] is not None),
               "known_output_tokens": sum(c["output_tokens"] for c in calls if c["output_tokens"] is not None),
               "records_missing_usage": sum(c["input_tokens"] is None or c["output_tokens"] is None for c in calls),
               "evaluation_questions_executed": 0, "factuality_improvement_measured": False,
               "note": "Dry-run pending text is null, not a generated revision. Usage describes original saved records, not new billing on resume."}
    write_once(output / "summary.json", summary)
    return summary, output


def run_pilot(*, execute_api=False):
    bundles, review_context, frozen, hashes = load_inputs()
    settings = json.loads(CONFIG_PATH.read_text())
    if settings["version"] != VERSION or settings["prompt_version"] != VERSION or settings["max_decision_requests_per_answer"] != 1:
        raise ValueError("Unexpected Step 4 protocol.")
    config = configuration(frozen["generation"])
    if replace(config, max_output_tokens=settings["max_output_tokens"]).public_settings() != settings["model_settings"]:
        raise ValueError("Step 4 settings must match the declared frozen-model configuration.")
    if execute_api:
        config.require_key()
    root = freeze_protocol(bundles, frozen, hashes, settings)
    # Independent annotation data are never passed to process_pilot or the client.
    claim_rows = [{"claim_id": cid, "claim_text": c["claim_text"], "original_model_status": c["original_model_status"],
                   "original_model_label": c["original_model_label"] or "", "derived_processing_status": c["derived_processing_status"],
                   "recovered_model_label": c["recovered_model_label"] or "",
                   "source_context_json": json.dumps(c, ensure_ascii=False, sort_keys=True)} for cid, c in review_context.items()]
    write_review_csv(root / "independent_claim_review.csv", claim_rows, "claim_id", CLAIM_HUMAN_FIELDS)
    client = RevisionClient(config, root / "cache/selective_revision", execute_api=execute_api)
    summary, output = process_pilot(bundles, client, settings, root, dry_run=not execute_api)
    if any(file_sha256(ROOT / p) != h for p, h in hashes.items()):
        raise ValueError("Original research sources changed during revision.")
    return summary, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["pilot"], default="pilot")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-api", action="store_true")
    args = parser.parse_args()
    try:
        summary, output = run_pilot(execute_api=args.execute_api)
    except (ValueError, OSError, RuntimeError, PermissionError) as exc:
        parser.exit(1, f"Step 4 setup/integrity failure ({type(exc).__name__}); inspect frozen inputs/configuration.\n")
    print(json.dumps({"summary": summary, "output_dir": str(output)}, indent=2))
    return int(any(summary["answer_statuses"].get(s, 0) for s in ("api_error", "truncated", "invalid_response")))


if __name__ == "__main__":
    raise SystemExit(main())
