"""Versioned, offline exact-span alignment of the saved development pilot.

Never edits raw outputs, frozen code, prompts or claim text. This is mechanical
postprocessing, not a new extraction, factual verifier or silent parser relaxation.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from cs388.claims import ExtractionError, validate_claims
from cs388.config import ROOT, artifact_path
from cs388.data import canonical_hash, file_sha256
from cs388.schemas import seal_record, verify_record, write_once, write_jsonl_once
from cs388.experiments.run_generation import review_sheet

VERSION = "cs388-exact-span-alignment-v1"


def align_spans(batch, answer_text):
    """Only repair coordinates of a uniquely occurring, literal quoted span.

    Repeated spans are allowed only if their original coordinates already match.
    No fuzzy matching, normalization, quote editing, or first-match guessing.
    """
    corrected = deepcopy(batch)
    logs = []
    if not isinstance(corrected, dict) or not isinstance(corrected.get("claims"), list):
        raise ValueError("Expected a structured claims list.")
    for order, claim in enumerate(corrected["claims"], 1):
        if not isinstance(claim, dict):
            raise ValueError("Claim must be an object.")
        span = claim.get("source_span")
        start, end = claim.get("start"), claim.get("end")
        log = {"claim_order": order, "model_start": start, "model_end": end,
               "aligned_start": None, "aligned_end": None, "status": None}
        if not isinstance(span, str) or not span.strip():
            log["status"] = "invalid_span"
        elif (type(start) is int and type(end) is int and 0 <= start < end <= len(answer_text)
              and answer_text[start:end] == span):
            log.update(status="original_offsets_valid", aligned_start=start, aligned_end=end)
        else:
            first = answer_text.find(span)
            second = answer_text.find(span, first + 1) if first >= 0 else -1
            if first < 0:
                log["status"] = "span_not_found"
            elif second >= 0:
                log["status"] = "ambiguous_repeated_span"
            else:
                claim["start"], claim["end"] = first, first + len(span)
                log.update(status="aligned_unique_exact_match", aligned_start=first, aligned_end=first + len(span))
        logs.append(log)
    complete = all(row["status"] in {"original_offsets_valid", "aligned_unique_exact_match"} for row in logs)
    return corrected, logs, complete


def recover(pilot_dir):
    pilot_dir = artifact_path(pilot_dir)
    protocol_path = ROOT / "cs388/data/protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if pilot_dir.name != protocol["protocol_id"] or pilot_dir.parent != ROOT / "cs388/results/pilot":
        raise ValueError("Recovery is restricted to this frozen development pilot.")
    for name, digest in protocol["code_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError("Frozen implementation has changed.")
    output = artifact_path(ROOT / "cs388/results/span_alignment" / VERSION / protocol["protocol_id"])
    rows, all_claims, source_hashes = [], [], {}
    expected = set(protocol["selection"]["development_question_ids"])
    seen = set()
    for path in sorted((pilot_dir / "extractions").glob("*.json")):
        answer_path = pilot_dir / "answers" / path.name
        original = verify_record(json.loads(path.read_text(encoding="utf-8")))
        answer = verify_record(json.loads(answer_path.read_text(encoding="utf-8")))
        qid = original["question_id"]
        if qid not in expected or qid in seen or answer["question_id"] != qid:
            raise ValueError("Unexpected/duplicate development question lineage.")
        seen.add(qid)
        if original["parent_answer_id"] != answer["answer_id"]:
            raise ValueError("Original answer/extraction lineage mismatch.")
        for source in (path, answer_path):
            source_hashes[source.relative_to(ROOT).as_posix()] = file_sha256(source)
        item = {k: original[k] for k in ("experiment_id", "cs388_question_id", "question_id", "question")}
        derived = {**item, "record_type": "aligned_claim_extraction", "postprocessing_version": VERSION,
                   "parent_answer_id": answer["answer_id"], "original_status": original["status"],
                   "original_error": original.get("error"), "status": original["status"],
                   "claims": [], "claim_count": original.get("claim_count"), "uncertainties": [],
                   "alignment_log": [], "error": None, "new_api_calls": 0}
        if original["status"] == "skipped_abstention":
            derived["claim_count"] = 0
        elif original["status"] not in {"error", "needs_review", "validated_structure"}:
            derived.update(status="unrecoverable", error={"type": "no_completed_extraction"})
        elif not original.get("llm") or original["llm"]["status"] != "completed":
            derived.update(status="unrecoverable", error={"type": "no_completed_api_text"})
        else:
            try:
                # Run strict existing JSON/schema validation too: json.loads here is
                # only for alignment, never an alternative acceptance parser.
                raw = original["llm"]["text"]
                batch = json.loads(raw)
                # Reject duplicate JSON keys/constants and structural problems using
                # the original validator. Only its specific offset error is eligible.
                try:
                    validate_claims(raw, answer, item)
                except ExtractionError as exc:
                    if exc.code != "invalid_character_offsets":
                        raise
                corrected, logs, complete = align_spans(batch, answer["answer_text"])
                derived["alignment_log"] = logs
                if not complete:
                    derived.update(status="unrecoverable", error={"type": "unresolved_span_alignment"}, claim_count=None)
                else:
                    claims, uncertainties = validate_claims(json.dumps(corrected, ensure_ascii=False), answer, item)
                    for claim, log in zip(claims, logs):
                        claim["postprocessing_version"] = VERSION
                        claim["span_alignment"] = log
                    needs_review = bool(uncertainties) or any(c["extraction_status"] == "needs_review" for c in claims)
                    derived.update(status="needs_review" if needs_review else "validated_structure",
                                   claims=claims, claim_count=len(claims), uncertainties=uncertainties)
            except (ValueError, TypeError, KeyError) as exc:
                derived.update(status="unrecoverable", claim_count=None,
                               error={"type": exc.code if isinstance(exc, ExtractionError) else "invalid_saved_extraction"})
        derived = seal_record(derived)
        write_once(output / "extractions" / path.name, derived)
        rows.append({"question_id": qid, "question": item["question"], "answer": answer, "extraction": derived})
        all_claims.extend(derived["claims"])
    if seen != expected:
        raise ValueError("Pilot is incomplete; expected all ten frozen development questions.")
    write_jsonl_once(output / "per_question.jsonl", rows)
    write_jsonl_once(output / "claims.jsonl", all_claims)
    review_sheet(output / "development_review.csv", rows)
    manifest = {"postprocessing_version": VERSION, "protocol_id": protocol["protocol_id"],
                "purpose": "Post-pilot mechanical offset alignment; not a new API extraction or factuality result.",
                "policy": "Preserve exact claim/quote text; correct offsets only for unique exact matches; reject ambiguity/missing spans.",
                "source_sha256": source_hashes,
                "processor_sha256": file_sha256(Path(__file__)),
                "original_protocol_sha256": file_sha256(protocol_path),
                "new_api_calls": 0, "questions": len(rows), "claims": len(all_claims),
                "statuses": {s: sum(r["extraction"]["status"] == s for r in rows)
                             for s in sorted({r["extraction"]["status"] for r in rows})},
                "corrected_offsets": sum(log["status"] == "aligned_unique_exact_match"
                                         for row in rows for log in row["extraction"]["alignment_log"])}
    manifest["derivation_id"] = canonical_hash(manifest)
    write_once(output / "manifest.json", manifest)
    if any(file_sha256(ROOT / path) != digest for path, digest in source_hashes.items()):
        raise ValueError("Original pilot artifacts changed during recovery.")
    return manifest, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path)
    args = parser.parse_args()
    protocol = json.loads((ROOT / "cs388/data/protocol_v1.json").read_text(encoding="utf-8"))
    source = args.pilot_dir or ROOT / "cs388/results/pilot" / protocol["protocol_id"]
    manifest, output = recover(source)
    print(json.dumps({"summary": {k: manifest[k] for k in ("questions", "claims", "statuses", "corrected_offsets", "new_api_calls")},
                      "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
