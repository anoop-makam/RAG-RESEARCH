"""Development-only generation/extraction; no API calls without --execute-api."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from cs388.claims import extract_claims
from cs388.config import artifact_path, load_config
from cs388.data import NQDataset
from cs388.generation import generate_answer
from cs388.llm import StageLLM, configuration
from cs388.prompts import CLAIMS_VERSION, claim_messages
from cs388.protocol import freeze_protocol
from cs388.retrieval import ClaimRetriever
from cs388.schemas import seal_record, verify_record, write_once, write_jsonl_once

REVIEW_FIELDS = ["answer_addresses_question", "relevant_factual_content", "claims_atomic",
                 "extraction_added_content", "entities_dates_qualifiers_preserved", "important_claims_omitted",
                 "reviewer", "review_notes", "reviewed"]


def review_sheet(path, rows):
    """Keep human judgments blank initially and preserve them on resume."""
    path = artifact_path(path)
    fields = ["question_id", "question", "answer_id", "retrieved_passage_ids", "answer_text",
              "generation_status", "extraction_status", "claim_count", "claims_json"] + REVIEW_FIELDS
    existing = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError("Unexpected review worksheet schema.")
            for row in reader:
                if row["question_id"] in existing:
                    raise ValueError("Duplicate worksheet question.")
                existing[row["question_id"]] = row
    output = []
    for row in rows:
        answer, extraction = row["answer"], row["extraction"]
        item = {"question_id": row["question_id"], "question": row["question"],
                "answer_id": answer.get("answer_id") or "", "answer_text": answer.get("answer_text") or "",
                "retrieved_passage_ids": json.dumps(answer.get("retrieved_passage_ids", [])),
                "generation_status": answer["status"], "extraction_status": extraction["status"],
                "claim_count": "" if extraction["claim_count"] is None else extraction["claim_count"],
                "claims_json": json.dumps(extraction["claims"], ensure_ascii=False)}
        prior = existing.get(item["question_id"], {})
        if prior and prior.get("answer_id", "") != item["answer_id"]:
            raise ValueError("Worksheet answer lineage changed; refusing reassociation of reviews.")
        item.update({field: prior.get(field, "") for field in REVIEW_FIELDS})
        output.append(item)
    if existing and set(existing) != {row["question_id"] for row in output}:
        raise ValueError("Worksheet question set changed.")
    content = StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content.getvalue()
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        # Only this derived worksheet is mutable; original answer/claim records are not.
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)


def run_pilot(config=None, *, execute_api=False, retriever=None, client=None):
    config = load_config() if config is None else config
    dataset = NQDataset(config)
    protocol, selection = freeze_protocol(dataset)
    inputs = dataset.input_records(selection, "development")
    dry_run = not execute_api
    run_root = artifact_path(Path(config["artifacts"]["dry_run_root" if dry_run else "pilot_root"]) / protocol["protocol_id"])
    client = client if client is not None else StageLLM(configuration(config["generation"]),
                        config["artifacts"]["generation_cache"], execute_api=execute_api)
    rows, all_claims = [], []
    for index, item in enumerate(inputs):
        qid = item["cs388_question_id"]
        answer_path, extraction_path = run_root / "answers" / f"{qid}.json", run_root / "extractions" / f"{qid}.json"
        if answer_path.exists():
            answer = verify_record(json.loads(answer_path.read_text(encoding="utf-8")))
            if any(answer.get(k) != item[k] for k in item):
                raise ValueError("Stored answer lineage differs from frozen inputs.")
        else:
            try:
                if retriever is None:
                    retriever = ClaimRetriever(config)
                passages = retriever.retrieve(item["question"], top_k=config["retrieval"]["top_k"])
                if len(passages) != config["retrieval"]["top_k"]:
                    raise ValueError("Configured K differs from retrieval output.")
                for passage in passages:
                    if passage["text"] != dataset.corpus.get_text(passage["passage_id"]):
                        raise ValueError("Retrieved source mismatch.")
            except (ValueError, KeyError, OSError, RuntimeError):
                answer = {**item, "status": "error", "answer_id": None, "answer_text": None,
                          "retrieved_passage_ids": [], "error": {"type": "retrieval_failed"}, "llm": None}
            else:
                answer = generate_answer(item, passages, client,
                                         max_output_tokens=config["generation"]["max_output_tokens"], dry_run=dry_run)
            answer = seal_record(answer)
            write_once(answer_path, answer)
        if extraction_path.exists():
            extraction = verify_record(json.loads(extraction_path.read_text(encoding="utf-8")))
            if extraction.get("parent_answer_id") != answer.get("answer_id"):
                raise ValueError("Stored extraction lineage differs from frozen answer.")
        else:
            extraction = extract_claims(item, answer, client,
                                        max_output_tokens=config["extraction"]["max_output_tokens"])
            if dry_run:
                extraction["planned_prompt_only"] = client.complete(
                    stage="atomic_claim_extraction", prompt_version=CLAIMS_VERSION,
                    messages=claim_messages(item, "<INITIAL_ANSWER_NOT_GENERATED>"),
                    linkage={"question_id": item["question_id"], "template_only": True},
                    max_output_tokens=config["extraction"]["max_output_tokens"], dry_run=True)
            extraction = seal_record(extraction)
            write_once(extraction_path, extraction)
        row = {"question_id": item["question_id"], "question": item["question"],
               "answer": answer, "extraction": extraction}
        rows.append(row)
        all_claims.extend(extraction["claims"])
        print(f"{index + 1}/{len(inputs)} {item['question_id']} generation={answer['status']} extraction={extraction['status']}")
        if dry_run:
            print(json.dumps({"dry_run_only": True, "question_id": item["question_id"],
                              "generation_payload": (answer.get("llm") or {}).get("payload"),
                              "extraction_template_payload": extraction["planned_prompt_only"]["payload"]}, ensure_ascii=False))
    write_jsonl_once(run_root / "per_question.jsonl", rows)
    write_jsonl_once(run_root / "claims.jsonl", all_claims)
    review_sheet(run_root / "development_review.csv", rows)
    summary = {"protocol_id": protocol["protocol_id"], "mode": "dry_run" if dry_run else "api_pilot",
               "questions": len(rows), "evaluation_questions_executed": 0,
               "generation_statuses": {status: sum(r["answer"]["status"] == status for r in rows)
                                       for status in sorted({r["answer"]["status"] for r in rows})},
               "extraction_statuses": {status: sum(r["extraction"]["status"] == status for r in rows)
                                       for status in sorted({r["extraction"]["status"] for r in rows})},
               "claims": len(all_claims), "claims_observed": not dry_run,
               "retriever_setup_timings_ms": retriever.setup_timings_ms if retriever is not None else {},
               "note": "Dry-run placeholders are plans, not generated answers or observed zero-claim outcomes."}
    if (run_root / "summary.json").exists():
        # Preserve historical setup timings when resuming immutable originals.
        old = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
        summary["retriever_setup_timings_ms"] = old["retriever_setup_timings_ms"]
    write_once(run_root / "summary.json", summary)
    return summary, run_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["pilot"], default="pilot", help="Evaluation execution is unavailable in Step 2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Default: print/save planned prompts without API calls")
    mode.add_argument("--execute-api", action="store_true", help="Explicit authorization for a paid development-only API pilot")
    args = parser.parse_args()
    try:
        summary, root = run_pilot(execute_api=args.execute_api)
    except (ValueError, OSError, RuntimeError, PermissionError) as exc:
        # Never print raw provider bodies or credential-bearing exception messages.
        parser.exit(1, f"CS388 setup failed ({type(exc).__name__}); inspect configuration and immutable artifacts.\n")
    print(json.dumps({"summary": summary, "output_dir": str(root)}, indent=2))
    if summary["generation_statuses"].get("error", 0) or summary["extraction_statuses"].get("error", 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
