"""Initial, immutable factual answer records using retrieved sources only."""

from src.generation import json_hash
from cs388.prompts import ANSWER_VERSION, answer_messages
from cs388.schemas import SCHEMA_VERSION, model_input


def generate_answer(record, passages, client, *, max_output_tokens=256, dry_run=False):
    record = model_input(record)
    messages = answer_messages(record, passages)
    call = client.complete(stage="initial_answer", messages=messages, prompt_version=ANSWER_VERSION,
                           linkage={k: record[k] for k in ("experiment_id", "question_id", "cs388_question_id")},
                           max_output_tokens=max_output_tokens, dry_run=dry_run)
    text = call["text"] if call["status"] == "completed" else None
    answer_id = None if text is None else "cs388_a_" + json_hash({
        "question_id": record["question_id"], "request_cache_key": call["cache_key"], "text": text})
    return {"schema_version": SCHEMA_VERSION, "record_type": "initial_answer", **record,
            "answer_id": answer_id, "answer_text": text, "status": call["status"],
            "prompt_version": ANSWER_VERSION, "retrieval_method": "semantic", "top_k": len(passages),
            "retrieved_passage_ids": [p["passage_id"] for p in passages],
            "retrieval_latency_ms": passages[0].get("retrieval_latency_ms", 0.) if passages else 0.,
            "retrieval_ranking": [{k: p[k] for k in ("passage_id", "rank", "similarity_score") if k in p} for p in passages],
            "evidence_sha256": json_hash([{ "passage_id": p["passage_id"], "text": p["text"]} for p in passages]),
            "llm": call}
