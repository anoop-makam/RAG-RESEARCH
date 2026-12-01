"""Strict extraction validation and lineage. No evidence judgments are made."""

import json
import re
import unicodedata

from src.generation import json_hash
from cs388.prompts import CLAIMS_VERSION, claim_messages
from cs388.schemas import SCHEMA_VERSION, model_input

CLAIM_FIELDS = {"claim_text", "source_span", "start", "end", "entities", "temporal_qualifiers",
                "decontextualization_notes", "uncertainty"}


class ExtractionError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ExtractionError("duplicate_json_key")
        result[key] = value
    return result


def validate_claims(text, answer, record):
    """Validate structure/spans and flag reported uncertainty; not factuality.

    Atomicity, omission and semantic faithfulness still require human review.
    Invalid/incomplete batches are rejected as a whole, not silently salvaged.
    """
    record = model_input(record)
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_object,
                            parse_constant=lambda _: (_ for _ in ()).throw(ExtractionError("invalid_json_constant")))
    except ExtractionError:
        raise
    except (ValueError, TypeError):
        raise ExtractionError("malformed_json") from None
    if not isinstance(parsed, dict) or set(parsed) != {"claims", "uncertainties", "complete"}:
        raise ExtractionError("invalid_extraction_schema")
    if parsed["complete"] is not True:
        raise ExtractionError("incomplete_extraction")
    if not isinstance(parsed["claims"], list) or not isinstance(parsed["uncertainties"], list):
        raise ExtractionError("invalid_extraction_schema")
    if any(not isinstance(s, str) or not s.strip() for s in parsed["uncertainties"]):
        raise ExtractionError("invalid_uncertainties")
    text_answer = answer["answer_text"]
    claims, seen = [], set()
    for order, claim in enumerate(parsed["claims"], 1):
        if not isinstance(claim, dict) or set(claim) != CLAIM_FIELDS:
            raise ExtractionError("invalid_claim_schema")
        value, span = claim["claim_text"], claim["source_span"]
        if any(not isinstance(s, str) or not s.strip() for s in (value, span)):
            raise ExtractionError("empty_claim_or_span")
        start, end = claim["start"], claim["end"]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text_answer)
                or text_answer[start:end] != span):
            raise ExtractionError("invalid_character_offsets")
        for field in ("entities", "temporal_qualifiers", "decontextualization_notes"):
            if not isinstance(claim[field], list) or any(not isinstance(s, str) or not s.strip() for s in claim[field]):
                raise ExtractionError("invalid_qualifier_schema")
        if not isinstance(claim["uncertainty"], str):
            raise ExtractionError("invalid_uncertainty")
        normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip(" .!?")
        if normalized in seen:
            raise ExtractionError("duplicate_claim")
        seen.add(normalized)
        issues = []
        if claim["uncertainty"].strip():
            issues.append("extractor_reported_uncertainty")
        for qualifier in claim["entities"] + claim["temporal_qualifiers"]:
            if (qualifier.casefold() not in (text_answer + " " + record["question"]).casefold()
                    or qualifier.casefold() not in value.casefold()):
                issues.append("qualifier_not_preserved_in_inputs_and_claim")
        numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", value))
        input_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", text_answer + " " + record["question"]))
        if numbers - input_numbers:
            issues.append("numeric_qualifier_added_or_changed")
        decontextualized = value != span
        if decontextualized and not claim["decontextualization_notes"]:
            issues.append("unexplained_decontextualization")
        identity = {"answer_id": answer["answer_id"], "order": order, "text": value,
                    "start": start, "end": end, "prompt_version": CLAIMS_VERSION}
        claims.append({"schema_version": SCHEMA_VERSION, "record_type": "atomic_claim",
                       "experiment_id": record["experiment_id"], "question_id": record["question_id"],
                       "cs388_question_id": record["cs388_question_id"],
                       "claim_id": "cs388_c_" + json_hash(identity), "parent_answer_id": answer["answer_id"],
                       "claim_text": value, "original_span": span, "start": start, "end": end,
                       "claim_order": order, "entities": claim["entities"],
                       "temporal_qualifiers": claim["temporal_qualifiers"],
                       "decontextualized": decontextualized,
                       "decontextualization_notes": claim["decontextualization_notes"],
                       "uncertainty": claim["uncertainty"], "issues": sorted(set(issues)),
                       "extraction_prompt_version": CLAIMS_VERSION,
                       "extraction_status": "needs_review" if issues or parsed["uncertainties"] else "validated_structure"})
    return claims, parsed["uncertainties"]


def extract_claims(record, answer, client, *, max_output_tokens=2048):
    record = model_input(record)
    if any(answer.get(k) != record[k] for k in ("experiment_id", "question_id", "cs388_question_id")):
        raise ValueError("Answer and question lineage differ.")
    result = {"schema_version": SCHEMA_VERSION, "record_type": "claim_extraction",
              **record, "parent_answer_id": answer.get("answer_id"), "status": "blocked_no_initial_answer",
              "claims": [], "claim_count": None, "uncertainties": [], "error": None,
              "prompt_version": CLAIMS_VERSION, "llm": None}
    if answer["status"] != "completed" or not answer.get("answer_text") or not answer.get("answer_id"):
        return result
    if answer["answer_text"].strip().casefold().rstrip(".!?") in {"insufficient evidence", "i don't know", "i do not know"}:
        result.update(status="skipped_abstention", claim_count=0)
        return result
    call = client.complete(stage="atomic_claim_extraction", prompt_version=CLAIMS_VERSION,
                           messages=claim_messages(record, answer["answer_text"]),
                           linkage={"experiment_id": record["experiment_id"], "question_id": record["question_id"],
                                    "cs388_question_id": record["cs388_question_id"], "answer_id": answer["answer_id"]},
                           max_output_tokens=max_output_tokens)
    result["llm"] = call
    if call["status"] != "completed":
        result.update(status="error", error=call["error"])
        return result
    try:
        claims, uncertainties = validate_claims(call["text"], answer, record)
    except ExtractionError as exc:
        result.update(status="error", error={"type": exc.code, "retryable": False})
        return result
    needs_review = bool(uncertainties) or any(c["extraction_status"] == "needs_review" for c in claims)
    result.update(status="needs_review" if needs_review else "validated_structure",
                  claims=claims, claim_count=len(claims), uncertainties=uncertainties)
    return result
