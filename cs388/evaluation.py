"""Independent human metrics and operational accounting; no API/model calls."""

from collections import Counter, defaultdict
import csv
from io import StringIO
import math
import random

from cs388.config import artifact_path

CLAIM_HUMAN = ["human_evidence_support", "human_factuality", "human_extraction_faithfulness",
               "human_citation_adequacy", "human_uncertainty", "reviewer", "reviewer_notes", "review_status"]
ANSWER_HUMAN = ["human_original_factuality", "human_revised_factuality", "human_original_addresses_question",
                "human_revised_addresses_question", "human_correct_information_removed", "human_new_errors_introduced",
                "human_quality_change", "human_original_complete", "human_revised_complete", "human_false_correction",
                "human_original_abstained", "human_revised_abstained", "human_extraction_complete",
                "human_uncertainty", "reviewer", "reviewer_notes", "review_status"]
FACT = {"correct": 1, "incorrect": 0, "partially_correct": 0}
SUPPORT = {"supported", "contradicted", "insufficient_evidence"}


def abstained(text):
    if not isinstance(text, str) or not text.strip():
        return None
    normalized = " ".join(text.strip().casefold().split()).rstrip(".!?")
    return normalized in {"insufficient evidence", "i don't know", "i do not know"}


def proportion(values, note=""):
    values = [v for v in values if v is not None]
    return {"value": sum(values) / len(values) if values else None,
            "numerator": sum(values) if values else None, "denominator": len(values),
            "available": bool(values), "note": note}


def mean_known(values):
    known = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    return {"value": sum(known) / len(known) if known else None, "observations": len(known)}


def paired_bootstrap(deltas, settings):
    n = len(deltas)
    result = {"paired_questions": n, "estimate": sum(deltas) / n if n else None,
              "ci_95": None, "resampling_unit": "question", "seed": settings["seed"],
              "iterations": settings["bootstrap_iterations"],
              "units": "Signed revised-minus-original proportion difference; multiply by 100 for percentage points."}
    if n < settings["minimum_paired_questions"]:
        result["note"] = "Too few independently annotated paired questions for the frozen bootstrap rule."
        return result
    rng = random.Random(settings["seed"])
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(settings["bootstrap_iterations"]))
    def quantile(q):
        position = (len(means) - 1) * q
        lower = int(position); fraction = position - lower
        return means[lower] * (1 - fraction) + means[min(lower + 1, len(means) - 1)] * fraction
    result["ci_95"] = [quantile(.025), quantile(.975)]
    result["note"] = "Paired percentile bootstrap; no significance claim is inferred."
    return result


def write_annotations(path, rows, id_field, human_fields, base_fields=None):
    """Derived source columns are fixed; independent human cells remain mutable."""
    path = artifact_path(path)
    fields = (list(rows[0]) if rows else list(base_fields or [id_field])) + human_fields
    old = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError("Annotation worksheet schema differs.")
            for row in reader:
                if row[id_field] in old:
                    raise ValueError("Duplicate annotation ID.")
                old[row[id_field]] = row
    output = []
    for row in rows:
        source = {k: "" if v is None else str(v) for k, v in row.items()}
        prior = old.get(source[id_field], {})
        if prior and any(prior[k] != v for k, v in source.items()):
            raise ValueError("Annotation source changed; do not reassociate human labels.")
        source.update({k: prior.get(k, "") for k in human_fields}); output.append(source)
    if old and set(old) != {r[id_field] for r in output}:
        raise ValueError("Annotation ID set differs.")
    stream = StringIO(newline=""); writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != stream.getvalue():
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(stream.getvalue())


def read_annotations(path, id_field):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({r[id_field] for r in rows}) != len(rows):
        raise ValueError("Duplicate human annotation ID.")
    return {r[id_field]: r for r in rows}


def _reviewed(row, config):
    status = row.get("review_status", "").strip().casefold()
    if status and status not in set(config["human_annotation"]["review_status"]) | {"pending"}:
        raise ValueError("Unknown human review status.")
    ready = status in config["human_annotation"]["review_status"]
    if ready and config["human_annotation"]["reviewer_required"] and not row.get("reviewer", "").strip():
        raise ValueError("Reviewed annotations require an independent reviewer identifier.")
    return ready


def _label(row, field, allowed):
    value = row.get(field, "").strip().casefold()
    if value and value not in allowed:
        raise ValueError(f"Invalid independent annotation for {field}.")
    return value


def analyze_records(records, claim_annotations, answer_annotations, config):
    """Never infer human truth from verifier labels or short NQ answer spans."""
    questions = {r["question_id"]: r for r in records}
    if len(questions) != len(records):
        raise ValueError("Duplicate question observation.")
    claims = {c["claim_id"]: (r, c) for r in records for c in r["claims"]}
    if len(claims) != sum(len(r["claims"]) for r in records):
        raise ValueError("Duplicate claim observation.")
    if set(answer_annotations) - set(questions) or set(claim_annotations) - set(claims):
        raise ValueError("Annotation IDs do not belong to this immutable snapshot.")
    rubric = config["human_annotation"]
    original_fact, revised_fact, deltas, false_corrections, successes = [], [], [], [], []
    original_complete, revised_complete, addresses_original, addresses_revised = [], [], [], []
    removed_correct, introduced_errors, quality = [], [], Counter()
    human_original_abstentions, human_revised_abstentions, extraction_complete = [], [], []
    original_claim_fact, verifier_accuracy, verifier_end_to_end = [], [], []
    per_question_deltas, reviews = [], 0
    for qid, record in questions.items():
        row = answer_annotations.get(qid, {})
        if not _reviewed(row, config):
            continue
        reviews += 1
        a = _label(row, "human_original_factuality", rubric["human_factuality"])
        b = _label(row, "human_revised_factuality", rubric["human_factuality"])
        has_a = isinstance(record.get("original_text"), str) and bool(record["original_text"].strip())
        has_b = isinstance(record.get("revised_text"), str) and bool(record["revised_text"].strip())
        ha = _label(row, "human_original_abstained", rubric["yes_no_fields"])
        hb = _label(row, "human_revised_abstained", rubric["yes_no_fields"])
        human_original_abstentions.append(int(ha == "yes") if has_a and ha in {"yes", "no"} else None)
        human_revised_abstentions.append(int(hb == "yes") if has_b and hb in {"yes", "no"} else None)
        complete = _label(row, "human_extraction_complete", rubric["yes_no_fields"])
        extraction_complete.append(int(complete == "yes") if has_a and complete in {"yes", "no"} else None)
        # Recognized abstentions are not correct empty answers, even if miscoded.
        fa = FACT.get(a) if has_a and not abstained(record["original_text"]) and ha != "yes" else None
        fb = FACT.get(b) if has_b and not abstained(record["revised_text"]) and hb != "yes" else None
        original_fact.append(fa); revised_fact.append(fb)
        if fa is not None and fb is not None:
            deltas.append(fb - fa)
            per_question_deltas.append({"question_id": qid, "original_score": fa, "revised_score": fb, "delta": fb - fa})
        changed = has_a and has_b and record["original_text"] != record["revised_text"]
        harm = _label(row, "human_false_correction", rubric["yes_no_fields"])
        if changed and fa == 1 and harm in {"yes", "no"}:
            false_corrections.append(int(harm == "yes"))
        if changed and fa == 0 and fb is not None:
            successes.append(fb)
        for field, values, exists in (("human_original_complete", original_complete, has_a),
                                      ("human_revised_complete", revised_complete, has_b)):
            value = _label(row, field, rubric["human_completeness"])
            values.append(int(value == "complete") if exists and value in {"complete", "partial", "incomplete"} else None)
        for field, values, exists in (("human_original_addresses_question", addresses_original, has_a),
                                      ("human_revised_addresses_question", addresses_revised, has_b),
                                      ("human_correct_information_removed", removed_correct, changed),
                                      ("human_new_errors_introduced", introduced_errors, changed)):
            value = _label(row, field, rubric["yes_no_fields"])
            values.append(int(value == "yes") if exists and value in {"yes", "no"} else None)
        change = _label(row, "human_quality_change", rubric["human_quality_change"])
        if has_a and has_b and change:
            quality[change] += 1
    claim_reviews = 0
    for cid, (record, claim) in claims.items():
        row = claim_annotations.get(cid, {})
        if not _reviewed(row, config):
            continue
        claim_reviews += 1
        faithful = _label(row, "human_extraction_faithfulness", rubric["human_extraction_faithfulness"])
        factuality = _label(row, "human_factuality", rubric["human_factuality"])
        support = _label(row, "human_evidence_support", rubric["human_evidence_support"])
        _label(row, "human_citation_adequacy", rubric["human_citation_adequacy"])
        if faithful != "faithful":
            continue
        original_claim_fact.append(FACT.get(factuality))
        if support in SUPPORT:
            prediction = record["effective_verifications"][cid]["label"]
            verifier_end_to_end.append(int(prediction == support))
            if prediction in SUPPORT:
                verifier_accuracy.append(int(prediction == support))
    metrics = {
        "original_claim_factuality_rate": proportion(original_claim_fact, "Conditional on faithful, independently reviewed extracted claims; not exhaustive facts."),
        "original_answer_factuality_rate": proportion(original_fact),
        "revised_answer_factuality_rate": proportion(revised_fact),
        "paired_answer_factuality_change": paired_bootstrap(deltas, config["statistics"]),
        "verifier_accuracy": proportion(verifier_accuracy, "Independent evidence labels only; excludes invalid/no-label predictions."),
        "verifier_end_to_end_accuracy": proportion(verifier_end_to_end, "Invalid/no-label predictions count as operational misses, not factually false claims."),
        "false_correction_rate": proportion(false_corrections, "Changed, originally correct answers with an independent yes/no harm annotation."),
        "successful_correction_rate": proportion(successes, "Changed, originally not-fully-correct answers with independent decidable after labels."),
        "original_answer_completeness": proportion(original_complete), "revised_answer_completeness": proportion(revised_complete),
        "original_addresses_question": proportion(addresses_original), "revised_addresses_question": proportion(addresses_revised),
        "correct_information_removed_rate": proportion(removed_correct), "new_errors_introduced_rate": proportion(introduced_errors),
        "human_original_abstention_rate": proportion(human_original_abstentions),
        "human_revised_abstention_rate": proportion(human_revised_abstentions),
        "human_extraction_completeness": proportion(extraction_complete),
        "human_quality_change_counts": dict(quality)}
    actual = [r for r in records if r["mode"] == "live"]
    original_texts = [r["original_text"] for r in actual if isinstance(r.get("original_text"), str) and r["original_text"].strip()]
    revised_texts = [r["revised_text"] for r in actual if isinstance(r.get("revised_text"), str) and r["revised_text"].strip()]
    pairs = [r for r in actual if isinstance(r.get("original_text"), str) and r["original_text"].strip()
             and isinstance(r.get("revised_text"), str) and r["revised_text"].strip()]
    metrics.update(original_abstention_rate=proportion([int(abstained(t)) for t in original_texts]),
                   revised_abstention_rate=proportion([int(abstained(t)) for t in revised_texts]),
                   original_output_coverage=proportion([int(isinstance(r.get("original_text"), str) and bool(r["original_text"].strip())) for r in actual]),
                   revised_output_coverage=proportion([int(isinstance(r.get("revised_text"), str) and bool(r["revised_text"].strip())) for r in actual]))
    changed_count = sum(r["original_text"] != r["revised_text"] for r in pairs)
    raw_v = [v for r in actual for v in r["raw_verifications"].values()]
    eff_v = [v for r in actual for v in r["effective_verifications"].values()]
    invalid = {"invalid_response", "api_error", "truncated", "retrieval_error"}
    secondary = {
        "questions": len(records), "live_question_rows": len(actual), "claims": len(claims),
        "claims_per_answer": mean_known([r["extraction"]["claim_count"] for r in actual]),
        "raw_verification_statuses": dict(Counter(v["status"] for v in raw_v)),
        "raw_verification_predictions": dict(Counter(v["label"] for v in raw_v if v["label"] in SUPPORT)),
        "effective_verification_predictions": dict(Counter(v["label"] for v in eff_v if v["label"] in SUPPORT)),
        "raw_invalid_verifier_rate": proportion([int(v["status"] in invalid) for v in raw_v]),
        "unresolved_verifier_rate": proportion([int(v["status"] == "unresolved") for v in eff_v]),
        "fraction_answers_revised": proportion([int(r["original_text"] != r["revised_text"]) for r in pairs]),
        "fraction_answers_preserved": proportion([int(r["original_text"] == r["revised_text"]) for r in pairs]),
        "changed_answers": changed_count, "paired_outputs_available": len(pairs),
        "extraction_statuses": dict(Counter(r["extraction"]["status"] for r in actual)),
        "generation_statuses": dict(Counter(r["generation_status"] for r in actual)),
        "revision_statuses": dict(Counter(r["revision_status"] for r in actual)),
        "generation_latency_ms": mean_known([c["record"]["stage_latency_ms"] for r in actual for c in r["api_calls"] if c["stage"] == "generation"]),
        "extraction_latency_ms": mean_known([c["record"]["stage_latency_ms"] for r in actual for c in r["api_calls"] if c["stage"] == "extraction"]),
        "verification_latency_ms": mean_known([c["record"]["stage_latency_ms"] for r in actual for c in r["api_calls"] if c["stage"] == "verification"]),
        "revision_api_latency_ms": mean_known([c["record"]["stage_latency_ms"] for r in actual for c in r["api_calls"] if c["stage"] == "revision"]),
        "revision_local_elapsed_ms": mean_known([r["revision"].get("revision_latency_ms") for r in actual]),
        "question_retrieval_latency_ms": mean_known([r["question_retrieval_latency_ms"] for r in actual]),
        "claim_retrieval_latency_ms": mean_known([ms for r in actual for ms in r["claim_retrieval_latencies_ms"]]),
        "claim_search_success_rate": proportion([ok for r in actual for ok in r["claim_search_success"]]),
        "raw_extraction_failures": sum(r["raw_extraction_status"] == "error" for r in actual),
        "effective_extraction_failures": sum(r["extraction"]["status"] in {"error", "blocked_no_initial_answer"} for r in actual)}
    usage = {}
    for stage in ("generation", "extraction", "verification", "revision"):
        calls = [c["record"] for r in actual for c in r["api_calls"] if c["stage"] == stage]
        counts_in = [c["input_tokens"] for c in calls if c["input_tokens"] is not None]
        counts_out = [c["output_tokens"] for c in calls if c["output_tokens"] is not None]
        usage[stage] = {"logical_records": len(calls), "historical_request_attempts": sum(c["request_attempts"] for c in calls),
                        "known_input_tokens": sum(counts_in) if counts_in else (0 if actual and not calls else None),
                        "known_output_tokens": sum(counts_out) if counts_out else (0 if actual and not calls else None),
                        "records_missing_usage": sum(c["input_tokens"] is None or c["output_tokens"] is None for c in calls)}
    baseline_calls = usage["generation"]["historical_request_attempts"]
    extra_calls = sum(v["historical_request_attempts"] for k, v in usage.items() if k != "generation")
    baseline_times, extra_times = [], []
    for r in actual:
        baseline = [c["record"]["stage_latency_ms"] for c in r["api_calls"] if c["stage"] == "generation"]
        extra = [c["record"]["stage_latency_ms"] for c in r["api_calls"] if c["stage"] != "generation"]
        if baseline and r["question_retrieval_latency_ms"] is not None and all(t is not None for t in baseline + extra):
            baseline_times.append(sum(baseline) + r["question_retrieval_latency_ms"])
            extra_times.append(sum(extra) + sum(r["claim_retrieval_latencies_ms"]))
    secondary.update(usage_by_stage=usage, total_historical_llm_attempts=baseline_calls + extra_calls,
                     extra_attempts_vs_original_rag=extra_calls,
                     request_multiplier_vs_original_rag=(baseline_calls + extra_calls) / baseline_calls if baseline_calls else None,
                     mean_original_rag_known_service_ms=mean_known(baseline_times),
                     mean_extra_known_service_ms=mean_known(extra_times),
                     service_overhead_ratio=sum(extra_times) / sum(baseline_times) if sum(baseline_times) else None,
                     service_timing_note="Known query/API service times only, excluding setup, deliberate pacing and unlogged local work; not end-to-end elapsed time.",
                     usage_note="Known saved-response usage, not a new-invocation bill; failed/retried usage may be unavailable.")
    warnings = ["Question pools were historically exposed through CS391; this is not a pristine unseen holdout."]
    if reviews < len(records) or claim_reviews < len(claims):
        warnings.append("Independent annotation is incomplete; available rates are conditional, not complete-study findings.")
    if changed_count <= config["statistics"]["low_change_warning_threshold"]:
        warnings.append("Almost no answers changed (or none have been executed); paired comparison has limited statistical power.")
    if not actual:
        warnings.append("Dry-run only: no generated evaluation answers, claims or factuality outcomes exist.")
    return {"primary_metrics": metrics, "secondary_metrics": secondary,
            "annotation_coverage": {"reviewed_answer_rows": reviews, "total_questions": len(records),
                                    "reviewed_claim_rows": claim_reviews, "total_extracted_claims": len(claims)},
            "per_question_deltas": per_question_deltas, "warnings": warnings}
