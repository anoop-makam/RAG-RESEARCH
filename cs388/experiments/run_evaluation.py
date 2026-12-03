"""Frozen 50-question evaluation; dry-run by default, immutable stage attempts."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import tempfile

from cs388.claims import extract_claims, validate_claims, ExtractionError
from cs388.config import ROOT, artifact_path
from cs388.data import canonical_hash, file_sha256, CorpusStore
from cs388.evaluation import ANSWER_HUMAN, CLAIM_HUMAN, write_annotations
from cs388.experiments.recover_claim_spans import align_spans
from cs388.experiments.recover_verification import recover_record
from cs388.generation import generate_answer
from cs388.llm import StageLLM, configuration
from cs388.retrieval import ClaimRetriever
from cs388.revision import RevisionClient, revise_answer
from cs388.schemas import model_input, seal_record, verify_record, write_once, write_jsonl_once, json_text
from cs388.verification import VerificationClient, verify_claim, evidence_records
from cs388.verification_recovery import strict_json

VERSION = "cs388-final-evaluation-v1"
CONFIG_PATH = ROOT / "cs388/step5_v1/config.json"
CLAIM_BASE = ["original_answer_id", "question_id", "claim_id", "claim_text", "evidence_json",
              "model_raw_status", "model_raw_label", "model_effective_status", "model_effective_label",
              "extraction_flags_json", "model_citations_json"]
CODE = ["cs388/evaluation.py", "cs388/experiments/run_evaluation.py", "cs388/experiments/analyze_evaluation.py",
        "cs388/generation.py", "cs388/claims.py", "cs388/prompts.py", "cs388/llm.py", "cs388/retrieval.py",
        "cs388/verification.py", "cs388/verification_recovery.py", "cs388/revision.py", "cs388/schemas.py",
        "cs388/experiments/recover_claim_spans.py", "cs388/experiments/recover_verification.py",
        "cs388/step5_v1/config.json", "src/generation.py", "src/semantic.py"]


def load_inputs(settings):
    protocol = json.loads((ROOT / settings["source_protocol"]).read_text())
    frozen = json.loads((ROOT / settings["configuration_source"]).read_text())
    selection = json.loads((ROOT / settings["selection_manifest"]).read_text())
    if canonical_hash(frozen) != protocol["configuration_sha256"] or selection != protocol["selection"]:
        raise ValueError("Frozen configuration/selection differs from Step 2 protocol.")
    for path, digest in protocol["code_sha256"].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError("Frozen Step 2 source code changed.")
    expected = selection["evaluation_question_ids"]
    inputs = [model_input(json.loads(s)) for s in (ROOT / settings["question_inputs"]).read_text().splitlines()]
    if (len(inputs) != 50 or len(set(expected)) != 50 or [r["question_id"] for r in inputs] != expected
            or settings["evaluation_size"] != 50):
        raise ValueError("Must use exactly the ordered 50 frozen evaluation questions.")
    sources = [settings["source_protocol"], settings["configuration_source"], settings["selection_manifest"],
               settings["question_inputs"], settings["revision_settings"], frozen["dataset"]["corpus_path"]]
    for split, filename in frozen["dataset"]["question_files"].items():
        if file_sha256(ROOT / filename) != protocol["source_sha256"][split]:
            raise ValueError("Source question file changed.")
        sources.append(filename)
    source_rows = {r["question_id"]: r for name in frozen["dataset"]["question_files"].values()
                   for r in map(json.loads, (ROOT / name).read_text().splitlines())}
    if any(r["question"] != source_rows[r["question_id"]]["question"] for r in inputs):
        raise ValueError("Evaluation question text changed.")
    if file_sha256(ROOT / frozen["dataset"]["corpus_path"]) != protocol["source_sha256"]["corpus"]:
        raise ValueError("Corpus checksum changed.")
    revision_settings = json.loads((ROOT / settings["revision_settings"]).read_text())
    return inputs, frozen, revision_settings, {p: file_sha256(ROOT / p) for p in sources}


def freeze_protocol(settings, inputs, frozen, source_hashes, *, pin_path=None):
    packages = {}
    for name in ("datasets", "sentence-transformers", "faiss-cpu", "torch", "numpy", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    manifest = {"version": VERSION, "configuration": settings, "question_ids": [r["question_id"] for r in inputs],
                "source_sha256": source_hashes, "code_sha256": {p: file_sha256(ROOT / p) for p in CODE},
                "model_settings": frozen["generation"], "embedding": frozen["embedding_model"],
                "corpus_sha256": frozen["dataset"]["corpus_sha256"],
                "python": sys.version, "platform": platform.platform(), "package_versions": packages}
    manifest["run_id"] = "evaluation_" + canonical_hash(manifest)
    root = artifact_path(ROOT / settings["output_root"] / manifest["run_id"])
    path = root / "manifest.json"
    manifest["frozen_at_utc"] = json.loads(path.read_text())["frozen_at_utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    write_once(pin_path or ROOT / "cs388/step5_v1/frozen_manifest.json", manifest)
    write_once(path, manifest)
    write_jsonl_once(root / "question_inputs.jsonl", inputs)
    write_once(root / "annotation_rubric.json", {"rubric": settings["human_annotation"],
                "denominators": settings["denominator_policy"], "statistics": settings["statistics"],
                "warning": "Human factuality is independent of model evidence support; blank is unavailable."})
    return root


class StageStore:
    """Append-only attempts; successful or model-invalid completions never resample."""
    def __init__(self, root, *, retry_errors=False, max_attempts=3):
        self.root = artifact_path(root)
        self.retry_errors, self.max_attempts = retry_errors, max_attempts

    def get(self, stage, identity, build):
        key = canonical_hash(identity)
        directory = self.root / "stages" / stage / key
        history = []
        for path in sorted(directory.glob("attempt_*.json")):
            record = verify_record(json.loads(path.read_text()))
            if record["eval_input_sha256"] != key or record["eval_stage"] != stage:
                raise ValueError("Saved stage identity changed.")
            history.append(record)
        retry = False
        if history:
            last = history[-1]; call = last.get("llm") or {}
            retry = self.retry_errors and len(history) < self.max_attempts and (
                last.get("operational_retry_allowed") is True or call.get("status") == "error")
            if not retry:
                return last, history
        value = build()
        value.update(eval_stage=stage, eval_input_sha256=key, eval_saved_attempt=len(history) + 1)
        value = seal_record(value)
        directory.mkdir(parents=True, exist_ok=True)
        final = directory / f"attempt_{len(history) + 1:04d}.json"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False) as handle:
            handle.write(json_text(value)); temporary = Path(handle.name)
        if final.exists():
            raise ValueError("Concurrent stage writer detected; use one evaluation process.")
        temporary.replace(final)
        history.append(value)
        return value, history


def recover_extraction(raw, answer, item):
    result = {"status": raw["status"], "claims": deepcopy(raw["claims"]), "claim_count": raw["claim_count"],
              "uncertainties": deepcopy(raw["uncertainties"]), "error": raw["error"],
              "raw_record_sha256": raw["record_sha256"], "alignment_log": [], "compatibility_version": "evaluation-offset-adapter-v1"}
    if raw["status"] != "error" or (raw.get("error") or {}).get("type") != "invalid_character_offsets":
        return result
    call = raw.get("llm") or {}
    if call.get("status") != "completed" or call.get("truncated"):
        return result
    try:
        fixed, logs, complete = align_spans(strict_json(call["text"]), answer["answer_text"])
        result["alignment_log"] = logs
        if not complete:
            return result
        claims, uncertainties = validate_claims(json.dumps(fixed, ensure_ascii=False), answer, item)
    except (ValueError, TypeError, KeyError):
        return result
    result.update(status="needs_review" if uncertainties or any(c["issues"] for c in claims) else "validated_structure",
                  claims=claims, claim_count=len(claims), uncertainties=uncertainties, error=None)
    return result


def _retrieval(store, stage, query, retriever_factory, corpus):
    def build():
        try:
            passages = retriever_factory().retrieve(query, top_k=3)
            evidence_records(passages)
            if len(passages) != 3 or any(p["text"] != corpus.get_text(p["passage_id"]) for p in passages):
                raise ValueError("Corpus mismatch.")
        except (ValueError, KeyError, OSError, RuntimeError):
            return {"status": "error", "passages": [], "error": {"type": "retrieval_error"}, "operational_retry_allowed": True}
        return {"status": "completed", "passages": passages, "error": None}
    return store.get(stage, {"query": query, "k": 3, "corpus": corpus.sha256}, build)[0]


def process_questions(inputs, store, clients, retriever_factory, corpus, settings, revision_settings, *, dry_run):
    observations = []
    for index, item in enumerate(inputs, 1):
        item = model_input(item); calls = []
        def stage(name, identity, build, *, api=False):
            value, history = store.get(name, identity, build)
            if api:
                for attempt in history:
                    if attempt.get("llm"):
                        calls.append({"stage": name, "saved_attempt": attempt["eval_saved_attempt"], "record": attempt["llm"]})
            return value
        question_evidence = _retrieval(store, "question_retrieval", item["question"], retriever_factory, corpus)
        if question_evidence["status"] == "completed":
            answer = stage("generation", {"item": item, "evidence": question_evidence["record_sha256"]},
                lambda: generate_answer(item, question_evidence["passages"], clients["generation"],
                                        max_output_tokens=settings["stage_output_tokens"]["generation"], dry_run=dry_run), api=True)
        else:
            answer = {**item, "status": "retrieval_error", "answer_id": None, "answer_text": None,
                      "retrieved_passage_ids": [], "llm": None, "record_sha256": question_evidence["record_sha256"]}
        raw_extraction = stage("extraction", {"answer": answer["record_sha256"]},
            lambda: extract_claims(item, answer, clients["generation"], max_output_tokens=settings["stage_output_tokens"]["extraction"]), api=True)
        extraction = stage("extraction_effective", {"raw": raw_extraction["record_sha256"], "answer": answer["record_sha256"]},
            lambda: recover_extraction(raw_extraction, answer, item))
        raw_verifications, effective, model_v, evidence_times, search_success = {}, {}, {}, [], []
        for claim in extraction["claims"]:
            evidence = _retrieval(store, "claim_retrieval", claim["claim_text"], retriever_factory, corpus)
            search_success.append(int(evidence["status"] == "completed"))
            if evidence["passages"]:
                evidence_times.append(evidence["passages"][0]["retrieval_latency_ms"])
            def verification_build():
                if evidence["status"] != "completed":
                    value = {**{k: claim[k] for k in ("claim_id", "claim_text", "question_id", "parent_answer_id")},
                             "status": "retrieval_error", "label": None, "error": {"type": "retrieval_error"},
                             "citations": [], "evidence": [], "explanation": None, "uncertainty_reason": None,
                             "llm": None, "extraction_review": {"requires_extraction_review": bool(claim["issues"])}}
                else:
                    value = verify_claim(claim, evidence["passages"], clients["verification"],
                        extraction_review={"requires_extraction_review": bool(claim["issues"]), "claim_issues": claim["issues"]},
                        max_output_tokens=settings["stage_output_tokens"]["verification"], dry_run=dry_run)
                value["verification_id"] = "evaluation_verification_" + canonical_hash(value)
                return value
            raw = stage("verification", {"claim": claim, "evidence": evidence["record_sha256"]}, verification_build, api=True)
            derived = stage("verification_effective", {"raw": raw["record_sha256"]}, lambda: recover_record(raw))
            cid = claim["claim_id"]; raw_verifications[cid] = raw; effective[cid] = derived
            model_v[cid] = {"claim_id": cid, "original_status": raw["status"], "original_label": raw["label"],
                            "processing_status": derived["status"], "effective_label": derived["label"],
                            "verification_id": raw["verification_id"], "derived_record_id": derived["record_sha256"],
                            "explanation": derived["explanation"] or derived["unresolved_reason"],
                            "evidence": raw["evidence"], "citations": derived["citations"]}
        original = {"answer_id": answer["answer_id"], "answer_text": answer["answer_text"], "question_id": item["question_id"]}
        def revision_build():
            if answer["status"] != "completed":
                return {"status": "blocked_generation", "revised_text": None, "revised_answer_id": None, "new_claims": [], "llm": None}
            if extraction["status"] not in {"validated_structure", "needs_review", "skipped_abstention"}:
                return {"status": "preserved_extraction_failure", "revised_text": answer["answer_text"],
                        "revised_answer_id": answer["answer_id"], "new_claims": [], "llm": None,
                        "reason": "No validated extraction; not treated as zero factual claims."}
            return revise_answer(item["question"], original, extraction["claims"], model_v, clients["revision"], revision_settings, dry_run=dry_run)
        revision = stage("revision", {"answer": answer["record_sha256"], "extraction": extraction["record_sha256"],
                         "verifications": [v["record_sha256"] for v in effective.values()]}, revision_build, api=True)
        observation = seal_record({"mode": "dry_run" if dry_run else "live", "question_id": item["question_id"],
            "question": item["question"], "original_answer_id": answer["answer_id"], "revised_answer_id": revision["revised_answer_id"],
            "original_text": answer["answer_text"], "revised_text": revision["revised_text"], "generation_status": answer["status"],
            "raw_extraction_status": raw_extraction["status"], "revision_status": revision["status"],
            "extraction": extraction, "claims": extraction["claims"], "raw_verifications": raw_verifications,
            "effective_verifications": effective, "revision": revision, "api_calls": calls,
            "question_retrieval": question_evidence,
            "question_retrieval_latency_ms": question_evidence["passages"][0]["retrieval_latency_ms"] if question_evidence["passages"] else None,
            "claim_retrieval_latencies_ms": evidence_times, "claim_search_success": search_success})
        observations.append(observation)
        print(f"{index}/{len(inputs)} {item['question_id']} generation={answer['status']} extraction={extraction['status']} revision={revision['status']}")
        if dry_run and answer.get("llm"):
            print(json.dumps({"question_id": item["question_id"], "planned_generation_payload": answer["llm"]["payload"]}, ensure_ascii=False))
    return observations


def save_snapshot(root, mode, observations):
    snapshot_id = "snapshot_" + canonical_hash(observations)
    output = artifact_path(root / mode / "snapshots" / snapshot_id)
    write_jsonl_once(output / "paired_results.jsonl", observations)
    claim_rows = []
    for row in observations:
        for c in row["claims"]:
            cid = c["claim_id"]; raw = row["raw_verifications"][cid]; effective = row["effective_verifications"][cid]
            claim_rows.append({"original_answer_id": c["parent_answer_id"], "question_id": row["question_id"],
                "claim_id": cid, "claim_text": c["claim_text"], "evidence_json": json.dumps(raw["evidence"], sort_keys=True, ensure_ascii=False),
                "model_raw_status": raw["status"], "model_raw_label": raw["label"], "model_effective_status": effective["status"],
                "model_effective_label": effective["label"], "extraction_flags_json": json.dumps(c["issues"]),
                "model_citations_json": json.dumps(effective["citations"], sort_keys=True, ensure_ascii=False)})
    write_annotations(output / "claim_review.csv", claim_rows, "claim_id", CLAIM_HUMAN, CLAIM_BASE)
    answer_rows = [{"question_id": r["question_id"], "question": r["question"], "original_answer_id": r["original_answer_id"],
                   "revised_answer_id": r["revised_answer_id"], "original_text": r["original_text"], "revised_text": r["revised_text"],
                   "generation_status": r["generation_status"], "extraction_status": r["extraction"]["status"], "revision_status": r["revision_status"],
                   "new_claim_candidates_json": json.dumps(r["revision"]["new_claims"], sort_keys=True, ensure_ascii=False)} for r in observations]
    write_annotations(output / "answer_review.csv", answer_rows, "question_id", ANSWER_HUMAN)
    write_jsonl_once(output / "claims.jsonl", [c for r in observations for c in r["claims"]])
    pointer = artifact_path(root / mode / "latest_snapshot.json")
    pointer.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"snapshot_id": snapshot_id, "note": "Mutable locator only; all experimental stage records/snapshots are immutable."}, indent=2) + "\n"
    if not pointer.exists() or pointer.read_text() != text:
        temporary = pointer.with_suffix(".tmp"); temporary.write_text(text); temporary.replace(pointer)
    return output


def save_development_illustration(root):
    paths = list((ROOT / "cs388/results/revision/cs388-selective-revision-v1").glob("revision_protocol_*/pilot/before_after_pairs.jsonl"))
    examples = []
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["question"] == "the ability of a telescope to see details is called":
                examples.append({"split": "development", "excluded_from_evaluation_metrics": True,
                    "original_text": r["original_text"], "revised_text": r["revised_text"],
                    "source": path.relative_to(ROOT).as_posix(), "source_sha256": file_sha256(path),
                    "interpretation": "Potential overcorrection from limited evidence coverage, not proof that the original fact was false; independent human judgment still needed."})
    write_once(root / "development_illustration.json", {"development_examples": examples})


class SharedPacingClient(StageLLM):
    """Use the frozen client's own measured pacing across all logical stages."""
    def __init__(self, *args, pacing, **kwargs):
        self.pacing = pacing
        super().__init__(*args, **kwargs)

    @property
    def last_start(self):
        return self.pacing["last"]

    @last_start.setter
    def last_start(self, value):
        self.pacing["last"] = value


def run_evaluation(*, execute_api=False, retry_errors=False):
    settings = json.loads(CONFIG_PATH.read_text())
    if (settings["version"] != VERSION or settings["retrieval"] != {"method": "semantic", "top_k": 3, "local_files_only": True}):
        raise ValueError("Unexpected evaluation configuration.")
    inputs, frozen, revision_settings, hashes = load_inputs(settings)
    if retry_errors and not execute_api:
        raise ValueError("Operational retries require explicit --execute-api authorization.")
    config = configuration(frozen["generation"])
    if execute_api:
        config.require_key()
    root = freeze_protocol(settings, inputs, frozen, hashes)
    save_development_illustration(root)
    mode = "live" if execute_api else "dry_run"
    store = StageStore(root / mode, retry_errors=retry_errors,
                       max_attempts=settings["execution"]["max_saved_operational_attempts_per_stage"])
    clients = {"generation": StageLLM(config, root / "cache/generation_extraction", execute_api=execute_api),
               "verification": VerificationClient(config, root / "cache/verification", execute_api=execute_api),
               "revision": RevisionClient(config, root / "cache/revision", execute_api=execute_api)}
    # All clients are constructed before any request; shared starts preserve the
    # existing client's pacing logs rather than hiding waits in transport latency.
    pacing = {"last": None}
    clients["generation"] = SharedPacingClient(config, root / "cache/generation_extraction", execute_api=execute_api, pacing=pacing)
    for key in ("verification", "revision"):
        clients[key].client = SharedPacingClient(config, root / "cache" / key, execute_api=execute_api, pacing=pacing)
    retrieval_config = deepcopy(frozen)
    retrieval_config["artifacts"]["embedding_cache"] = str(root / "cache/embeddings")
    retriever = []
    def get_retriever():
        if not retriever:
            retriever.append(ClaimRetriever(retrieval_config))
        return retriever[0]
    corpus = CorpusStore(ROOT / frozen["dataset"]["corpus_path"], frozen["dataset"]["corpus_sha256"])
    records = process_questions(inputs, store, clients, get_retriever, corpus, settings, revision_settings, dry_run=not execute_api)
    output = save_snapshot(root, mode, records)
    if any(file_sha256(ROOT / p) != h for p, h in hashes.items()):
        raise ValueError("Frozen source files changed during execution.")
    return root, output, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-api", action="store_true")
    parser.add_argument("--retry-errors", action="store_true", help="Append operational failure attempts only; completed/invalid model outputs are never resampled")
    args = parser.parse_args()
    try:
        root, output, records = run_evaluation(execute_api=args.execute_api, retry_errors=args.retry_errors)
    except (ValueError, OSError, RuntimeError, PermissionError) as exc:
        parser.exit(1, f"Evaluation setup/integrity failure ({type(exc).__name__}); inspect frozen files and stage records.\n")
    print(json.dumps({"run_root": str(root), "snapshot": str(output), "questions": len(records),
                      "mode": "live" if args.execute_api else "dry_run"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
