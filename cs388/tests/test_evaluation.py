"""Offline final-evaluation pipeline, annotation, denominators and resume tests."""

from copy import deepcopy
import csv
from io import StringIO
import json
from unittest.mock import Mock, patch
from io import BytesIO
from urllib.error import HTTPError

from src.generation import GenerationConfig
from cs388.config import ROOT
from cs388.data import CorpusStore, NQDataset, file_sha256
from cs388.evaluation import (ANSWER_HUMAN, FACT, analyze_records, paired_bootstrap,
                              read_annotations, write_annotations)
from cs388.experiments.run_evaluation import (StageStore, SharedPacingClient, load_inputs,
                                              process_questions, recover_extraction, save_snapshot)
from cs388.llm import StageLLM
from cs388.prompts import ANSWER_SYSTEM, CLAIMS_SYSTEM
from cs388.revision import RevisionClient, SYSTEM_PROMPT as REVISION_SYSTEM
from cs388.verification import VerificationClient, SYSTEM_PROMPT as VERIFICATION_SYSTEM
from cs388.tests.fixtures import OfflineFixture
from cs388.tests.test_llm import response, Clock


class EvaluationTests(OfflineFixture):
    def setUp(self):
        super().setUp()
        self.settings = json.loads((ROOT / "cs388/step5_v1/config.json").read_text())
        self.revision_settings = json.loads((ROOT / "cs388/step4_v1/config.json").read_text())
        self.corpus = CorpusStore(self.corpus_path)
        reader = NQDataset(self.config); selection = reader.select()
        self.inputs = reader.input_records(selection, "development")
        self.passages = [{**r, "rank": i, "similarity_score": .9 - .2 * (i - 1), "retrieval_latency_ms": 2.}
                         for i, r in enumerate(self.corpus_rows, 1)]

    def clients(self, *, label="supported", bad_offsets=False, execute_api=True):
        text = self.texts[0]
        self.requests = []
        def transport(url, headers, payload, timeout):
            self.requests.append(payload)
            system = payload["messages"][0]["content"]
            if system == ANSWER_SYSTEM:
                return response(text)
            if system == CLAIMS_SYSTEM:
                return response(json.dumps({"claims": [{"claim_text": text, "source_span": text,
                    "start": 0, "end": 1 if bad_offsets else len(text), "entities": ["Fleming"],
                    "temporal_qualifiers": [], "decontextualization_notes": [], "uncertainty": ""}],
                    "uncertainties": [], "complete": True}))
            if system == VERIFICATION_SYSTEM:
                return response(json.dumps({"label": label, "uncertain": False, "uncertainty_reason": "",
                    "explanation": "Synthetic judgment, never independent ground truth.",
                    "citations": [{"passage_id": self.passages[0]["passage_id"], "quote": text,
                                   "relation": "supports" if label == "supported" else "context"}]}))
            if system == REVISION_SYSTEM:
                content = json.loads(payload["messages"][1]["content"])
                return response(json.dumps({"decisions": [{"group_id": g["group_id"], "action": "qualify",
                    "reason": "Limited evidence, not factual falsity.", "replacement_quote": None} for g in content["edit_groups"]]}))
            raise AssertionError("Unexpected stage prompt.")
        cfg = GenerationConfig(api_key="unit-secret-key", requests_per_minute=0)
        return {"generation": StageLLM(cfg, self.directory / "cache/generation", execute_api=execute_api, transport=transport),
                "verification": VerificationClient(cfg, self.directory / "cache/verification", execute_api=execute_api, transport=transport),
                "revision": RevisionClient(cfg, self.directory / "cache/revision", execute_api=execute_api, transport=transport)}

    def pipeline(self, *, label="supported", bad_offsets=False, dry_run=False):
        clients = self.clients(label=label, bad_offsets=bad_offsets, execute_api=not dry_run)
        store = StageStore(self.directory / ("dry" if dry_run else "live"))
        retriever = Mock(); retriever.retrieve.return_value = self.passages
        with patch("sys.stdout", new=StringIO()):
            records = process_questions(self.inputs, store, clients, lambda: retriever, self.corpus,
                                       self.settings, self.revision_settings, dry_run=dry_run)
        return records, store, clients, retriever

    def reviewed_answer(self, qid, a="correct", b="correct", **extra):
        return {"question_id": qid, "reviewer": "independent-reviewer", "review_status": "reviewed",
                "human_original_factuality": a, "human_revised_factuality": b, **extra}

    def test_exact_fifty_frozen_questions_no_reference_fields(self):
        inputs, frozen, _, _ = load_inputs(self.settings)
        selection = json.loads((ROOT / self.settings["selection_manifest"]).read_text())
        self.assertEqual(len(inputs), 50)
        self.assertEqual([r["question_id"] for r in inputs], selection["evaluation_question_ids"])
        self.assertTrue(all(set(r) == {"experiment_id", "question_id", "cs388_question_id", "question"} for r in inputs))
        self.assertEqual(frozen["retrieval"]["top_k"], 3)
        altered = deepcopy(self.settings); altered["evaluation_size"] = 49
        with self.assertRaises(ValueError): load_inputs(altered)

    def test_full_supported_pipeline_reuses_original_and_safe_resume(self):
        records, store, clients, retriever = self.pipeline()
        record = records[0]
        self.assertEqual(record["original_text"], record["revised_text"])
        self.assertEqual(record["revision_status"], "preserved_unchanged")
        self.assertEqual(len(record["claims"]), 1)
        self.assertEqual(len(self.requests), 3)
        source = deepcopy(records)
        with patch("sys.stdout", new=StringIO()):
            repeated = process_questions(self.inputs, store, clients,
                Mock(side_effect=AssertionError("No retrieval on resume")), self.corpus,
                self.settings, self.revision_settings, dry_run=False)
        self.assertEqual(repeated, source)
        self.assertEqual(len(self.requests), 3)
        retriever.retrieve.assert_any_call(record["claims"][0]["claim_text"], top_k=3)

    def test_documented_offset_recovery_keeps_raw_error(self):
        records, _, _, _ = self.pipeline(bad_offsets=True)
        r = records[0]
        self.assertEqual(r["raw_extraction_status"], "error")
        self.assertEqual(r["extraction"]["status"], "validated_structure")
        self.assertEqual(r["claims"][0]["end"], len(self.texts[0]))
        self.assertEqual(len(self.requests), 3)

    def test_insufficient_qualification_is_not_factual_false_label(self):
        records, _, _, _ = self.pipeline(label="insufficient_evidence")
        r = records[0]
        self.assertEqual(r["revision_status"], "revised")
        self.assertTrue(r["revised_text"].startswith("The retrieved evidence does not establish:"))
        self.assertEqual(len(self.requests), 4)
        result = analyze_records(records, {}, {}, self.settings)
        self.assertIsNone(result["primary_metrics"]["revised_answer_factuality_rate"]["value"])

    def test_dry_run_has_no_model_answers_or_claims_and_blank_worksheets(self):
        records, _, _, _ = self.pipeline(dry_run=True)
        self.assertEqual(self.requests, [])
        self.assertIsNone(records[0]["original_text"])
        self.assertIsNone(records[0]["extraction"]["claim_count"])
        self.assertEqual(records[0]["claims"], [])
        output = save_snapshot(self.directory / "snapshots", "dry_run", records)
        with (output / "answer_review.csv").open(newline="") as handle:
            row = next(csv.DictReader(handle))
        self.assertTrue(all(not row[k] for k in ANSWER_HUMAN))
        self.assertEqual(read_annotations(output / "claim_review.csv", "claim_id"), {})
        result = analyze_records(records, {}, {}, self.settings)
        self.assertIsNone(result["primary_metrics"]["original_claim_factuality_rate"]["value"])
        self.assertIsNone(result["primary_metrics"]["paired_answer_factuality_change"]["estimate"])

    def test_model_predictions_are_not_human_gold(self):
        records, _, _, _ = self.pipeline()
        result = analyze_records(records, {}, {}, self.settings)
        self.assertIsNone(result["primary_metrics"]["verifier_accuracy"]["value"])
        self.assertIsNone(result["primary_metrics"]["original_claim_factuality_rate"]["value"])
        cid = records[0]["claims"][0]["claim_id"]
        annotation = {cid: {"reviewer": "independent", "review_status": "reviewed",
                            "human_extraction_faithfulness": "faithful", "human_factuality": "correct",
                            "human_evidence_support": "contradicted"}}
        result = analyze_records(records, annotation, {}, self.settings)
        self.assertEqual(result["primary_metrics"]["verifier_accuracy"]["value"], 0)
        self.assertEqual(result["primary_metrics"]["original_claim_factuality_rate"]["value"], 1)

    def test_annotation_gate_and_factuality_label_domain(self):
        records, _, _, _ = self.pipeline()
        qid = records[0]["question_id"]
        a = self.reviewed_answer(qid); a["review_status"] = "pending"
        result = analyze_records(records, {}, {qid: a}, self.settings)
        self.assertIsNone(result["primary_metrics"]["original_answer_factuality_rate"]["value"])
        a["review_status"] = "reviewed"; a["human_original_factuality"] = "insufficient_evidence"
        with self.assertRaises(ValueError): analyze_records(records, {}, {qid: a}, self.settings)
        a["human_original_factuality"] = "correct"; a["reviewer"] = ""
        with self.assertRaises(ValueError): analyze_records(records, {}, {qid: a}, self.settings)

    def test_paired_change_same_question_and_bootstrap_seed(self):
        records, _, _, _ = self.pipeline()
        many = []
        annotations = {}
        for i in range(6):
            row = deepcopy(records[0]); row["question_id"] = f"q_{i}"; row["claims"] = []
            many.append(row)
            annotations[f"q_{i}"] = self.reviewed_answer(f"q_{i}", "incorrect", "correct" if i < 3 else "incorrect")
        result = analyze_records(many, {}, annotations, self.settings)
        paired = result["primary_metrics"]["paired_answer_factuality_change"]
        self.assertEqual(paired["paired_questions"], 6)
        self.assertEqual(paired["estimate"], .5)
        self.assertEqual(paired, paired_bootstrap([1, 1, 1, 0, 0, 0], self.settings["statistics"]))
        self.assertEqual(paired, paired_bootstrap([1, 1, 1, 0, 0, 0], self.settings["statistics"]))
        self.assertIsNone(paired_bootstrap([1], self.settings["statistics"])["ci_95"])

    def test_false_and_successful_correction_denominators(self):
        records, _, _, _ = self.pipeline(label="insufficient_evidence")
        qid = records[0]["question_id"]
        annotations = {qid: self.reviewed_answer(qid, "correct", "correct", human_false_correction="yes",
                         human_correct_information_removed="yes", human_new_errors_introduced="no")}
        result = analyze_records(records, {}, annotations, self.settings)
        self.assertEqual(result["primary_metrics"]["false_correction_rate"]["value"], 1)
        self.assertIsNone(result["primary_metrics"]["successful_correction_rate"]["value"])
        annotations[qid] = self.reviewed_answer(qid, "incorrect", "correct")
        result = analyze_records(records, {}, annotations, self.settings)
        self.assertEqual(result["primary_metrics"]["successful_correction_rate"]["value"], 1)

    def test_empty_abstention_failure_and_no_claims_are_not_perfect_factuality(self):
        records, _, _, _ = self.pipeline()
        r = deepcopy(records[0]); r["claims"] = []; r["original_text"] = "Insufficient evidence."; r["revised_text"] = None
        qid = r["question_id"]
        result = analyze_records([r], {}, {qid: self.reviewed_answer(qid)}, self.settings)
        self.assertIsNone(result["primary_metrics"]["paired_answer_factuality_change"]["estimate"])
        self.assertIsNone(result["primary_metrics"]["original_answer_factuality_rate"]["value"])
        self.assertEqual(result["primary_metrics"]["original_abstention_rate"]["value"], 1)
        self.assertEqual(result["primary_metrics"]["revised_output_coverage"]["value"], 0)
        r["original_text"] = ""
        result = analyze_records([r], {}, {qid: self.reviewed_answer(qid)}, self.settings)
        self.assertIsNone(result["primary_metrics"]["original_answer_factuality_rate"]["value"])

    def test_operational_failure_retry_appends_and_never_repeats_success(self):
        root = self.directory / "attempts"
        store = StageStore(root)
        build = Mock(return_value={"status": "error", "operational_retry_allowed": True})
        failed, _ = store.get("retrieval", {"id": "q"}, build)
        before = {p: file_sha256(p) for p in root.rglob('attempt_*.json')}
        store.get("retrieval", {"id": "q"}, build); self.assertEqual(build.call_count, 1)
        retry = StageStore(root, retry_errors=True)
        success = Mock(return_value={"status": "completed"})
        _, history = retry.get("retrieval", {"id": "q"}, success)
        self.assertEqual(len(history), 2)
        self.assertTrue(all(file_sha256(p) == h for p, h in before.items()))
        retry.get("retrieval", {"id": "q"}, success); success.assert_called_once()

    def test_invalid_completed_model_output_is_not_resampled(self):
        store = StageStore(self.directory / "invalid", retry_errors=True)
        build = Mock(return_value={"status": "invalid_response", "llm": {"status": "completed"}})
        store.get("verification", {"c": 1}, build)
        store.get("verification", {"c": 1}, build)
        build.assert_called_once()

    def test_generation_api_failure_preserves_row_then_explicit_retry_resumes(self):
        clients = self.clients()
        clients["generation"].transport = Mock(side_effect=HTTPError("https://example.invalid", 401, "private", {}, BytesIO(b'{}')))
        root = self.directory / "failed_chain"
        retriever = Mock(); retriever.retrieve.return_value = self.passages
        with patch("sys.stdout", new=StringIO()):
            failed = process_questions(self.inputs, StageStore(root), clients, lambda: retriever,
                self.corpus, self.settings, self.revision_settings, dry_run=False)
        self.assertEqual(len(failed), 1)
        self.assertIsNone(failed[0]["original_text"])
        self.assertEqual(failed[0]["extraction"]["status"], "blocked_no_initial_answer")
        self.assertEqual(failed[0]["revision_status"], "blocked_generation")
        hashes = {p: file_sha256(p) for p in root.rglob('attempt_*.json')}
        clients = self.clients()
        with patch("sys.stdout", new=StringIO()):
            recovered = process_questions(self.inputs, StageStore(root, retry_errors=True), clients,
                lambda: retriever, self.corpus, self.settings, self.revision_settings, dry_run=False)
        self.assertTrue(all(file_sha256(p) == h for p, h in hashes.items()))
        self.assertEqual(recovered[0]["generation_status"], "completed")
        self.assertEqual(len([c for c in recovered[0]["api_calls"] if c["stage"] == "generation"]), 2)

    def test_shared_stage_pacing_records_waits_outside_api_latency(self):
        clock = Clock(); state = {"last": None}
        cfg = GenerationConfig(api_key="unit-secret-key", requests_per_minute=60)
        transport = Mock(return_value=response())
        first = SharedPacingClient(cfg, self.directory / "a", execute_api=True, transport=transport,
                                   clock=clock, sleep=clock.sleep, pacing=state)
        second = SharedPacingClient(cfg, self.directory / "b", execute_api=True, transport=transport,
                                    clock=clock, sleep=clock.sleep, pacing=state)
        kwargs = dict(stage="initial_answer", messages=[{"role": "system", "content": "Test"},
                       {"role": "user", "content": "{}"}], prompt_version="test", linkage={}, max_output_tokens=10)
        first.complete(**kwargs); r = second.complete(**kwargs)
        self.assertEqual(r["pacing_wait_ms"], 1000.)
        self.assertEqual(r["stage_latency_ms"], 0.)

    def test_annotations_preserved_and_never_associated_with_changed_output(self):
        path = self.directory / "review.csv"
        rows = [{"question_id": "q", "original_text": "A"}]
        write_annotations(path, rows, "question_id", ANSWER_HUMAN)
        with path.open(newline='') as f: data = list(csv.DictReader(f))
        data[0]["human_original_factuality"] = "correct"
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
        write_annotations(path, rows, "question_id", ANSWER_HUMAN)
        self.assertEqual(read_annotations(path, "question_id")["q"]["human_original_factuality"], "correct")
        with self.assertRaises(ValueError):
            write_annotations(path, [{"question_id": "q", "original_text": "changed"}], "question_id", ANSWER_HUMAN)

    def test_known_tokens_and_extra_requests_stage_accounting(self):
        records, _, _, _ = self.pipeline(label="insufficient_evidence")
        analysis = analyze_records(records, {}, {}, self.settings)
        secondary = analysis["secondary_metrics"]
        self.assertEqual(secondary["total_historical_llm_attempts"], 4)
        self.assertEqual(secondary["extra_attempts_vs_original_rag"], 3)
        self.assertEqual(secondary["usage_by_stage"]["generation"]["known_input_tokens"], 12)
        self.assertEqual(secondary["usage_by_stage"]["revision"]["known_output_tokens"], 7)

    def test_original_research_files_unchanged(self):
        from cs388.experiments.check_preservation import check_preservation
        self.assertTrue(check_preservation()["passed"])
