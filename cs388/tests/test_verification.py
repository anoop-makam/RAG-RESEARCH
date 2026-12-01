"""Offline Step 3 judgments, exact citations, stage reuse, and pilot integrity."""

from copy import deepcopy
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from src.generation import GenerationConfig
from cs388.data import CorpusStore, canonical_hash, file_sha256
from cs388.experiments.run_verification import HUMAN_FIELDS, load_inputs, process_claims, write_review
from cs388.tests.fixtures import OfflineFixture
from cs388.tests.test_llm import Clock, response
from cs388.verification import (VERSION, VerificationClient, VerificationError, build_messages,
                                 validate_judgment, verify_claim)


class VerificationTests(OfflineFixture):
    def setUp(self):
        super().setUp()
        self.claim = {"claim_id": "cs388_c_test", "parent_answer_id": "cs388_a_test",
                      "question_id": self.rows[0]["question_id"], "experiment_id": "cs388_exp_test",
                      "claim_text": "Fleming discovered penicillin.", "extraction_status": "needs_review",
                      "issues": ["unexplained_decontextualization"]}
        self.passages = [{**row, "rank": i, "similarity_score": .9 - .2 * (i - 1),
                          "retrieval_latency_ms": 2.} for i, row in enumerate(self.corpus_rows, 1)]
        self.flags = {"requires_extraction_review": True, "human_extraction_review_pending": True,
                      "claim_issues": ["unexplained_decontextualization"]}
        self.sequence = 0

    def judgment(self, label="supported", *, quote=None, relation=None):
        relation = relation or ("contradicts" if label == "contradicted" else "supports")
        return {"label": label, "uncertain": False, "uncertainty_reason": "",
                "explanation": "Synthetic evidence-based explanation.",
                "citations": [] if label == "insufficient_evidence" else [{
                    "passage_id": self.passages[0]["passage_id"],
                    "quote": quote or self.passages[0]["text"], "relation": relation}]}

    def client(self, judgment=None, *, raw=None, finish="stop", execute_api=True):
        self.sequence += 1
        text = raw if raw is not None else json.dumps(judgment or self.judgment())
        transport = Mock(return_value=response(text, finish))
        client = VerificationClient(GenerationConfig(api_key="unit-secret-key", requests_per_minute=0),
                                    self.directory / f"cache-{self.sequence}",
                                    execute_api=execute_api, transport=transport)
        return client, transport

    def verify(self, client, **kwargs):
        return verify_claim(self.claim, self.passages, client, extraction_review=self.flags, **kwargs)

    def test_support_and_exact_quote_provenance(self):
        client, transport = self.client()
        record = self.verify(client)
        self.assertEqual((record["status"], record["label"]), ("judged", "supported"))
        quote = record["citations"][0]
        self.assertEqual(quote["rank"], 1)
        self.assertEqual(quote["quote_occurrences"], [{"start": 0, "end": len(self.texts[0])}])
        self.assertTrue(quote["exact_quote_validated"])
        self.assertEqual(record["extraction_review"], self.flags)
        self.assertEqual(record["source_claim_sha256"], canonical_hash(self.claim))
        self.assertEqual(record["llm"]["input_tokens"], 12)
        self.assertEqual(record["llm"]["logical_stage"], "claim_verification")
        self.assertEqual(record["llm"]["compatibility_transport_channel"], "atomic_claim_extraction")
        payload = transport.call_args.args[2]
        self.assertEqual(payload["model"], "gpt-4.1-mini-2025-04-14")
        self.assertEqual(payload["max_completion_tokens"], 1536)

    def test_explicit_conflicting_evidence_can_yield_contradiction(self):
        # Synthetic negative claim against affirmative evidence, not a real judgment.
        self.claim["claim_text"] = "Fleming did not discover penicillin."
        client, _ = self.client(self.judgment("contradicted"))
        record = self.verify(client)
        self.assertEqual(record["label"], "contradicted")
        self.assertEqual(record["citations"][0]["relation"], "contradicts")

    def test_missing_evidence_is_insufficient_never_contradiction(self):
        client = Mock()
        result = verify_claim(self.claim, [], client, extraction_review=self.flags)
        self.assertEqual((result["status"], result["label"]), ("judged", "insufficient_evidence"))
        client.complete.assert_not_called()
        client, _ = self.client(self.judgment("insufficient_evidence"))
        self.assertEqual(self.verify(client)["label"], "insufficient_evidence")
        for label in ("supported", "contradicted"):
            invalid = self.judgment(label); invalid["citations"] = []
            with self.assertRaises(VerificationError):
                validate_judgment(json.dumps(invalid), self.passages)

    def test_bad_quotes_unretrieved_ids_and_conflicting_polarity_rejected(self):
        invalid = [self.judgment(quote="Fleming discovered Penicillin."),
                   self.judgment(quote="Fleming ... penicillin.")]
        unknown = self.judgment(); unknown["citations"][0]["passage_id"] = "outside_top_three"
        invalid.append(unknown)
        duplicate = self.judgment(); duplicate["citations"] *= 2; invalid.append(duplicate)
        conflict = self.judgment(); conflict["citations"].append(dict(conflict["citations"][0], relation="contradicts"))
        invalid.append(conflict)
        inconsistent = self.judgment("insufficient_evidence"); inconsistent["citations"] = self.judgment()["citations"]
        invalid.append(inconsistent)
        for data in invalid:
            client, _ = self.client(data)
            record = self.verify(client)
            self.assertEqual(record["status"], "invalid_response")
            self.assertIsNone(record["label"])

    def test_uncertain_is_not_a_factual_label(self):
        data = {"label": None, "uncertain": True, "uncertainty_reason": "Ambiguous entity.",
                "explanation": "Cannot resolve this referent from evidence.", "citations": []}
        client, _ = self.client(data)
        record = self.verify(client)
        self.assertEqual(record["status"], "uncertain")
        self.assertIsNone(record["label"])
        data["label"] = "supported"
        with self.assertRaises(VerificationError):
            validate_judgment(json.dumps(data), self.passages)

    def test_malformed_and_truncated_are_distinct_from_api_failure(self):
        for text in ("not JSON", "{}", '{"label":null,"label":null}', "{\"x\":NaN}"):
            client, _ = self.client(raw=text)
            self.assertEqual(self.verify(client)["status"], "invalid_response")
        client, _ = self.client(finish="length")
        self.assertEqual(self.verify(client)["status"], "truncated")
        client, transport = self.client()
        transport.side_effect = HTTPError("https://example.invalid", 401, "private", {}, BytesIO(b'{}'))
        result = self.verify(client)
        self.assertEqual(result["status"], "api_error")
        self.assertIsNone(result["label"])

    def test_prompt_is_claim_only_reference_blind_and_ignores_review_flags(self):
        self.claim["question"] = "Original question should not be supplied."
        messages = build_messages(self.claim, self.passages)
        data = json.loads(messages[1]["content"])
        self.assertEqual(set(data), {"claim", "evidence_passages"})
        self.assertEqual(set(data["evidence_passages"][0]), {"passage_id", "rank", "text"})
        self.assertNotIn("unexplained_decontextualization", json.dumps(messages))
        self.assertIn("NEVER establishes contradiction", messages[0]["content"])
        with self.assertRaises(ValueError):
            build_messages(dict(self.claim, answers=["FORBIDDEN_REFERENCE"]), self.passages)
        bad = deepcopy(self.passages); bad[0]["rank"] = 2
        with self.assertRaises(VerificationError):
            build_messages(self.claim, bad)

    def test_execution_gate_and_verification_cache_isolation(self):
        client, transport = self.client(execute_api=False)
        self.assertEqual(self.verify(client, dry_run=True)["status"], "dry_run")
        transport.assert_not_called()
        with self.assertRaises(PermissionError):
            self.verify(client)
        client, transport = self.client()
        first, second = self.verify(client), self.verify(client)
        self.assertEqual(first["llm"]["cache_key"], second["llm"]["cache_key"])
        self.assertTrue(second["llm"]["cache_hit"])
        self.assertEqual(second["llm"]["new_request_attempts"], 0)
        transport.assert_called_once()
        self.claim["claim_id"] = "cs388_c_other"
        third = self.verify(client)
        self.assertNotEqual(first["llm"]["cache_key"], third["llm"]["cache_key"])
        self.assertEqual(first["llm"]["linkage"]["logical_stage"], "claim_verification")

    def test_reused_client_retry_and_latency_with_mock_transport(self):
        clock = Clock()
        client, transport = self.client()
        client.client.clock, client.client.sleep = clock, clock.sleep
        transport.side_effect = [TimeoutError(), response(json.dumps(self.judgment()))]
        result = self.verify(client)
        self.assertEqual(result["status"], "judged")
        self.assertEqual(result["llm"]["request_attempts"], 2)
        self.assertEqual(result["llm"]["total_latency_ms"], 1000.)
        self.assertEqual(result["llm"]["stage_latency_ms"], 1000.)

    def test_synthetic_runner_claim_queries_review_and_immutable_resume(self):
        corpus = CorpusStore(self.corpus_path)
        client, transport = self.client()
        retriever = Mock()
        retriever.retrieve.return_value = self.passages
        before = deepcopy(self.claim)
        root = self.directory / "verification_run"
        with patch("sys.stdout", new=StringIO()):
            summary, output = process_claims([self.claim], {self.claim["claim_id"]: self.flags},
                                             corpus, client, root, retriever=retriever, dry_run=False)
            process_claims([self.claim], {self.claim["claim_id"]: self.flags}, corpus, client, root,
                           retriever_factory=Mock(side_effect=AssertionError("Should resume without model")), dry_run=False)
        self.assertEqual(self.claim, before)
        retriever.retrieve.assert_called_once_with(self.claim["claim_text"], top_k=3)
        transport.assert_called_once()
        self.assertEqual(summary["accepted_label_counts"]["supported"], 1)
        self.assertEqual(summary["evaluation_questions_executed"], 0)
        review = output / "verification_review.csv"
        with review.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(all(not rows[0][k] for k in HUMAN_FIELDS))
        rows[0]["review_notes"] = "Human observation preserved."
        with review.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        records = [json.loads(s) for s in (output / "verification_results.jsonl").read_text().splitlines()]
        write_review(review, records)
        self.assertIn("Human observation preserved.", review.read_text())

    def test_retrieval_failure_is_not_insufficient_evidence(self):
        retriever = Mock()
        retriever.retrieve.side_effect = RuntimeError("retrieval broke")
        client, transport = self.client()
        with patch("sys.stdout", new=StringIO()):
            summary, output = process_claims([self.claim], {self.claim["claim_id"]: self.flags},
                CorpusStore(self.corpus_path), client, self.directory / "failed", retriever=retriever, dry_run=False)
        self.assertEqual(summary["statuses"], {"retrieval_error": 1})
        transport.assert_not_called()
        row = json.loads((output / "verification_results.jsonl").read_text())
        self.assertIsNone(row["label"])

    def test_dry_run_then_mock_live_reuses_exact_evidence_and_preserves_sources(self):
        corpus = CorpusStore(self.corpus_path)
        client, transport = self.client()
        retriever = Mock(); retriever.retrieve.return_value = self.passages
        root = self.directory / "shared_evidence"
        before = file_sha256(self.corpus_path)
        with patch("sys.stdout", new=StringIO()):
            dry, dry_path = process_claims([self.claim], {self.claim["claim_id"]: self.flags},
                corpus, client, root, retriever=retriever, dry_run=True)
            transport.assert_not_called()
            live, live_path = process_claims([self.claim], {self.claim["claim_id"]: self.flags},
                corpus, client, root, retriever_factory=Mock(side_effect=AssertionError("Must use saved evidence")), dry_run=False)
        self.assertNotEqual(dry_path, live_path)
        self.assertEqual(dry["statuses"], {"dry_run": 1})
        self.assertEqual(live["statuses"], {"judged": 1})
        retriever.retrieve.assert_called_once()
        self.assertEqual(file_sha256(self.corpus_path), before)

    def test_wrong_corpus_text_rejected_before_api_call(self):
        wrong = deepcopy(self.passages); wrong[0]["text"] = "Different source text."
        retriever = Mock(); retriever.retrieve.return_value = wrong
        client, transport = self.client()
        with patch("sys.stdout", new=StringIO()):
            result, _ = process_claims([self.claim], {self.claim["claim_id"]: self.flags},
                CorpusStore(self.corpus_path), client, self.directory / "bad_corpus", retriever=retriever, dry_run=False)
        self.assertEqual(result["statuses"], {"retrieval_error": 1})
        transport.assert_not_called()

    def test_literal_unicode_quotes_record_all_occurrences_without_model_offsets(self):
        passages = [{"passage_id": "p_unicode", "rank": 1, "similarity_score": .9,
                     "text": "Élodie left. Élodie left."}]
        data = self.judgment(); data["citations"] = [
            {"passage_id": "p_unicode", "quote": "Élodie", "relation": "supports"}]
        result = validate_judgment(json.dumps(data), passages)
        self.assertEqual(result["citations"][0]["quote_occurrences"], [{"start": 0, "end": 6}, {"start": 13, "end": 19}])

    def test_real_input_lineage_and_frozen_implementations_still_intact(self):
        claims, flags, frozen, protocol, _ = load_inputs()
        self.assertEqual(len(claims), 21)
        self.assertTrue(all(c["question_id"] in protocol["selection"]["development_question_ids"] for c in claims))
        self.assertEqual(sum(bool(c["issues"]) for c in claims), 8)
        self.assertEqual(sum(f["requires_extraction_review"] for f in flags.values()), 12)
        self.assertEqual(frozen["retrieval"]["top_k"], 3)
        from cs388.experiments.check_preservation import check_preservation
        self.assertTrue(check_preservation()["passed"])
