"""Generation prompts, freeze/resume, worksheet preservation and lineage."""

from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
from unittest.mock import Mock, patch

from cs388.data import NQDataset
from cs388.experiments.run_generation import run_pilot, review_sheet
from cs388.generation import generate_answer
from cs388.llm import StageLLM
from cs388.prompts import ANSWER_VERSION, answer_messages
from cs388.protocol import freeze_protocol
from cs388.schemas import seal_record, verify_record
from cs388.tests.fixtures import OfflineFixture
from cs388.tests.test_llm import response
from src.generation import GenerationConfig


class GenerationTests(OfflineFixture):
    def setUp(self):
        super().setUp()
        self.dataset = NQDataset(self.config)
        self.item = self.dataset.input_records(self.dataset.select(), "development")[0]
        self.passages = [{**r, "rank": n, "similarity_score": 1 / n,
                          "retrieval_latency_ms": 2.} for n, r in enumerate(self.corpus_rows, 1)]

    def client(self, transport):
        return StageLLM(GenerationConfig(api_key="unit-secret-key", requests_per_minute=0),
                        self.directory / "cache", execute_api=True, transport=transport)

    def isolated_config(self):
        config = deepcopy(self.config)
        config["artifacts"] = {key: str(self.directory / "artifacts" / key)
                               for key in config["artifacts"]}
        return config

    def test_ordered_prompt_and_no_reference_leakage(self):
        messages = answer_messages(self.item, self.passages)
        content = json.loads(messages[1]["content"])
        self.assertEqual([p["passage_id"] for p in content["source_passages"]], [p["passage_id"] for p in self.passages])
        self.assertEqual(set(content), {"question", "source_passages"})
        self.assertIn("no minimum", messages[0]["content"].lower())
        with self.assertRaises(ValueError):
            answer_messages(dict(self.item, answers={"text": ["LEAK_SENTINEL"]}), self.passages)
        with self.assertRaises(ValueError):
            answer_messages(self.item, [dict(self.passages[0], relevant_passage_id="LEAK_SENTINEL")])
        self.assertNotIn("LEAK_SENTINEL", json.dumps(messages))

    def test_whole_answer_stable_identity_and_cache(self):
        transport = Mock(return_value=response("Fleming discovered penicillin. He was a researcher."))
        client = self.client(transport)
        first = generate_answer(self.item, self.passages, client)
        second = generate_answer(self.item, self.passages, client)
        self.assertEqual(first["answer_text"], "Fleming discovered penicillin. He was a researcher.")
        self.assertEqual(first["answer_id"], second["answer_id"])
        self.assertEqual(first["prompt_version"], ANSWER_VERSION)
        self.assertTrue(second["llm"]["cache_hit"])
        self.assertEqual(first["retrieval_latency_ms"], 2.)
        transport.assert_called_once()

    def test_frozen_exports_and_configuration_change_rejection(self):
        config = self.isolated_config()
        dataset = NQDataset(config)
        first, selection = freeze_protocol(dataset)
        second, repeated = freeze_protocol(dataset)
        self.assertEqual(first, second)
        self.assertEqual(selection, repeated)
        self.assertEqual(first["selection"]["status"], "frozen_selection")
        self.assertFalse(first["selection"]["pristine_holdout"])
        payload = Path(config["artifacts"]["development_inputs"]).read_text()
        self.assertNotIn('"answers"', payload)
        self.assertNotIn('"relevant_passage_id"', payload)
        config["generation"]["max_output_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Immutable"):
            freeze_protocol(NQDataset(config))

    def test_dry_run_plans_and_resumes_without_paid_calls(self):
        config = self.isolated_config()
        transport = Mock(side_effect=AssertionError("Paid transport forbidden"))
        client = self.client(transport)
        retriever = Mock(setup_timings_ms={"model_loading": 0., "corpus_embedding": 0., "index_construction": 0.})
        retriever.retrieve.return_value = self.passages
        with patch("sys.stdout", new=StringIO()):
            first, root = run_pilot(config, client=client, retriever=retriever)
            second, same_root = run_pilot(config, client=client, retriever=retriever)
        self.assertEqual(first, second)
        self.assertEqual(root, same_root)
        transport.assert_not_called()
        retriever.retrieve.assert_called_once()
        self.assertEqual(first["evaluation_questions_executed"], 0)
        self.assertFalse(first["claims_observed"])
        rows = [json.loads(s) for s in (root / "per_question.jsonl").read_text().splitlines()]
        self.assertIsNone(rows[0]["answer"]["answer_text"])
        self.assertIsNone(rows[0]["extraction"]["claim_count"])
        self.assertEqual(rows[0]["extraction"]["status"], "blocked_no_initial_answer")
        review = root / "development_review.csv"
        with review.open(newline="") as handle:
            worksheet = list(csv.DictReader(handle))
        self.assertEqual(worksheet[0]["reviewed"], "")
        worksheet[0]["review_notes"] = "Human note: preserve me"
        with review.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=worksheet[0].keys())
            writer.writeheader(); writer.writerows(worksheet)
        review_sheet(review, rows)
        self.assertIn("Human note: preserve me", review.read_text())

    def test_mock_live_pipeline_and_frozen_original_resume(self):
        config = self.isolated_config()
        transport = Mock(side_effect=[response("Fleming discovered penicillin."), response('{"claims":[],"uncertainties":[],"complete":true}')])
        client = self.client(transport)
        retriever = Mock(setup_timings_ms={"model_loading": 0.})
        retriever.retrieve.return_value = self.passages
        with patch("sys.stdout", new=StringIO()):
            summary, root = run_pilot(config, execute_api=True, client=client, retriever=retriever)
            run_pilot(config, execute_api=True, client=client, retriever=retriever)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(summary["generation_statuses"], {"completed": 1})
        self.assertTrue((root / "answers").is_dir())
        self.assertEqual(summary["extraction_statuses"], {"validated_structure": 1})

    def test_cs391_preservation_guard_is_read_only(self):
        from cs388.experiments.check_preservation import check_preservation
        result = check_preservation()
        self.assertTrue(result["passed"], result)

    def test_original_record_tampering_is_detected(self):
        record = seal_record({"answer_id": "a_test", "answer_text": "original"})
        self.assertEqual(verify_record(record), record)
        record["answer_text"] = "changed"
        with self.assertRaisesRegex(ValueError, "integrity"):
            verify_record(record)
