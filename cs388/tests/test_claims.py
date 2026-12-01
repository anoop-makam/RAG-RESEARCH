"""Synthetic extraction tests validate representation, not real LLM quality."""

from copy import deepcopy
import json
from unittest.mock import Mock

from cs388.claims import ExtractionError, extract_claims, validate_claims
from cs388.data import NQDataset
from cs388.llm import StageLLM
from cs388.tests.fixtures import OfflineFixture
from cs388.tests.test_llm import response
from src.generation import GenerationConfig


class ClaimTests(OfflineFixture):
    def setUp(self):
        super().setUp()
        dataset = NQDataset(self.config)
        self.item = dataset.input_records(dataset.select(), "development")[0]
        self.text = "In 1928, Fleming discovered penicillin and did not invent relativity."
        self.answer = {**self.item, "answer_id": "cs388_a_synthetic", "answer_text": self.text, "status": "completed"}
        common = {"source_span": self.text, "start": 0, "end": len(self.text),
                  "entities": ["Fleming"], "temporal_qualifiers": ["1928"],
                  "decontextualization_notes": ["Split the original compound statement without adding information."],
                  "uncertainty": ""}
        self.batch = {"complete": True, "uncertainties": [], "claims": [
            {**deepcopy(common), "claim_text": "In 1928, Fleming discovered penicillin."},
            {**deepcopy(common), "claim_text": "In 1928, Fleming did not invent relativity."}]}

    def validate(self, batch=None):
        return validate_claims(json.dumps(self.batch if batch is None else batch), self.answer, self.item)

    def client(self, text, finish="stop"):
        self.client_number = getattr(self, "client_number", 0) + 1
        return StageLLM(GenerationConfig(api_key="unit-secret-key", requests_per_minute=0),
                        self.directory / f"cache-{self.client_number}", execute_api=True,
                        transport=Mock(return_value=response(text, finish)))

    def test_compound_decomposition_lineage_entities_dates_negation(self):
        claims, warnings = self.validate()
        self.assertEqual(len(claims), 2)
        self.assertEqual([c["claim_order"] for c in claims], [1, 2])
        self.assertEqual(claims[0]["temporal_qualifiers"], ["1928"])
        self.assertEqual(claims[0]["entities"], ["Fleming"])
        self.assertIn("did not", claims[1]["claim_text"])
        self.assertTrue(all(c["parent_answer_id"] == self.answer["answer_id"] for c in claims))
        self.assertTrue(all(c["original_span"] == self.text[c["start"]:c["end"]] for c in claims))
        self.assertTrue(all(c["decontextualized"] for c in claims))
        self.assertEqual(claims, self.validate()[0])
        self.assertEqual(warnings, [])

    def test_one_zero_and_abstained_answers(self):
        one = deepcopy(self.batch); one["claims"] = one["claims"][:1]
        self.assertEqual(len(self.validate(one)[0]), 1)
        zero = {"complete": True, "uncertainties": [], "claims": []}
        self.assertEqual(self.validate(zero)[0], [])
        answer = dict(self.answer, answer_text="Insufficient evidence.")
        client = Mock()
        result = extract_claims(self.item, answer, client)
        self.assertEqual(result["status"], "skipped_abstention")
        self.assertEqual(result["claim_count"], 0)
        client.complete.assert_not_called()
        result = extract_claims(self.item, self.answer, self.client(json.dumps(zero)))
        self.assertEqual(result["claim_count"], 0)

    def test_duplicate_and_bad_offsets_rejected_as_whole_batch(self):
        duplicate = deepcopy(self.batch); duplicate["claims"][1] = deepcopy(duplicate["claims"][0])
        with self.assertRaisesRegex(ExtractionError, "duplicate_claim"):
            self.validate(duplicate)
        for start, end in ((1, len(self.text)), (-1, 4), (False, len(self.text)), (0, len(self.text) + 1)):
            bad = deepcopy(self.batch); bad["claims"][0].update(start=start, end=end)
            with self.assertRaisesRegex(ExtractionError, "offsets"):
                self.validate(bad)

    def test_malformed_missing_incomplete_and_duplicate_json_keys(self):
        for text in ("not JSON", '{"claims": [', '{}',
                     '{"claims":[],"complete":true,"complete":true,"uncertainties":[]}',
                     '{"claims":[],"complete":false,"uncertainties":[]}'):
            result = extract_claims(self.item, self.answer, self.client(text))
            self.assertEqual(result["status"], "error")
            self.assertIsNone(result["claim_count"])
            self.assertEqual(result["claims"], [])

    def test_uncertainty_and_changed_qualifier_flagged_for_review(self):
        uncertain = deepcopy(self.batch)
        uncertain["uncertainties"] = ["Possible omitted proposition; inspect manually."]
        uncertain["claims"][0]["uncertainty"] = "Temporal attachment ambiguous."
        uncertain["claims"][1]["entities"] = ["Einstein"]
        claims, warnings = self.validate(uncertain)
        self.assertTrue(warnings)
        self.assertTrue(all(c["extraction_status"] == "needs_review" for c in claims))
        self.assertIn("qualifier_not_preserved_in_inputs_and_claim", claims[1]["issues"])
        unexplained = deepcopy(self.batch); unexplained["claims"][0]["decontextualization_notes"] = []
        self.assertIn("unexplained_decontextualization", self.validate(unexplained)[0][0]["issues"])
        changed_number = deepcopy(self.batch)
        changed_number["claims"][0]["claim_text"] = "In 1930, Fleming discovered penicillin."
        self.assertIn("numeric_qualifier_added_or_changed", self.validate(changed_number)[0][0]["issues"])

    def test_truncation_and_lineage_errors(self):
        result = extract_claims(self.item, self.answer, self.client(json.dumps(self.batch), "length"))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["type"], "truncated_response")
        with self.assertRaisesRegex(ValueError, "lineage"):
            extract_claims(self.item, dict(self.answer, question_id="different"), Mock())

    def test_unicode_codepoint_offsets(self):
        text = "Élodie did not leave in 2020."
        answer = dict(self.answer, answer_text=text)
        batch = {"complete": True, "uncertainties": [], "claims": [{
            "claim_text": text, "source_span": text, "start": 0, "end": len(text),
            "entities": ["Élodie"], "temporal_qualifiers": ["2020"],
            "decontextualization_notes": [], "uncertainty": ""}]}
        claims, _ = validate_claims(json.dumps(batch), answer, self.item)
        self.assertFalse(claims[0]["decontextualized"])
        batch["claims"][0]["end"] = len(text.encode("utf-8"))
        with self.assertRaises(ExtractionError):
            validate_claims(json.dumps(batch), answer, self.item)
