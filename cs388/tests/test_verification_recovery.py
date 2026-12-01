"""Offline regression tests; never call a provider or alter pilot artifacts."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from cs388.config import ROOT
from cs388.experiments.recover_verification import recover_record
from cs388.verification_recovery import (align_quote, ellipsis_review_candidate,
                                         recover_json, support_review_flags)


def judgment(quote="Austria-Hungary", label="supported"):
    return {"label": label, "uncertain": False, "uncertainty_reason": "",
            "explanation": "Keep this original explanation unchanged.",
            "citations": [{"passage_id": "p_synthetic", "quote": quote, "relation": "supports"}]}


def record(data=None, *, text="Austria - Hungary was an empire.", raw=None):
    data = judgment() if data is None else data
    return {"claim_id": "cs388_c_synthetic", "claim_text": "A synthetic claim.",
            "parent_answer_id": "a_synthetic", "question_id": "q_synthetic",
            "verification_id": "v_synthetic", "record_sha256": "synthetic-original",
            "status": "invalid_response", "label": None,
            "error": {"type": "quotation_not_in_passage"}, "citations": [],
            "evidence": [{"passage_id": "p_synthetic", "text": text, "rank": 1, "similarity_score": .8}],
            "extraction_review": {"requires_extraction_review": True},
            "llm": {"text": json.dumps(data) if raw is None else raw, "status": "completed", "finish_reason": "stop",
                    "truncated": False, "input_tokens": 100, "output_tokens": 50, "cache_key": "mock-key"}}


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        for target in ("socket.create_connection", "socket.socket.connect", "cs388.llm.http_transport"):
            blocker = patch(target, side_effect=AssertionError("Network forbidden"))
            blocker.start(); self.addCleanup(blocker.stop)

    def test_unique_exact_quote_and_original_offsets(self):
        result = align_quote("Austria", "In Austria today.")
        self.assertEqual(result["status"], "original_exact")
        self.assertEqual((result["start"], result["end"]), (3, 10))

    def test_dash_spacing_and_unicode_punctuation(self):
        source = "Here is “Austria - Hungary” in context."
        result = align_quote('"Austria-Hungary"', source)
        self.assertEqual(result["status"], "recovered_formatting")
        self.assertEqual(result["original_quote"], '"Austria-Hungary"')
        self.assertEqual(result["recovered_quote"], "“Austria - Hungary”")
        self.assertEqual(source[result["start"]:result["end"]], result["recovered_quote"])
        self.assertEqual(align_quote("Austria-Hungary", "Austria–Hungary")["status"], "recovered_formatting")

    def test_whitespace_normalization_and_character_mapping(self):
        source = "Élodie\u00a0\u00a0did\nnot leave."
        aligned = align_quote("Élodie did not leave.", source)
        self.assertEqual(aligned["status"], "recovered_formatting")
        self.assertEqual((aligned["start"], aligned["end"]), (0, len(source)))

    def test_literal_and_normalized_ambiguity_stay_unresolved(self):
        for quote, source in (("Austria", "Austria and Austria"),
                              ("Austria-Hungary", "Austria - Hungary and Austria – Hungary")):
            result = align_quote(quote, source)
            self.assertEqual(result["status"], "unresolved")
            self.assertIn("ambiguous", result["reason"])

    def test_no_semantic_fuzzy_matching_or_word_fragment_alignment(self):
        for quote, source in (("He did leave", "He did not leave"), ("1930", "1928"),
                              ("Ann", "Anna"), ("a--b", "a-b"), ("germany", "Germany")):
            self.assertEqual(align_quote(quote, source)["status"], "unresolved")

    def test_ellipsis_expansion_is_a_review_candidate_never_recovered(self):
        source = "A (important qualifier), B and C."
        quote = "A ... B and C."
        self.assertEqual(align_quote(quote, source)["status"], "unresolved")
        candidate = ellipsis_review_candidate(quote, source)
        self.assertFalse(candidate["automatically_accepted"])
        self.assertEqual(candidate["exact_source_context"], source)
        self.assertIn("important qualifier", candidate["omitted_source_gaps"][0]["text"])
        self.assertIsNone(ellipsis_review_candidate("A ... B", "A then B and A then B"))

    def test_valid_json_is_unchanged(self):
        raw = json.dumps(judgment())
        result = recover_json(raw)
        self.assertEqual(result["status"], "original_valid_json")
        self.assertEqual(result["recovered_text"], raw)
        self.assertEqual(result["edits"], [])

    def test_narrow_quote_delimiter_escape_repair_preserves_values(self):
        data = judgment("Literal source quote")
        raw = json.dumps(data).replace('"quote": "Literal source quote"', '"quote": \\"Literal source quote\\"')
        result = recover_json(raw)
        self.assertEqual(result["status"], "recovered_delimiter_escaping")
        self.assertEqual(result["parsed"], data)
        self.assertEqual(len(result["edits"]), 2)
        self.assertTrue(all(e["deleted_text"] == "\\" and not e["inserted_text"] for e in result["edits"]))
        deleted = {e["original_start"] for e in result["edits"]}
        self.assertEqual("".join(c for i, c in enumerate(raw) if i not in deleted), result["recovered_text"])

    def test_incomplete_ambiguous_and_other_malformed_json_not_invented(self):
        for raw in ('{"label": "supported"', 'not JSON', '{"label":"supported","label":"contradicted"}',
                    '{"quote": \\"part\\", "label":', '{"label": \\"supported\\"}'):
            self.assertEqual(recover_json(raw)["status"], "unresolved")

    def test_format_recovery_preserves_original_model_judgment(self):
        original = record(); before = deepcopy(original)
        derived = recover_record(original)
        self.assertEqual(original, before)
        self.assertEqual(derived["status"], "recovered_judgment")
        self.assertEqual(derived["label"], "supported")
        self.assertEqual(derived["explanation"], judgment()["explanation"])
        self.assertEqual(derived["original_verification"]["status"], "invalid_response")
        self.assertEqual(derived["quotation_recovery"][0]["original_quote"], "Austria-Hungary")
        self.assertEqual(derived["citations"][0]["quote"], "Austria - Hungary")

    def test_hallmark_support_flag_is_independent_of_valid_quote_and_label(self):
        original = record(text="DirecTV 1312 (HD) 312 (SD)")
        original.update(claim_text="The Hallmark Channel is on DirecTV channel 1312 (HD)",
                        status="judged", label="supported", explanation="Original model reasoning.",
                        uncertainty_reason="", citations=[{"passage_id": "p_synthetic", "quote": "DirecTV 1312 (HD) 312 (SD)"}])
        derived = recover_record(original)
        self.assertEqual(derived["label"], "supported")
        self.assertEqual(derived["status"], "unchanged_judgment")
        flags = derived["support_review"]
        self.assertTrue(flags["requires_targeted_support_review"])
        self.assertTrue(flags["all_original_citations_exact"])
        self.assertEqual(flags["full_claim_support"], "requires_human_review")
        self.assertEqual(flags["outside_corpus_factual_truth"], "not_assessed")
        original["claim_text"] = "The Hallmark Channel is on DirecTV channel 312 (SD)"
        self.assertTrue(support_review_flags(original)["requires_targeted_support_review"])

    def test_actual_five_responses_have_conservative_recovery_outcomes(self):
        candidates = list((ROOT / "cs388/results/verification/cs388-claim-verification-v1").glob(
            "verification_*/pilot/verification_results.jsonl"))
        self.assertEqual(len(candidates), 1)
        records = [json.loads(s) for s in candidates[0].read_text().splitlines()]
        invalid = [r for r in records if r["status"] == "invalid_response"]
        self.assertEqual(len(invalid), 5)
        results = [recover_record(r) for r in invalid]
        self.assertEqual(sum(r["status"] == "recovered_judgment" for r in results), 1)
        for original, derived in zip(invalid, results):
            if "Stormbreaker" in original["claim_text"]:
                self.assertEqual(derived["label"], "supported")
                self.assertEqual(len(derived["json_recovery"]["edits"]), 2)
                self.assertEqual(derived["citations"][0]["quote"], "The film stars Alex Pettyfer as Alex Rider")
            else:
                self.assertEqual(derived["status"], "unresolved")
                self.assertIsNone(derived["label"])
                self.assertTrue(derived["quotation_recovery"][0]["source_context_candidate"]["candidate_only"])

    def test_truncated_or_api_error_cannot_be_recovered_as_a_label(self):
        original = record()
        original["llm"]["truncated"] = True
        derived = recover_record(original)
        self.assertEqual(derived["status"], "unresolved")
        self.assertIsNone(derived["label"])
