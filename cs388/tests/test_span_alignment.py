"""Pure offline alignment tests; do not relax the frozen extraction validator."""

from copy import deepcopy
import unittest

from cs388.experiments.recover_claim_spans import align_spans


class SpanAlignmentTests(unittest.TestCase):
    def batch(self, span, start=0, end=1):
        return {"claims": [{"source_span": span, "start": start, "end": end,
                            "claim_text": "Do not change this claim."}]}

    def test_unique_exact_span_repairs_only_offsets_without_mutation(self):
        text = "Alex Pettyfer plays Alex Rider in the movie Stormbreaker."
        batch = self.batch(text, 0, 53)
        original = deepcopy(batch)
        fixed, logs, complete = align_spans(batch, text)
        self.assertTrue(complete)
        self.assertEqual(batch, original)
        self.assertEqual(fixed["claims"][0]["end"], 57)
        self.assertEqual(fixed["claims"][0]["claim_text"], batch["claims"][0]["claim_text"])
        self.assertEqual(logs[0]["model_end"], 53)

    def test_repeated_span_without_valid_original_offsets_rejected(self):
        _, logs, complete = align_spans(self.batch("yes", 8, 99), "yes yes")
        self.assertFalse(complete)
        self.assertEqual(logs[0]["status"], "ambiguous_repeated_span")

    def test_repeated_span_with_valid_original_coordinates_retained(self):
        fixed, logs, complete = align_spans(self.batch("yes", 4, 7), "yes yes")
        self.assertTrue(complete)
        self.assertEqual(fixed["claims"][0]["start"], 4)
        self.assertEqual(logs[0]["status"], "original_offsets_valid")

    def test_no_fuzzy_matching_or_quote_normalization(self):
        for span in ("fleming", "Fleming discovered penicillin", ""):
            _, _, complete = align_spans(self.batch(span), "Fleming discovered Penicillin.")
            self.assertFalse(complete)

    def test_unicode_character_not_byte_offsets(self):
        fixed, _, complete = align_spans(self.batch("Élodie", 0, 7), "Élodie left.")
        self.assertTrue(complete)
        self.assertEqual(fixed["claims"][0]["end"], 6)

    def test_invalid_schema_and_zero_claims(self):
        with self.assertRaises(ValueError):
            align_spans({"claims": "invalid"}, "answer")
        _, logs, complete = align_spans({"claims": []}, "answer")
        self.assertTrue(complete)
        self.assertEqual(logs, [])
