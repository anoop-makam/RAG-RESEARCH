"""Offline revision tests using synthetic fixtures and mocked HTTP only."""

from copy import deepcopy
import csv
from io import BytesIO, StringIO
import json
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from src.generation import GenerationConfig
from cs388.config import ROOT
from cs388.data import file_sha256
from cs388.experiments.run_revision import (ANSWER_HUMAN_FIELDS, CLAIM_HUMAN_FIELDS,
                                           load_inputs, process_pilot, write_review_csv)
from cs388.revision import (VERSION, RevisionClient, RevisionError, apply_decisions, build_messages,
                            model_verifications, plan_revision, revise_answer)
from cs388.tests.fixtures import OfflineFixture
from cs388.tests.test_llm import response


class RevisionTests(OfflineFixture):
    def setUp(self):
        super().setUp()
        self.settings = json.loads((ROOT / "cs388/step4_v1/config.json").read_text())
        self.original = {"answer_id": "a_synthetic", "answer_text": "Lyon is the capital of France.", "question_id": "q_synthetic"}
        self.claims = [self.claim("c_one", self.original["answer_text"], 0)]
        self.verifications = {"c_one": self.verification("c_one", "contradicted")}
        self.cache_number = 0

    def claim(self, cid, span, start):
        return {"claim_id": cid, "claim_text": span, "parent_answer_id": "a_synthetic",
                "original_span": span, "start": start, "end": start + len(span)}

    def verification(self, cid, label=None, status="judged"):
        return {"claim_id": cid, "original_status": status, "original_label": label,
                "processing_status": status, "effective_label": label,
                "verification_id": "v_" + cid, "derived_record_id": "derived_" + cid,
                "explanation": "Synthetic model reasoning.", "citations": [],
                "evidence": [{"passage_id": "p_replacement", "rank": 1,
                              "text": "Paris is the capital of France."}]}

    def make_client(self, action="qualify", *, quote=None, raw=None, finish="stop", execute_api=True):
        self.cache_number += 1
        plan = plan_revision(self.original, self.claims, self.verifications)
        decisions = [{"group_id": g["group_id"], "action": action, "reason": "Synthetic revision reason.",
                      "replacement_quote": quote} for g in plan["groups"] if g["eligible"]]
        text = raw if raw is not None else json.dumps({"decisions": decisions})
        transport = Mock(return_value=response(text, finish))
        client = RevisionClient(GenerationConfig(api_key="unit-secret-key", requests_per_minute=0),
                                self.directory / f"cache-{self.cache_number}", execute_api=execute_api, transport=transport)
        return client, transport

    def revise(self, client, *, dry_run=False):
        return revise_answer("What is France's capital?", self.original, self.claims,
                             self.verifications, client, self.settings, dry_run=dry_run)

    def test_supported_only_answer_preserved_without_api(self):
        self.verifications["c_one"] = self.verification("c_one", "supported")
        client = Mock()
        result = self.revise(client)
        client.complete.assert_not_called()
        self.assertEqual(result["status"], "preserved_unchanged")
        self.assertEqual(result["revised_text"], self.original["answer_text"])
        self.assertEqual(result["revised_answer_id"], self.original["answer_id"])
        self.assertEqual(result["retained_claim_ids"], ["c_one"])
        self.assertEqual(result["token_usage"]["request_attempts"], 0)

    def test_contradicted_with_exact_supported_replacement(self):
        quote = {"passage_id": "p_replacement", "quote": "Paris is the capital of France."}
        client, _ = self.make_client("correct", quote=quote)
        result = self.revise(client)
        self.assertEqual(result["status"], "revised")
        self.assertEqual(result["revised_text"], quote["quote"])
        self.assertEqual(result["changed_claim_ids"], ["c_one"])
        self.assertEqual(result["claim_trace"][0]["verification_id"], "v_c_one")
        self.assertTrue(result["new_claims"][0]["requires_independent_verification"])

    def test_contradicted_without_replacement_removed_with_abstention_fallback(self):
        client, _ = self.make_client("remove")
        result = self.revise(client)
        self.assertEqual(result["removed_claim_ids"], ["c_one"])
        self.assertEqual(result["revised_text"], "Insufficient evidence.")
        self.assertTrue(result["full_answer_abstention_added"])
        self.assertEqual(result["new_claims"], [])

    def test_insufficient_is_qualified_not_declared_false(self):
        self.verifications["c_one"] = self.verification("c_one", "insufficient_evidence")
        client, _ = self.make_client("qualify")
        result = self.revise(client)
        self.assertEqual(result["revised_text"], self.settings["policy"]["qualification_prefix"] + self.original["answer_text"])
        self.assertNotIn("false", result["revised_text"])
        self.assertEqual(result["claim_trace"][0]["action"], "qualify")

    def test_invalid_uncertain_and_unresolved_verification_preserved(self):
        for status in ("invalid_response", "api_error", "uncertain", "unresolved", "truncated"):
            self.verifications["c_one"] = self.verification("c_one", None, status)
            client = Mock()
            result = self.revise(client)
            self.assertEqual(result["status"], "preserved_unchanged")
            self.assertEqual(result["revised_text"], self.original["answer_text"])
            client.complete.assert_not_called()

    def test_supported_review_flags_do_not_trigger_hidden_human_driven_revision(self):
        self.verifications["c_one"] = self.verification("c_one", "supported")
        self.verifications["c_one"].update(human_evidence_support="contradicted", human_factuality="false",
                                           support_review={"requires_targeted_support_review": True})
        client = Mock()
        result = self.revise(client)
        self.assertEqual(result["status"], "preserved_unchanged")
        client.complete.assert_not_called()

    def test_overlapping_actionable_claims_one_transactional_group(self):
        text = "A and B are disputed."
        self.original["answer_text"] = text
        self.claims = [self.claim("c_one", text, 0), self.claim("c_two", text, 0)]
        self.verifications = {cid: self.verification(cid, "insufficient_evidence") for cid in ("c_one", "c_two")}
        client, _ = self.make_client("qualify")
        result = self.revise(client)
        self.assertEqual(len(result["edits"]), 1)
        self.assertEqual(len(result["changed_claim_ids"]), 2)
        self.assertEqual(result["revised_text"].count(self.settings["policy"]["qualification_prefix"]), 1)

    def test_multiple_claims_same_sentence_protect_supported_overlap(self):
        text = "A is supported and B is uncertain."
        self.original["answer_text"] = text
        self.claims = [self.claim("c_one", text, 0), self.claim("c_two", text, 0)]
        self.verifications = {"c_one": self.verification("c_one", "supported"),
                              "c_two": self.verification("c_two", "insufficient_evidence")}
        client = Mock()
        result = self.revise(client)
        self.assertEqual(result["status"], "preserved_unchanged")
        self.assertEqual(result["preservation_reason"], "protected_overlap_blocks_revision")
        self.assertEqual(set(result["retained_claim_ids"]), {"c_one", "c_two"})
        client.complete.assert_not_called()

    def test_disjoint_edit_preserves_other_sentence_exactly(self):
        first, second = "A is supported. ", "B is not established."
        self.original["answer_text"] = first + second
        self.claims = [self.claim("c_one", first, 0), self.claim("c_two", second, len(first))]
        self.verifications = {"c_one": self.verification("c_one", "supported"),
                              "c_two": self.verification("c_two", "insufficient_evidence")}
        client, _ = self.make_client("qualify")
        result = self.revise(client)
        self.assertTrue(result["revised_text"].startswith(first))
        self.assertEqual(result["retained_claim_ids"], ["c_one"])

    def test_new_claims_only_verbatim_source_candidates_and_no_freeform_additions(self):
        client, _ = self.make_client("correct", quote={"passage_id": "p_replacement", "quote": "Paris is on Mars."})
        result = self.revise(client)
        self.assertEqual(result["status"], "invalid_response")
        self.assertIsNone(result["revised_text"])
        client, _ = self.make_client(raw='{"decisions":[],"revised_answer":"Invented facts."}')
        self.assertEqual(self.revise(client)["status"], "invalid_response")

    def test_false_correction_guard_rejects_editing_supported_group(self):
        plan = plan_revision(self.original, self.claims, self.verifications)
        raw = json.dumps({"decisions": [{"group_id": "protected_claim_group", "action": "correct",
            "reason": "Do not allow this.", "replacement_quote": {"passage_id": "p_replacement", "quote": "Paris is the capital of France."}}]})
        with self.assertRaises(RevisionError):
            apply_decisions(raw, self.original, self.claims, self.verifications, plan, self.settings["policy"])
        client, _ = self.make_client("remove")
        result = self.revise(client)
        self.assertTrue(result["false_correction_review_required"])
        self.assertEqual(result["false_correction_status"], "not_assessed")

    def test_wrong_verifier_label_can_harm_a_true_claim_and_is_not_hidden(self):
        # Synthetic known-true original; its intentionally wrong model label is
        # not a human/gold input to the automated condition.
        self.original["answer_text"] = "Paris is the capital of France."
        self.claims = [self.claim("c_one", self.original["answer_text"], 0)]
        client, _ = self.make_client("remove")
        result = self.revise(client)
        self.assertEqual(result["removed_claim_ids"], ["c_one"])
        self.assertEqual(result["original_text"], "Paris is the capital of France.")
        self.assertTrue(result["false_correction_review_required"])
        self.assertEqual(result["false_correction_status"], "not_assessed")

    def test_reference_and_human_label_isolation(self):
        self.verifications["c_one"] = self.verification("c_one", "insufficient_evidence")
        client, _ = self.make_client("qualify")
        first = self.revise(client, dry_run=True)
        self.verifications["c_one"]["human_factuality"] = "HUMAN_SENTINEL"
        self.claims[0]["human_notes"] = "ANOTHER_SENTINEL"
        second = self.revise(client, dry_run=True)
        self.assertEqual(first["llm"]["cache_key"], second["llm"]["cache_key"])
        self.assertNotIn("SENTINEL", json.dumps(second["llm"]["payload"]))
        self.original["answers"] = {"text": ["REFERENCE_SENTINEL"]}
        with self.assertRaises(ValueError):
            self.revise(client, dry_run=True)

    def test_original_records_immutable_and_cache_stage_version_isolated(self):
        before = deepcopy((self.original, self.claims, self.verifications))
        client, transport = self.make_client("remove")
        first, second = self.revise(client), self.revise(client)
        self.assertEqual(before, (self.original, self.claims, self.verifications))
        self.assertEqual(first["revised_answer_id"], second["revised_answer_id"])
        self.assertTrue(second["llm"]["cache_hit"])
        self.assertEqual(first["llm"]["logical_stage"], "selective_revision")
        self.assertEqual(first["llm"]["prompt_version"], VERSION)
        self.assertEqual(first["llm"]["linkage"]["logical_stage"], "selective_revision")
        transport.assert_called_once()
        changed = deepcopy(self.settings); changed["max_output_tokens"] = 512
        planned = revise_answer("What is France's capital?", self.original, self.claims,
                                self.verifications, client, changed, dry_run=True)
        self.assertNotEqual(first["llm"]["cache_key"], planned["llm"]["cache_key"])

    def test_api_gate_error_and_truncation(self):
        client, transport = self.make_client("remove", execute_api=False)
        self.assertEqual(self.revise(client, dry_run=True)["status"], "dry_run_pending_revision")
        transport.assert_not_called()
        with self.assertRaises(PermissionError):
            self.revise(client)
        client, _ = self.make_client("remove", finish="length")
        self.assertEqual(self.revise(client)["status"], "truncated")
        client, transport = self.make_client("remove")
        transport.side_effect = HTTPError("https://example.invalid", 401, "private", {}, BytesIO(b'{}'))
        result = self.revise(client)
        self.assertEqual(result["status"], "api_error")
        self.assertEqual(result["original_text"], self.original["answer_text"])
        self.assertIsNone(result["revised_answer_id"])

    def test_pilot_resume_and_blank_independent_worksheet(self):
        client, transport = self.make_client("remove")
        bundle = {"question": "Synthetic question?", "original": self.original,
                  "claims": self.claims, "verifications": self.verifications}
        with patch("sys.stdout", new=StringIO()):
            summary, output = process_pilot([bundle], client, self.settings, self.directory / "pilot", dry_run=False)
            repeated, _ = process_pilot([bundle], client, self.settings, self.directory / "pilot", dry_run=False)
        self.assertEqual(summary, repeated); transport.assert_called_once()
        changed = deepcopy(bundle)
        changed["verifications"]["c_one"]["effective_label"] = "supported"
        with self.assertRaises(ValueError), patch("sys.stdout", new=StringIO()):
            process_pilot([changed], client, self.settings, self.directory / "pilot", dry_run=False)
        with (output / "before_after_review.csv").open(newline='') as f:
            row = next(csv.DictReader(f))
        self.assertTrue(all(not row[k] for k in ANSWER_HUMAN_FIELDS))
        path = self.directory / "claims.csv"
        write_review_csv(path, [{"claim_id": "c_test", "model_label": "supported"}], "claim_id", CLAIM_HUMAN_FIELDS)
        with path.open(newline='') as f: rows = list(csv.DictReader(f))
        rows[0]["human_evidence_support"] = "insufficient_evidence"
        rows[0]["review_status"] = "reviewed"
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        write_review_csv(path, [{"claim_id": "c_test", "model_label": "supported"}], "claim_id", CLAIM_HUMAN_FIELDS)
        self.assertIn("insufficient_evidence", path.read_text())

    def test_real_pilot_has_one_actionable_answer_and_nine_preserved(self):
        bundles, context, _, _ = load_inputs()
        self.assertEqual(len(bundles), 10)
        self.assertTrue(all(isinstance(c["claim_text"], str) and c["claim_text"] for c in context.values()))
        plans = [plan_revision(b["original"], b["claims"], b["verifications"]) for b in bundles]
        self.assertEqual(sum(p["requires_api"] for p in plans), 1)
        self.assertEqual(sum(len(p["actionable_claim_ids"]) for p in plans), 1)
        self.assertEqual(sum(c["original_model_status"] == "invalid_response" and c["derived_processing_status"] == "unresolved" for c in context.values()), 4)
        self.assertEqual(sum(c["support_review_flags"]["requires_targeted_support_review"] for c in context.values()), 2)
        from cs388.experiments.check_preservation import check_preservation
        self.assertTrue(check_preservation()["passed"])
