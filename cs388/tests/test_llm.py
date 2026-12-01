"""Stage-client tests with fake HTTP and clock; no paid requests."""

from dataclasses import replace
from io import BytesIO
import json
from unittest.mock import Mock
from urllib.error import HTTPError

from src.generation import GenerationConfig
from cs388.llm import StageLLM
from cs388.tests.fixtures import OfflineFixture


def response(text="A factual answer.", finish="stop", usage=True):
    body = {"id": "mock-response", "model": "mock-model-version", "system_fingerprint": "mock-fingerprint",
            "choices": [{"message": {"content": text}, "finish_reason": finish}]}
    if usage:
        body["usage"] = {"prompt_tokens": 12, "completion_tokens": 7}
    return body, {"x-request-id": "mock-request"}


class Clock:
    def __init__(self):
        self.now = 0.
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


class LLMTests(OfflineFixture):
    def setUp(self):
        super().setUp()
        self.messages = [{"role": "system", "content": "Custom stage instruction."},
                         {"role": "user", "content": json.dumps({"question": "What happened?"})}]
        self.settings = GenerationConfig(api_key="unit-secret-key", requests_per_minute=0)

    def client(self, transport=None, **kwargs):
        return StageLLM(self.settings, self.directory / "stage-cache", execute_api=True,
                        transport=transport or Mock(return_value=response()), **kwargs)

    def call(self, client, **kwargs):
        values = dict(stage="initial_answer", messages=self.messages, prompt_version="test-v1",
                      linkage={"question_id": "q_unit"}, max_output_tokens=256)
        values.update(kwargs)
        return client.complete(**values)

    def test_custom_messages_and_explicit_execution_gate(self):
        transport = Mock(return_value=response())
        client = StageLLM(self.settings, self.directory / "cache", transport=transport)
        planned = self.call(client, dry_run=True)
        self.assertEqual(planned["payload"]["messages"], self.messages)
        self.assertEqual(planned["payload"]["max_completion_tokens"], 256)
        self.assertEqual(planned["status"], "dry_run")
        self.assertEqual(planned["request_attempts"], 0)
        with self.assertRaises(PermissionError):
            self.call(client)
        transport.assert_not_called()

    def test_cache_identity_and_stage_version_budget_lineage_isolation(self):
        transport = Mock(return_value=response())
        client = self.client(transport)
        first = self.call(client)
        second = self.call(client)
        self.assertEqual(first["cache_key"], second["cache_key"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["new_request_attempts"], 0)
        self.assertEqual(second["new_input_tokens"], 0)
        self.assertEqual(second["input_tokens"], 12)
        transport.assert_called_once()
        variants = [self.call(client, stage="atomic_claim_extraction"),
                    self.call(client, prompt_version="test-v2"),
                    self.call(client, max_output_tokens=128),
                    self.call(client, linkage={"question_id": "q_other"})]
        self.assertEqual(len({first["cache_key"], *(r["cache_key"] for r in variants)}), 5)
        self.assertTrue((self.directory / "stage-cache/atomic_claim_extraction").is_dir())

    def test_token_latency_and_provider_metadata(self):
        clock = Clock()
        def transport(*args):
            clock.now += .25
            return response("  Whole answer.\n")
        record = self.call(self.client(transport, clock=clock, sleep=clock.sleep))
        self.assertEqual(record["text"], "  Whole answer.\n")
        self.assertEqual((record["input_tokens"], record["output_tokens"]), (12, 7))
        self.assertAlmostEqual(record["stage_latency_ms"], 250.)
        self.assertAlmostEqual(record["attempts"][0]["latency_ms"], 250.)
        self.assertEqual(record["response_model"], "mock-model-version")
        self.assertEqual(record["request_id"], "mock-request")
        self.assertNotIn("unit-secret-key", json.dumps(record))

    def test_temporary_retry_and_sanitized_errors(self):
        clock = Clock()
        error = HTTPError("https://example.invalid", 503, "do not log raw message", {},
                          BytesIO(b'{"error":{"message":"unit-secret-key"}}'))
        transport = Mock(side_effect=[error, response()])
        record = self.call(self.client(transport, sleep=clock.sleep, clock=clock))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["request_attempts"], 2)
        self.assertEqual(clock.waits, [1.])
        self.assertEqual(record["attempts"][0]["error"]["http_status"], 503)
        self.assertNotIn("unit-secret-key", json.dumps(record))

    def test_retry_after_cap_and_exhausted_retries(self):
        clock = Clock()
        error = HTTPError("https://example.invalid", 429, "private", {"Retry-After": "60"}, BytesIO(b'{}'))
        record = self.call(self.client(Mock(side_effect=error), sleep=clock.sleep, clock=clock))
        self.assertEqual(record["status"], "error")
        self.assertTrue(record["error"]["retry_deferred"])
        self.assertEqual(record["request_attempts"], 1)
        self.assertEqual(clock.waits, [])
        transport = Mock(side_effect=TimeoutError())
        record = self.call(self.client(transport, sleep=clock.sleep, clock=clock))
        self.assertEqual(record["request_attempts"], 3)
        self.assertEqual(record["error"]["type"], "network_error")

    def test_missing_truncated_and_unfinished_responses_are_not_completed(self):
        for text, finish in (("partial", "length"), ("", "length"), ("", "stop"),
                             ("some text", None), ("refused", "content_filter")):
            record = self.call(self.client(Mock(return_value=response(text, finish))))
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["truncated"], finish == "length")
            self.assertEqual(record["input_tokens"], 12)
        self.assertFalse((self.directory / "stage-cache/initial_answer").exists())

    def test_missing_usage_remains_unknown_and_pacing_recorded(self):
        client = self.client(Mock(return_value=response(usage=False)))
        record = self.call(client)
        self.assertIsNone(record["input_tokens"])
        clock = Clock()
        client = self.client(clock=clock, sleep=clock.sleep)
        client.config = replace(self.settings, requests_per_minute=60)
        self.call(client, prompt_version="paced-1")
        record = self.call(client, prompt_version="paced-2")
        self.assertEqual(record["pacing_wait_ms"], 1000.)
        self.assertEqual(record["stage_latency_ms"], 0.)

    def test_label_keys_and_secret_echo_are_rejected(self):
        messages = [self.messages[0], {"role": "user", "content": '{"answers":["secret reference"]}'}]
        with self.assertRaises(ValueError):
            self.call(self.client(), messages=messages, dry_run=True)
        transport = Mock(return_value=response("unit-secret-key"))
        record = self.call(self.client(transport))
        self.assertEqual(record["status"], "error")
        self.assertNotIn("unit-secret-key", json.dumps(record))
