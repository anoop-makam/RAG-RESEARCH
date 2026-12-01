"""Prompt-aware stage client; paid transport requires explicit authorization.

Only sanitized errors are persisted. API text is cached separately by stage,
exact payload, model, prompt version and lineage; caches are never shared with CS391.
"""

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
import socket
import time
from urllib.error import HTTPError, URLError

from src.generation import (GenerationConfig, api_error_details, http_transport,
                            json_hash, parse_response, request_payload, retry_after_seconds)
from cs388.config import artifact_path
from cs388.schemas import SCHEMA_VERSION, check_no_labels, write_once


def configuration(settings, *, api_key=None):
    """Frozen public settings; credentials only from environment or test injection.

    Does not read or alter the root .env; model settings are not overridden by env.
    """
    provider = settings["provider"]
    key_name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    key = (os.getenv("CS388_API_KEY") or os.getenv(key_name, "")) if api_key is None else api_key
    names = set(GenerationConfig.__dataclass_fields__) - {"api_key"}
    values = {name: value for name, value in settings.items() if name in names}
    return GenerationConfig(**values, api_key=key)


class StageLLM:
    def __init__(self, config, cache_dir, *, execute_api=False, transport=None, sleep=None, clock=None):
        self.config = config
        self.cache_dir = artifact_path(cache_dir)
        self.execute_api = execute_api
        self.transport = transport or http_transport
        self.sleep = sleep or time.sleep
        self.clock = clock or time.perf_counter
        self.last_start = None

    def complete(self, *, stage, messages, prompt_version, linkage, max_output_tokens, dry_run=False):
        if stage not in {"initial_answer", "atomic_claim_extraction"}:
            raise ValueError("Only generation and extraction are implemented.")
        if not isinstance(prompt_version, str) or not prompt_version.strip():
            raise ValueError("A versioned prompt is required.")
        if not isinstance(messages, list) or len(messages) < 2 or messages[0].get("role") != "system":
            raise ValueError("Custom messages require a system message and user data.")
        for message in messages:
            if set(message) != {"role", "content"} or message["role"] not in {"system", "user", "assistant"} or not isinstance(message["content"], str):
                raise ValueError("Invalid custom message schema.")
            if message["role"] == "user":
                try:
                    data = json.loads(message["content"])
                except ValueError:
                    data = None
                check_no_labels(data)
        check_no_labels(linkage)
        current = replace(self.config, max_output_tokens=max_output_tokens)
        payload = request_payload(current, messages)
        identity = {"schema_version": SCHEMA_VERSION, "stage": stage,
                    "prompt_version": prompt_version, "linkage": linkage,
                    "model_settings": current.public_settings(), "payload": payload}
        key = json_hash(identity)
        # Catch accidental credential insertion in messages/identity before persisting.
        if current.api_key and current.api_key in json.dumps(identity, ensure_ascii=False):
            raise ValueError("Credential found in request data; refusing to persist it.")
        record = {**identity, "cache_key": key, "cache_hit": False, "status": "dry_run" if dry_run else "pending",
                  "text": None, "error": None, "attempts": [], "request_attempts": 0,
                  "input_tokens": None, "output_tokens": None, "usage": {},
                  "stage_latency_ms": None, "total_latency_ms": None, "pacing_wait_ms": 0.,
                  "response_model": None, "response_id": None, "system_fingerprint": None,
                  "finish_reason": None, "truncated": False, "request_id": None,
                  "new_request_attempts": 0, "new_input_tokens": None, "new_output_tokens": None,
                  "request_policy": {name: getattr(current, name) for name in (
                      "timeout_seconds", "max_attempts", "backoff_seconds", "max_backoff_seconds", "requests_per_minute")},
                  "created_at_utc": datetime.now(timezone.utc).isoformat()}
        cache = artifact_path(self.cache_dir / stage / f"{key}.json")
        if dry_run:
            return record
        if not self.execute_api:
            raise PermissionError("API execution requires explicit --execute-api authorization.")
        if cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if (cached.get("cache_key") != key or cached.get("status") != "completed"
                    or cached.get("payload") != payload or cached.get("linkage") != linkage
                    or cached.get("stage") != stage or not cached.get("text") or cached.get("truncated")):
                raise ValueError("Invalid or incompatible stage cache.")
            cached.update(cache_hit=True, new_request_attempts=0, new_input_tokens=0, new_output_tokens=0)
            return cached
        current.require_key()
        endpoint = "messages" if current.provider == "anthropic" else "chat/completions"
        headers = {"Content-Type": "application/json"}
        if current.provider == "anthropic":
            headers.update({"x-api-key": current.api_key, "anthropic-version": "2023-06-01"})
        else:
            headers["Authorization"] = f"Bearer {current.api_key}"
        started = self.clock()
        for number in range(1, current.max_attempts + 1):
            waited = 0.
            if current.requests_per_minute and self.last_start is not None:
                waited = max(0., 60 / current.requests_per_minute - (self.clock() - self.last_start))
                if waited:
                    self.sleep(waited)
            record["pacing_wait_ms"] += waited * 1000
            self.last_start = self.clock()
            attempt_start = self.clock()
            record["request_attempts"] = number
            record["new_request_attempts"] = number
            retry_after, response_headers, parsed = None, {}, None
            try:
                response, response_headers = self.transport(current.base_url.rstrip("/") + "/" + endpoint,
                                                             headers, payload, current.timeout_seconds)
                # Capture known usage/finish metadata even if text is missing or cut off.
                if isinstance(response, dict):
                    raw_usage = response.get("usage") or {}
                    if isinstance(raw_usage, dict):
                        for target, source in (("input_tokens", "input_tokens" if current.provider == "anthropic" else "prompt_tokens"),
                                               ("output_tokens", "output_tokens" if current.provider == "anthropic" else "completion_tokens")):
                            count = raw_usage.get(source)
                            if type(count) is int and count >= 0:
                                record[target] = count
                    choices = response.get("choices")
                    finish = response.get("stop_reason") if current.provider == "anthropic" else (
                        choices[0].get("finish_reason") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None)
                    record["finish_reason"] = finish if isinstance(finish, str) else None
                    record["truncated"] = finish in {"length", "max_tokens"} if isinstance(finish, str) else False
                parsed = parse_response(current.provider, response)
                # Preserve the full provider text, including leading/trailing whitespace.
                if current.provider == "anthropic":
                    text = "".join(b.get("text", "") for b in response["content"] if b.get("type") == "text")
                else:
                    text = response["choices"][0]["message"]["content"]
                if current.api_key and current.api_key in text:
                    raise ValueError("Credential echo")
                record.update({name: parsed[name] for name in ("input_tokens", "output_tokens", "usage", "finish_reason", "response_model", "response_id", "system_fingerprint")})
                # Usage metadata is allowlisted: provider bodies may contain arbitrary fields.
                record["usage"] = {"input_tokens": parsed["input_tokens"], "output_tokens": parsed["output_tokens"]}
                record["text"] = text
                record["request_id"] = response_headers.get("x-request-id") or response_headers.get("request-id")
                if parsed["finish_reason"] in {"length", "max_tokens"}:
                    record["truncated"] = True
                    error = {"type": "truncated_response", "retryable": False}
                elif parsed["finish_reason"] not in {"stop", "end_turn", "stop_sequence"}:
                    error = {"type": "incomplete_response", "retryable": False}
                else:
                    error = None
            except HTTPError as exc:
                error = api_error_details(exc)
                retry_after = retry_after_seconds(exc.headers)
            except (URLError, TimeoutError, socket.timeout, ConnectionError):
                error = {"type": "network_error", "retryable": True}
            except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                error = {"type": "truncated_response" if record["truncated"] else "invalid_response", "retryable": False}
            record["attempts"].append({"attempt": number, "latency_ms": (self.clock() - attempt_start) * 1000,
                                       "error": error,
                                       "input_tokens": record["input_tokens"],
                                       "output_tokens": record["output_tokens"]})
            record["error"] = error
            if error is None:
                record["status"] = "completed"
                break
            record["status"] = "error"
            if retry_after is not None and retry_after > current.max_backoff_seconds:
                error.update(retry_deferred=True, retry_after_seconds=retry_after)
                break
            if not error["retryable"] or number == current.max_attempts:
                break
            delay = max(current.backoff_seconds * 2 ** (number - 1), retry_after or 0.)
            self.sleep(min(delay, current.max_backoff_seconds))
        record["total_latency_ms"] = (self.clock() - started) * 1000
        record["stage_latency_ms"] = max(0., record["total_latency_ms"] - record["pacing_wait_ms"])
        record["new_input_tokens"], record["new_output_tokens"] = record["input_tokens"], record["output_tokens"]
        record["usage_note"] = "Unknown usage is null. Retry attempts can incur unreported tokens; cache hits incur no new call."
        if current.api_key:
            # Remove any echoed credential from non-text provider metadata as well.
            encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
            record = json.loads(encoded.replace(current.api_key, "[REDACTED]"))
        if record["status"] == "completed":
            write_once(cache, record)
        return record
