# CS388 Step 2: Factual Generation and Atomic Claim Extraction

Implementation date: November 30, 2026, America/Chicago.

**Implemented:** custom-prompt stage client, initial evidence-conditioned answer
generation, structured atomic claim extraction, frozen selection/configuration,
immutable original records, a development-only CLI, offline tests, and review
worksheets. **Executed:** offline tests and a real local semantic-retriever dry
run. **Not executed:** any paid API request, live answer/claim pilot, or evaluation
question generation. Live generation and extraction quality remain untested.

Claim verification, selective revision, and final factuality evaluation are not
implemented. The Step 1 report remains an unchanged historical record.

## 1. Files implemented and artifacts created

New implementation files:

- `cs388/llm.py`: stage-aware custom messages, explicit API authorization,
  environment credentials, exact-request cache keys, usage/attempt/latency logs,
  bounded retries, sanitized errors, truncation detection.
- `cs388/prompts.py`: distinct generation/extraction prompts and prompt metadata.
- `cs388/generation.py`: complete initial answer records with stable answer IDs,
  ordered retrieval provenance, evidence hashes and full API metadata.
- `cs388/claims.py`: strict JSON/span/offset/qualifier validation, claim IDs,
  answer lineage, uncertainty flags and explicit invalid-batch handling.
- `cs388/schemas.py`: input allowlists, no-label guard, immutable writes and
  original-record integrity digests.
- `cs388/protocol.py`: deterministic immutable protocol/selection/configuration
  exports with source/code hashes and freeze timestamp.
- `cs388/experiments/run_generation.py`: pilot-only runner, dry-run default,
  `--execute-api` gate, resume, separate dry/live namespaces, blank review sheet.
- `cs388/tests/test_llm.py`, `test_generation.py`, `test_claims.py`.
- `cs388/RECORD_SCHEMAS.md` and this report.

Updated only inside CS388: `config.json`, `.gitignore`, and `README.md`. No new
dependencies were installed and no original CS391 file was edited.

Frozen files created under `cs388/data/`:

```text
protocol_v1.json
configuration_frozen_v1.json
selection_frozen_v1.json
prompt_manifest_v1.json
development_inputs_v1.jsonl
evaluation_inputs_v1.jsonl
evaluation_only/references_v1.jsonl
```

The separate reference export is evaluation-only and is not passed to the model
client. The model-input exports contain only experiment/question IDs and question
text. Frozen JSON manifests are durable artifacts; input/reference JSONL and
runtime results are ignored by the local Git rules as documented in the README.

Actual runtime diagnostics:

- `cs388/results/step2_offline_tests.log`
- `cs388/results/step2_dry_run.log` — printed planned prompts and retrieval/setup logs
- `cs388/results/step2_semantic_smoke_test.json`
- `cs388/results/step2_verification.json`

The actual dry-run directory is:

```text
cs388/results/dry_run/cs388_protocol_b12cdf7dcf876688ecaf00fd439fee27c3bf3e9131a39b639b95bf253c0af18c/
```

It contains ten answer plans, ten blocked extraction records with clearly labeled
prompt templates, `per_question.jsonl`, an empty `claims.jsonl`, `summary.json`, and
`development_review.csv`. There is no live `results/pilot/` directory. Empty dry-run
claims are not an observed zero-claim result; answer IDs/text and claim counts are
null. Human review judgments are blank.

## 2. Existing CS391 utilities reused

`src/generation.py` is imported for `GenerationConfig`, `request_payload`,
`http_transport`, `parse_response`, `api_error_details`, `retry_after_seconds`,
and `json_hash`. Its fixed short-answer prompt and `AnswerGenerator` are not used
or modified. Retry, pacing, cache and sanitized-error patterns are adapted into a
new client because the old high-level wrapper cannot accept custom stage messages.

The Step 1 bridge still reuses `src.bm25.read_jsonl`, dataset normalization/answer
validation/ID helpers, and `src.semantic.SemanticRetriever`. The real retriever
uses the pinned cached MiniLM snapshot, normalized embeddings, and an in-memory
FAISS index. No logistic reranker is loaded or fitted.

## 3. Final initial prompt designs and settings

| Stage | Version | Design |
|---|---|---|
| Initial answer | `cs388-factual-answer-v1` | Answer directly from ordered passages. Permit up to two or three relevant explanatory sentences, but no minimum. Preserve names/dates/quantities/negation/qualifiers. Avoid unrelated or unsupported elaboration. Allow `Insufficient evidence.` |
| Claim extraction | `cs388-atomic-claims-v1` | Extract independently verifiable propositions; split compounds where appropriate, preserve qualifications, avoid opinions/invention, decontextualize cautiously, cite exact answer spans and Unicode offsets, emit strict JSON and uncertainty. Do not verify or correct claims. |

Prompts are stored in `prompts.py`; system-instruction hashes and version names
are frozen in the prompt/protocol manifests. Generation receives question and
ordered passage IDs/text only. Extraction receives question and original answer
only; no corpus labels or reference answers are included. The question may supply
the referent/relation for a short answer, with decontextualization recorded.

Initial API configuration: OpenAI `gpt-4.1-mini-2025-04-14`, temperature 0, seed 42,
256 maximum output tokens for generation and 2,048 for extraction, eight requests
per minute, three attempts, bounded exponential backoff with an eight-second cap.
These are frozen initial protocol choices, not empirically validated optimal
settings. Live provider behavior and availability were not tested. Prices remain
unset; this step makes no monetary-cost claim.

Credentials are read only from `CS388_API_KEY` or provider-specific environment
variables. Public configuration excludes secrets. The old root `.env` is neither
loaded nor modified. No secret is stored in the manifests, request headers are
not logged, and raw HTTP error bodies are excluded from persisted diagnostics.

## 4. Selection and exposure policy

Exactly the existing seed-42 proposal is frozen: ten development questions from
CS391 validation and 50 evaluation questions from CS391 training, using a local
RNG over sorted source question IDs. The ten development IDs/order were checked
against the Step 1 proposal. All ten are retained, including the short Hallmark
context and ambiguous telescope example. No question was removed or rewritten.

Both pools are historically exposed through CS391 and are **not a pristine
independent holdout**. CS391 test data remain excluded. No new evaluation outcomes
have been inspected, and the Step 2 CLI accepts only `--phase pilot`. The protocol
was exported before any new model answer could be generated. References retain
provenance in a separate evaluation-only export, outside the input path.

Protocol ID:

```text
cs388_protocol_b12cdf7dcf876688ecaf00fd439fee27c3bf3e9131a39b639b95bf253c0af18c
```

Subsequent prompt/model/data/implementation changes must use a deliberately new
protocol version and artifact paths. Current immutable manifests reject changes
rather than silently replacing frozen choices. Selection is frozen now; the
future verifier/revision protocol and human annotation rubric are not claimed
to be finalized by this step.

## 5. Offline test results

Actual final execution:

```text
Ran 38 tests in 4.340s
OK
```

This includes the 16 Step 1 tests and 22 new tests. Tests block network connections
and use synthetic data, known embeddings, mocked API responses and fake clocks.
No test made a paid request, loaded pretrained weights, or trained a model.

New coverage includes custom prompts, reference-field rejection, complete answer
preservation, stable IDs, parent lineage, compound decomposition representation,
entity/date/negation preservation fixtures, Unicode spans, one/zero/multiple
claims, duplicates, malformed/incomplete JSON and duplicate JSON keys, invalid
offsets, uncertain decontextualization, numeric qualifier changes, truncation,
missing text/usage/finish reasons, temporary retries and Retry-After caps, pacing,
stage/version/budget/lineage cache isolation, token/latency accounting, secret-echo
rejection, immutable record tampering, freeze-change rejection, mock live-pipeline
resume, blank/preserved review worksheets, and the CS391 preservation check.

Decomposition tests validate expected synthetic structured outputs and lineage;
they do not prove that the live extractor reliably decomposes unseen language.

## 6. Real model smoke test and API execution status

After offline tests passed, the pinned local
`sentence-transformers/all-MiniLM-L6-v2` snapshot at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` was loaded with
`local_files_only=True`. It indexed all 696 existing contexts once and retrieved
top-3 evidence for all ten development questions during dry-run validation.

Observed setup timings for that run:

- Model loading: approximately 165.9 ms.
- Corpus embedding: approximately 10,603.2 ms.
- FAISS index construction: approximately 1.5 ms.
- Mean query retrieval time over ten queries: approximately 9.74 ms.

These are integration diagnostics from one machine/run, not a comparative latency
benchmark. Every returned ID and exact source text was checked against the fixed
corpus, as was the source order in all ten planned prompts. Prompt payloads had
only question and source passage fields, with no reference-label fields.

**No API pilot was run:** no explicit paid execution authorization was supplied.
The ten initial answers are dry-run plans; extraction is blocked pending an actual
answer. Paid calls, generated answers, generated claims, and evaluation questions
executed are all zero. No claim-count or factuality finding is inferred from this.
The API pipeline is covered by mocks but remains live-untested.

## 7. Record schemas, caching and immutable originals

[RECORD_SCHEMAS.md](RECORD_SCHEMAS.md) gives exact field names, types, statuses and
validation contracts. Important boundaries:

- Initial answers link experiment, source question and CS388 question IDs to an
  answer ID derived from exact request identity and complete response text.
- Every atomic claim links to that answer, retains its original span/offsets,
  order/entities/temporal qualifiers, prompt version, decontextualization changes,
  uncertainty and extraction status.
- Stage records preserve exact messages/payload, requested/returned model
  metadata, usage, attempts/errors, latency/pacing, cache identity and state.
- Caches are stage-specific, separate from CS391, and include prompt/model/
  budget/lineage/exact request data. Missing usage is null; historical cached
  usage is distinguished from zero newly incurred calls/tokens.
- Truncated or incomplete API responses are errors. Invalid extraction JSON
  rejects the batch without silent salvage or automatic paid repair. API-text
  cache completion is separate from structured extraction validity.
- Original answer/extraction files are written once, content-digested and
  verified on resume. Reruns reuse original outputs rather than regenerate the
  baseline. Saved failures are preserved too, avoiding undocumented retry-based
  selection of favorable outputs.
- Dry-run namespaces and templates cannot be mistaken for completed live output.
  The review worksheet has blank judgments and preserves future human entries.

## 8. Observed development issues

No live generation/extraction problems can be reported because those calls were
not executed. The dry run exposed no source-ID/text/order errors or reference
field leakage. The previously documented short/ambiguous and historical-context
limitations remain; no cases were excluded because of them.

The local model emitted ordinary loading diagnostics, and PyTorch printed an
informational macOS multiprocessing-redirect message. The smoke test and tests
completed successfully. No CS391 artifact changes were observed afterward.

## 9. Unresolved limitations and commands

Structured validation cannot guarantee atomicity, extraction completeness,
pronoun resolution, semantic faithfulness, or factual correctness. String-level
qualifier/number checks catch only some alterations; independent human review is
still necessary. The 256-token embedding window, incomplete 696-context corpus,
outdated source facts, and non-pristine question pools remain limitations.

Deterministic settings/cache keys do not guarantee deterministic provider outputs.
Unknown retry usage prevents complete billing reconstruction. Runtime stage
records log known usage rather than fabricate totals. No claim-support confidence,
verification labels, correction rates, or accuracy improvements exist yet.

From the repository root, reproduce the offline checks:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m unittest cs388.tests.test_data cs388.tests.test_retrieval cs388.tests.test_llm cs388.tests.test_generation cs388.tests.test_claims -v
```

Dry-run the frozen development protocol without paid calls:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=cs388/results/cache/huggingface HF_HUB_CACHE=cs388/results/cache/hub TORCH_HOME=cs388/results/cache/torch XDG_CACHE_HOME=cs388/results/cache/system TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_generation --phase pilot --dry-run
```

Only for a later explicitly authorized paid run, configure the credential in the
environment and replace `--dry-run` with `--execute-api`. Do not run the evaluation
questions in Step 2. Frozen originals are resumed, including failures; deliberate
protocol changes require separate versions/paths rather than editing originals.

Preservation check:

```sh
.venv/bin/python -B -m cs388.experiments.check_preservation
```

## 10. What must happen in Step 3

1. Obtain explicit authorization for a real development API pilot, then inspect
   its saved answers/claims using the blank worksheet. Record problems and
   uncertainty without inventing judgments for unreviewed cases.
2. Confirm generation relevance, extraction atomicity/coverage, names/dates/
   negation, and complete token/error logs. Any needed changes must be separately
   versioned before evaluation outcomes are observed.
3. Define an independent human annotation rubric and verifier evaluation protocol,
   keeping evidence support distinct from real-world factual correctness.
4. Add claim-level evidence retrieval and a separately versioned verifier with
   explicit supported/contradicted/insufficient definitions, exact evidence
   provenance, failure states and uncertainty. Missing corpus evidence must not
   become contradiction. No such verifier is implemented by Step 2.
5. Leave selective revision and final before/after factuality analysis for their
   later steps; reuse the frozen original answer rather than regenerate it.

**CS391 preservation:** the final check confirms 1,737 baseline/current entries,
with no changed, removed, or added files outside `cs388/` in the check's scope.
Existing regular research files are content-hashed; `.env` is checked by metadata
without reading secrets; Git, environments, caches, and symlinks are excluded.
All implementation additions and edits in this step remain under `cs388/`.
