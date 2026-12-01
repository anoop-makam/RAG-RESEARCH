# Step 2 record schemas

Records use `schema_version: "cs388-records-v1"`. Null means unknown/not executed,
not zero. Offsets count Python Unicode characters, with exclusive end positions.
`validated_structure` means representation checks passed, not factual correctness.

## Input, prompt and frozen-protocol metadata

Model inputs have exactly four nonempty strings: `experiment_id`,
`cs388_question_id`, `question_id`, `question`. Extra fields are rejected.
Question IDs remain linked to source NQ IDs; CS388 IDs hash project/source ID;
experiment identity hashes configuration and source hashes. Reference answers and
annotated passage labels are only in `evaluation_only/references_v1.jsonl`, which
also preserves original source split/row, hashes and exposure status.

`prompt_manifest_v1.json` records each stage's version and system-prompt SHA-256.
`protocol_v1.json` records protocol ID, frozen timestamp, selection, configuration
hash, source/code hashes, prompts, exposure statement, and execution/freezing scope.
`configuration_frozen_v1.json` stores public settings only.
`selection_frozen_v1.json` stores seed, ordered development/evaluation IDs, source
hashes, selection settings/policy, `frozen_selection` status, and non-pristine flag.
Separate development/evaluation JSONL input exports contain no reference fields.

## Initial answer

`record_type: "initial_answer"` plus input identities and:

| Field | Type / meaning |
|---|---|
| `answer_id` | String or null; hash of question ID, exact request cache key and full answer text. |
| `answer_text` | Entire original text, including whitespace, or null. Partial/truncated text is retained in the stage error record but not accepted as an answer. |
| `status` | `completed`, `dry_run`, `error`. |
| `prompt_version` | `cs388-factual-answer-v1`. |
| `retrieval_method`, `top_k` | Semantic; number of supplied passages (configured K=3). |
| `retrieved_passage_ids` | Ordered list of source IDs. |
| `retrieval_ranking` | Ordered ID, rank and similarity-score records. |
| `retrieval_latency_ms` | One query's latency, never summed across passage rows. |
| `evidence_sha256` | Hash of ordered exact IDs/text. |
| `llm` | Stage record below. |
| `record_sha256` | Added before runner persistence; checked when resuming originals. |

Retrieval failures use input identity, error status/code, null answer fields and
`llm`, and an empty retrieved-ID list. No model answer/usage is manufactured.

## Extractor JSON contract

The response must be exactly this structure (empty lists are valid):

```text
{
  claims: [{
    claim_text: nonempty string,
    source_span: exact nonempty answer substring,
    start: integer,
    end: integer,
    entities: [nonempty string, ...],
    temporal_qualifiers: [nonempty string, ...],
    decontextualization_notes: [nonempty string, ...],
    uncertainty: string
  }, ...],
  uncertainties: [nonempty string, ...],
  complete: true
}
```

Extra/missing fields, malformed JSON, duplicate JSON keys, nonfinite constants,
incomplete batches, duplicate normalized claims, invalid offsets, and mismatching
spans reject the whole batch. Raw API text remains available; no partial salvage
or automatic repair is performed. Reported uncertainty, unexplained
decontextualization and changed/unpreserved qualifiers lead to review flags.
Numeric/qualifier checks are limited string-level safeguards, not entailment.

## Atomic claim and extraction batch

Each accepted `record_type: "atomic_claim"` contains:

- `experiment_id`, `question_id`, `cs388_question_id`.
- `claim_id`: stable hash of parent answer ID, claim order, text, offsets and prompt version.
- `parent_answer_id`, `claim_text`, `original_span`, `start`, `end`, `claim_order` (1-based).
- `entities`, `temporal_qualifiers`, `decontextualized` (text differs from span),
  `decontextualization_notes`, `uncertainty`, `issues`.
- `extraction_prompt_version: "cs388-atomic-claims-v1"`.
- `extraction_status`: `validated_structure` or `needs_review`.

No evidence-support label or truth score is produced.

Each `record_type: "claim_extraction"` batch contains input identities,
`parent_answer_id`, `status`, `claims`, nullable `claim_count`, `uncertainties`,
nullable `error`, `prompt_version`, nullable `llm`, and a persistence digest.
Statuses are `validated_structure`, `needs_review`, `error`, `skipped_abstention`,
or `blocked_no_initial_answer`. Valid zero claims and recognized abstentions have
count 0; failed/blocked extraction has null count. Known abstentions skip the API.

Dry runs add `planned_prompt_only`, with the extraction request containing
`<INITIAL_ANSWER_NOT_GENERATED>`. This is a labeled template, not an observed
answer/extraction, and is never submitted or cached as a completion.

## Per-stage API, error, usage and cache records

| Group | Fields |
|---|---|
| Identity | `schema_version`, `stage`, `prompt_version`, `linkage`, `model_settings`, exact `payload`, deterministic `cache_key`. Stage is initial answer or atomic extraction. |
| Output | `status` (`dry_run`, `completed`, `error`), nullable `text`, nullable sanitized `error`, `finish_reason`, `truncated`. |
| Provenance | Requested provider/model in settings; returned `response_model`, `response_id`, `system_fingerprint`, `request_id` where available. |
| Usage | Nullable `input_tokens`, `output_tokens`, allowlisted `usage`; `new_input_tokens`, `new_output_tokens`, `new_request_attempts`; usage note on executed calls. |
| Timing | Nullable `stage_latency_ms` excluding pacing, `total_latency_ms` including pacing/backoff, `pacing_wait_ms`, UTC timestamp. |
| Attempts | `request_policy` (timeout, attempt limit, backoff, RPM), `request_attempts`, `attempts` list with attempt number, transport latency, known token counts and nullable sanitized error. |
| Cache | `cache_hit`; successful API-text completions only stored separately at `cache/generation/<stage>/<cache_key>.json`. |

Cache identity binds exact payload, stage, prompt version, model settings and
question/answer lineage. Cached historical tokens/timing remain available, but
new usage/attempts are zero on cache hits. Missing usage remains null. API-text
cache completion is separate from extraction JSON validation; malformed extractor
text can be inspected without paying to regenerate it automatically.

Length/max-token stops, missing finish reasons, and nonterminal/refusal finishes
are errors, not successful cached answers. HTTP errors retain only allowlisted
code/type/status, retryability and deferred Retry-After data. Raw provider error
bodies and authorization headers are excluded. Credentials are environment-only;
credential echoes are rejected/redacted. Retry usage can be unavailable, so known
token counts are not complete billing records. No monetary cost is asserted.

## Run records and review worksheet

Separate dry-run and live-pilot namespaces contain immutable
`answers/<cs388_question_id>.json`, `extractions/<cs388_question_id>.json`,
`per_question.jsonl` (question with nested stages), `claims.jsonl`, and `summary.json`.
Saved originals are resumed, including failures. Protocol changes require new
versions/paths, never overwrites. Summary setup times describe the original run.

`development_review.csv` includes question, answer ID/text, retrieved IDs, stage
statuses, claim count and claim JSON, plus initially blank judgment fields:
`answer_addresses_question`, `relevant_factual_content`, `claims_atomic`,
`extraction_added_content`, `entities_dates_qualifiers_preserved`,
`important_claims_omitted`, `reviewer`, `review_notes`, `reviewed`.
Existing reviews are preserved and answer-lineage reassociation is rejected.
