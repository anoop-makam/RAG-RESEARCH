# Development pilot: exact-span offset recovery

The first live development pilot produced ten completed generation API calls,
one abstention (extraction skipped), and nine completed extraction API responses.
All nine extraction batches failed the frozen validator with
`invalid_character_offsets`. This was a local representation-validation failure,
not a missing/failed API response or an observed absence of factual claims.

The initial design relied on the model to count character positions, which proved
unreliable. For example, the original answer
`Alex Pettyfer plays Alex Rider in the movie Stormbreaker.` has 57 characters,
but the extractor returned offsets `[0, 53)` for that exact quoted sentence.

All 21 quoted spans in the nine responses occur uniquely in their parent answer.
The new, separately versioned offline processor
`cs388/experiments/recover_claim_spans.py` computes offsets using unique **literal**
matches. It does not modify claim text, source quotes, entities, temporal qualifiers,
prompts, original answers, raw API responses, original failure statuses, or frozen
implementation files. Repeated spans with invalid offsets and missing quotes are
rejected; there is no fuzzy matching or first-match guessing. The existing strict
validator is applied after alignment, including its remaining schema/duplicate/
qualifier checks. Every model-supplied and corrected coordinate is logged.

This is post-pilot mechanical preprocessing, explicitly distinct from the frozen
raw experiment and from claim verification. Do not replace the original nine
failures with a claim of nine raw extraction successes. No evaluation questions
were processed and no new API calls were made.

## Observed derived results

| Outcome | Count |
|---|---:|
| Development questions | 10 |
| Claims retained after exact alignment and validation | 21 |
| Coordinate pairs corrected | 21 |
| Batches with validated structure | 6 |
| Batches flagged for review | 3 |
| Abstentions, with extraction skipped | 1 |
| Additional API requests | 0 |

Review flags remain review flags; no human/factual judgments were manufactured.
Atomicity, completeness, temporal scope, and semantic faithfulness still need
inspection. In particular, a valid quote/offset does not prove that a claim is
supported or true.

## Files and reproducibility

New files:

- `cs388/experiments/recover_claim_spans.py`
- `cs388/tests/test_span_alignment.py`
- This report.

Separate derived artifacts:

```text
cs388/results/span_alignment/cs388-exact-span-alignment-v1/
  cs388_protocol_b12cdf7dcf876688ecaf00fd439fee27c3bf3e9131a39b639b95bf253c0af18c/
    extractions/*.json
    claims.jsonl
    per_question.jsonl
    development_review.csv
    manifest.json
```

The manifest records source answer/extraction hashes, frozen protocol hash,
processor hash, alignment policy, outcome counts and derivation ID. Original
record digests and frozen implementation hashes are checked before processing;
source answer/extraction hashes are checked again afterward. Originals and derived
records are written to different paths. Human-review fields are blank initially
and preserved on rerun.

Run offline tests from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest cs388.tests.test_span_alignment -v
```

Actual result: **six tests passed**. They cover immutable input batches, unique
matching, repeated-span ambiguity, valid original coordinates, Unicode positions,
missing spans, no fuzzy normalization, invalid schema, and zero claims.

Reproduce recovery without paying for new responses:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.recover_claim_spans
```

Re-running `run_generation --execute-api` alone will resume the saved originals,
including their failures; it does not apply this recovery. Keep the original
manifest/results for audit and use the explicitly marked derived worksheet for
review. A future extraction prompt/parser protocol should use a new version and
deterministic span alignment rather than relying on model arithmetic.

The CS391 preservation check and the original frozen CS388 implementation hashes
remain unchanged. Verification, selective revision, and final factuality
evaluation are not implemented by this recovery.
