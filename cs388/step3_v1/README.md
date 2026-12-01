# Step 3: Evidence-based claim verification, version 1

This step consumes the existing **21 recovered development claims**, unchanged.
It searches the fixed 696-context corpus separately for each claim using semantic
retrieval, K=3, and pinned local MiniLM weights. It does not process the frozen
50-question evaluation set or revise any answer.

## Commands

From the repository root, run the offline tests first:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m unittest cs388.tests.test_verification -v
```

Dry run (also the default when neither mode flag is provided):

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_verification --phase pilot --dry-run
```

This uses the local semantic model, freezes evidence snapshots, and prints/saves
planned GPT requests. It makes **no LLM calls**. Missing local weights fail instead
of downloading. The dry-run worksheet has blank predicted labels and human fields.

For a later explicitly authorized paid pilot, set `CS388_API_KEY` or
`OPENAI_API_KEY` in the environment, then run:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_verification --phase pilot --execute-api
```

The Hugging Face offline flags prevent model downloads; they do not block these
explicitly authorized provider requests. There can be one verification request per
claim before bounded retries: 21 initial calls at the frozen eight-RPM setting.
Credentials are not loaded from the root `.env` and must not be put in JSON files.
No live Step 3 API pilot was executed during implementation.

## Outputs and preservation

All Step 3 runtime artifacts are under:

```text
cs388/results/verification/cs388-claim-verification-v1/<verification_run_id>/
├── manifest.json
├── prompt.json
├── evidence/<claim_id>.json
├── dry_run/
│   ├── records/<claim_id>.json
│   ├── verification_results.jsonl
│   ├── verification_review.csv
│   └── summary.json
├── pilot/                                  # only after --execute-api
│   ├── records/<claim_id>.json
│   ├── verification_results.jsonl
│   ├── verification_review.csv
│   └── summary.json
└── cache/claim_verification/                # only completed API-text responses
```

The namespace hashes the frozen Step 2 inputs, recovery, source worksheet, Step 3
configuration, prompt and code. Evidence is retrieved once per claim and reused
across dry/live runs. Original records are sealed and written once; repeated runs
resume them without changing prior results or silently retrying errors. Protocol
changes require a new version/namespace. Worksheets preserve human review fields
and reject association with changed claims, evidence or predictions.

The old client is frozen with a two-stage allowlist. `VerificationClient` reuses
its HTTP, retries, pacing, usage accounting and caching through the legacy
`atomic_claim_extraction` transport channel, but uses **only** the new verification
prompt. The separate cache, prompt version and `logical_stage=claim_verification`
in request identity prevent mixing stages. Both logical stage and compatibility
transport channel are explicit in records. Neither `cs388/llm.py` nor any other
frozen Step 2 code is edited.

## Judgment contract

The new prompt version is `cs388-claim-verification-v1`. It sees only the exact
claim and the three ordered passage IDs/ranks/text, never annotated source IDs,
reference answers, original generated answers, review judgments or similarity
scores. The unchanged requested model is `gpt-4.1-mini-2025-04-14`, temperature 0,
seed 42, with a new stage budget of 1,536 output tokens. These are initial protocol
settings, not evidence of an optimal verifier.

The model returns exactly:

```text
{
  label: supported | contradicted | insufficient_evidence | null,
  uncertain: boolean,
  uncertainty_reason: string,
  explanation: nonempty string,
  citations: [{passage_id: string, quote: exact substring, relation: supports | contradicts | context}]
}
```

`supported` requires a supporting quotation; `contradicted` requires an explicit
conflict quotation. Missing evidence is never contradiction. Lack of evidence
normally means `insufficient_evidence`, with no invented quotation required.
Ambiguous referents/time scope or unresolved conflicts can produce `uncertain`
with **null label**, separately from those three judgments.

Citations must belong to the retrieved passages and match their text exactly.
Ranks and quote-character positions are computed locally, not guessed by the LLM.
Invalid/nonexistent quotes, malformed/duplicate-key JSON, inconsistent citation
polarity and missing fields are `invalid_response`, not factual labels.
Truncation, API failures, retrieval errors and dry runs also keep null labels.
The API-text cache does not imply a judgment passed the structured validator.

Accepted judgment records retain claim/answer/question lineage, source claim hash,
exact evidence, citation ranks/quotes, explanation, extraction-review flags, model
metadata, token usage, attempts/errors, cache state and timing. Raw outputs remain
available for invalid responses. Errors are sanitized; no raw provider error body
or authorization header is logged.

## Review and research limits

Eight individual claims have extraction flags; twelve claims belong to flagged
batches. All source development reviews were blank at implementation time. These
issues remain visible in every relevant record and review row. No claim is edited,
dropped or certified true because its structure is valid. The new worksheet keeps
human labels, uncertainty, quote/entailment assessment, extraction faithfulness,
entity/time-scope checks, notes and reviewer fields blank until reviewed.

Exact quotation checks establish text provenance, **not entailment or truth**.
A model can misclassify authentic evidence, confuse entities, or overlook time
scope. The small answer-bearing corpus can lack necessary or contradictory facts;
MiniLM truncates long contexts during embedding. The verifier and generator share
a model, so their errors are not independent. Independent human validation is
needed before any accuracy or hallucination-reduction claim. No factual accuracy
or revision effect is measured in this step.

See [the implementation report](../STEP3_IMPLEMENTATION_REPORT.md).
