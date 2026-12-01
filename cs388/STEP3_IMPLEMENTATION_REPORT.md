# CS388 Step 3 — Evidence-Based Claim Verification

## Implementation and execution status

Implemented a verifier for the **21 unchanged recovered development claims**.
It retrieves semantic top-3 evidence using each claim's exact text, builds a new
versioned evidence-only prompt, validates structured judgments and literal source
quotations, preserves extraction-review issues, and writes independent Step 3
records and worksheets.

**Executed:** 15 offline tests, a real local-model dry run for all 21 claims, source/
prompt/record integrity checks, and a resume dry run. **Not executed:** any live
Step 3 LLM request or the frozen 50-question evaluation. There are no observed
Step 3 factual judgments or accuracy findings. Selective revision is not implemented.

## 1. Files added and modules reused

New files:

- `cs388/verification.py`: verification prompt, strict response/citation validation,
  stage-client compatibility adapter and per-claim verification records.
- `cs388/experiments/run_verification.py`: development input audits, versioned
  manifest, claim-query retrieval, evidence snapshots, dry/live execution gate,
  immutable resume, summaries and review worksheets.
- `cs388/tests/test_verification.py`: synthetic evidence and mocked-response tests.
- `cs388/step3_v1/config.json`: explicit version-1 verification settings.
- `cs388/step3_v1/README.md`: usage, schema, compatibility and review guidance.
- This report.

Existing code reused without modification:

- `cs388/retrieval.py::ClaimRetriever` and `src.semantic.SemanticRetriever` for
  pinned local MiniLM/FAISS search. One instance is shared across fresh claim
  queries; an existing evidence snapshot avoids repeating retrieval on resume.
- `cs388/llm.py::StageLLM` and `configuration` for configured GPT transport,
  credential handling, exact-request caching, pacing, retries, truncation,
  provider metadata, usage and sanitized errors.
- `cs388/data.py` hashing and `CorpusStore` for stable source identity and exact
  passage-ID/text lookup.
- `cs388/schemas.py` for label guards, immutable writes and content-digest checks.

The frozen Step 2 client accepts only its two original stage names. The new
`VerificationClient` therefore uses the legacy `atomic_claim_extraction` transport
channel while supplying **only the new verification prompt**. It explicitly records
`logical_stage=claim_verification` and `compatibility_transport_channel`, adds the
logical stage to cache identity, and stores caches exclusively in the Step 3
namespace. This is transport compatibility, not reuse of the extraction task or
prompt. The frozen client and its allowlist remain unchanged.

No new dependencies were installed, no models trained, and no datasets downloaded.
All new implementation and artifacts are under `cs388/`.

## 2. Inputs, extraction issues and isolation

The runner reads and checks:

- `cs388/data/protocol_v1.json` and `configuration_frozen_v1.json`.
- The span-recovery manifest, 21-claim JSONL, sealed parent records, and development
  review worksheet under `results/span_alignment/cs388-exact-span-alignment-v1/`.
- Original pilot artifact hashes referenced by the recovery manifest.

All frozen implementation hashes and raw/derived parent lineage are verified.
The claim JSONL must exactly equal the claims in its sealed parent records.
Each original answer span is checked, and worksheet claim/answer identity must
match. Exactly the 21 unique claims from the ten frozen development questions are
accepted; one question has an abstention and contributes no claim.

The claims were inspected, not edited or filtered:

- **8 individual claims** have extraction issues: unexplained decontextualization
  or an unpreserved-qualifier flag.
- **12 claims** belong to extraction batches flagged for review.
- **21 claims** still have pending human extraction review; all ten source
  development worksheet rows have blank human judgments.

These conditions remain in `extraction_review` in each record and the new worksheet.
Original claim text, qualifiers, spans and identifiers are unchanged. Structural
validation and exact span alignment are not treated as factual correctness.
Neither review annotations nor original generated answers are sent to the verifier.

The 50 evaluation question IDs are only part of the parent protocol metadata;
their questions are not generated, searched, verified or scored by this runner.
The underlying pools remain historically exposed through CS391, not a pristine
independent test set.

## 3. Verification protocol

| Setting | Value |
|---|---|
| Version / prompt | `cs388-claim-verification-v1` |
| Query | Each exact recovered `claim_text` |
| Retriever | Existing semantic retriever, K=3 |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| Pinned revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Corpus | Same 696 contexts, checked against the frozen SHA-256 |
| Model | `gpt-4.1-mini-2025-04-14` |
| Generation settings | Temperature 0, seed 42, max output 1,536 tokens |
| Request policy | Inherited eight RPM, three attempts and bounded backoff |
| API execution | Explicit `--execute-api` required; dry-run default |
| Scope | 21 development claims; no evaluation or revision |

Model parameters come from the frozen Step 2 configuration, with the new stage's
explicit output budget. The prompt sees only `claim` and ordered
`evidence_passages` containing passage ID, rank and exact text. It does not receive
reference answers, annotated relevant-source IDs, the original question/answer,
review labels, or cosine similarity scores. Scores remain available in audit records.

Definitions:

- **supported:** evidence directly establishes the full claim, with matching
  entities, quantities, negation, dates and qualifications.
- **contradicted:** evidence explicitly conflicts on the same fact/entity/time
  scope; missing evidence, omission or a different date does not suffice.
- **insufficient_evidence:** retrieved evidence establishes neither support nor
  explicit conflict. Partial support is insufficient for an unsplit compound claim.
- **uncertain:** ambiguous referents/time scope or unresolved conflicting evidence
  prevent a reliable judgment. This is a processing status with **null label**,
  not a fourth factual judgment or an error disguised as insufficiency.

An insufficient-evidence response may have no citations. Supported and contradicted
responses require corresponding quotations. No quotation is invented to represent
the absence of evidence. The low-level empty-evidence rule returns insufficiency;
the pilot runner separately treats retrieval failure or a broken top-3 result as
`retrieval_error`, not as a factual judgment.

## 4. Schema and validation

The model must return exactly:

```text
{
  label: supported | contradicted | insufficient_evidence | null,
  uncertain: boolean,
  uncertainty_reason: string,
  explanation: nonempty string,
  citations: [{passage_id: string, quote: exact substring, relation: supports | contradicts | context}]
}
```

Uncertain responses require null label and a nonempty uncertainty reason. Certain
responses require one of the three labels and an empty uncertainty reason.
Validation rejects missing/extra fields, malformed or duplicate-key JSON, nonfinite
constants, invalid labels/relations, duplicate citations, unknown/unretrieved
passage IDs, empty/paraphrased quotations and inconsistent citation polarity.

Every quoted string must literally occur in its cited retrieved passage. Citation
ranks/scores are joined from authoritative retrieval records. Python-character
quote occurrences are computed locally; the verifier never asks the model to count
character positions, avoiding the Step 2 offset failure mechanism.

Processing statuses remain distinct:

| Status | Accepted factual label |
|---|---|
| `judged` | One of the three model-assessed labels |
| `uncertain` | Null |
| `invalid_response` | Null; raw output and validation error retained |
| `truncated` | Null; token-limit/error information retained |
| `api_error` | Null; sanitized API failure/attempts retained |
| `retrieval_error` | Null; no verification call made |
| `dry_run` | Null; planned payload only |

Each persisted record links claim, parent answer, question and experiment IDs,
source claim hash, verification ID, prompt version, extraction-review metadata,
exact ranked evidence and query, evidence hash, retrieval latency, label/status,
citations/quote occurrences, explanation, uncertainty/error, and nested API record.
The latter retains messages/settings, requested/returned model metadata, usage,
attempts, cache state and stage latency. Records have integrity digests and are
written once. Cache-completed API text still needs judgment validation; an invalid
judgment is never counted as a supported/contradicted/insufficient result.

## 5. Offline test results

Actual final targeted test result:

```text
Ran 15 tests in 0.615s
OK
```

Tests use synthetic evidence, mocked HTTP responses and clocks, and network-blocked
fixtures. They cover support/conflict representations, missing evidence, invalid
quotes and sources, quote occurrence computation with Unicode, uncertain/null
labels, malformed JSON, truncation, API errors, reference blindness, score/review
exclusion from prompts, execution gating, stage/claim cache isolation, retries and
timing, claim-text queries, corpus mismatch, extraction issue propagation, blank/
preserved human fields, immutable resume, shared dry/live evidence, frozen source
lineage and CS391 preservation. No pretrained model or paid request is used by
these unit tests.

A resume-only worksheet comparison issue was caught and corrected before the
dry run: structured CSV cells now use canonical key ordering. The final tests
and real-data resume both pass. Existing frozen code was not modified to fix it.

## 6. Actual dry-run output

After tests passed, the real pinned local MiniLM model retrieved evidence for all
21 claims against the fixed corpus. One model/index instance served fresh queries.
For every claim, checks confirmed that query text equals the original claim,
three returned source IDs exist in the corpus, text matches exactly, and planned
prompt ordering matches retrieval ordering.

Observed output:

| Item | Result |
|---|---:|
| Claims with retrieved evidence and planned verification prompts | 21 |
| Evidence records per claim | 3 |
| Verification worksheet rows | 21 |
| Dry-run processing statuses | 21 `dry_run` |
| Live Step 3 API requests | 0 |
| Observed model judgments | None |
| Evaluation questions executed | 0 |

All predicted-label cells and human-review fields are blank. Dry-run aggregate
label zeros are not measurements of support/contradiction prevalence. Known token
totals are not actual prompt-token usage until a provider returns usage.
Mean retrieval latency for this integration run was approximately **7.06 ms**;
this is a single-machine diagnostic, not a comparative performance claim.

The live API path is implemented and mock-tested but has **not** been exercised
for Step 3. There are no observed live quotation errors, model disagreements or
factual accuracy findings to report. No paid execution flag was supplied.

## 7. Versioned artifacts and commands

Actual run directory:

```text
cs388/results/verification/cs388-claim-verification-v1/
  verification_aca4315c185b7dbd8ded1524cc0417f92e8ffddfac84144ddbb3bbcfd4d0a527/
```

This contains immutable `manifest.json` and `prompt.json`, 21 sealed evidence
snapshots under `evidence/`, and:

```text
dry_run/records/<claim_id>.json
dry_run/verification_results.jsonl
dry_run/verification_review.csv
dry_run/summary.json
```

The version directory also contains `offline_tests.log`, `dry_run.log`,
`resume_dry_run.log`, `step3_verification.json`, and the pre-Step-3 preservation
snapshot. A real `pilot/` and API cache are created only after authorized execution.
Step 3 scratch/cache paths are separate from Step 2 output paths. A later live run
reuses the frozen evidence snapshots without querying with the original question
or force-inserting any annotated source.

Offline tests, from repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m unittest cs388.tests.test_verification -v
```

Dry run:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_verification --phase pilot --dry-run
```

Later explicitly authorized live development pilot, with `CS388_API_KEY` or
`OPENAI_API_KEY` already configured in the environment:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_verification --phase pilot --execute-api
```

This can make 21 initial verification calls before retries. The offline flags
apply to model downloads, not the explicitly authorized provider API. The CLI
has no evaluation phase. Credentials are not loaded from the original `.env`.
Saved results, including failures, are resumed unchanged; no undocumented repair
or favorable-output selection occurs. Changed protocols require a new version.

## 8. Human review and limitations

The new worksheet contains each unchanged claim and parent identity, exact full
retrieved passages with ranks/scores, extraction issues, processing status,
predicted label, citations, explanation and errors. Blank human fields cover
label/uncertainty, whether quotations justify the judgment, extraction faithfulness,
entity/time scope, reviewer, notes and reviewed status. The original development
worksheet is not overwritten. New worksheet human entries are preserved on resume.

Exact quotation validates provenance, **not entailment or factual truth**. A model
can misinterpret an authentic quotation or label an omission as contradiction
despite the instruction. Citation requirements catch missing provenance, but a
human must validate the claimed support/conflict. No automatic test proves that
an explanation's semantic reasoning is correct. Likewise, some recovered claims
are compound or weakly decontextualized; this stage neither silently repairs them
nor treats their prior structure status as certification.

The small answer-bearing corpus may lack evidence or explicit contradictions.
MiniLM embeds only its token window of long contexts. Historical source material
may not support current claims. Generator and verifier share GPT-4.1-mini, so
their errors may be correlated. Deterministic settings/caches do not make a model
a calibrated truth oracle. Independent human review is required before computing
verifier accuracy or claiming reduced hallucinations. No answer revision or
before/after factuality evaluation is implemented here.

Usage summaries refer to saved records; cache/resume does not incur those tokens
again. Missing provider/retry usage remains unknown, not an invoice or a basis
for fabricated monetary cost. No cost or model-performance improvement is claimed.

## 9. Preservation and next step

All **127 pre-existing CS388 files** in the pre-Step-3 snapshot remain unchanged,
including raw pilot outputs, recovered claims, worksheets, caches and frozen code.
The frozen Step 2 implementation hashes remain valid. The CS391 preservation
check confirms **1,737 baseline/current entries**, with no changed/removed/added
regular files outside CS388 in its defined scope. Private `.env` is checked only
by metadata; Git, environments, caches and symlinks are excluded.

To rerun that read-only check:

```sh
.venv/bin/python -B -m cs388.experiments.check_preservation
```

Next: explicitly authorize a live **development-only** verification pilot when
ready, inspect labels/quotes with independent human judgments, and record source
coverage and extraction limitations. Selective revision and the frozen evaluation
set remain for later steps. No existing research file was rewritten to obtain a
more favorable result.
