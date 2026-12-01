# CS388 Step 4 — Selective Answer Revision

## Outcome and execution status

Implemented a separately versioned, model-driven selective revision condition
using the **same ten frozen original pilot answers**. Original answers are never
regenerated. The implementation includes independent human-review templates,
explicit unresolved-case policy, bounded GPT action decisions, deterministic
span edits, immutable before/after records, and offline tests.

**Executed:** 17 offline tests and a ten-answer dry run. **Not executed:** paid
revision calls, final evaluation, answer factuality scoring or paper generation.

| Required count | Observed result |
|---|---:|
| Original pilot answers available | 10 |
| Answers with actionable verification outcomes | 1 |
| Answers eligible for a bounded revision request | 1 |
| Answers preserved unchanged without an API call | 9 |
| Answers still requiring actual revision execution | 1 |
| Actual API revision calls | 0 |
| Original extracted claims | 21 |
| Claims retained in the dry-run pairs | 20 |
| Claims pending revision | 1 |
| Claims actually modified / removed | 0 / 0 |
| New factual claims actually introduced | 0 |
| Frozen evaluation questions executed | 0 |

The actionable answer is **“the ability of a telescope to see details is called”**,
whose model verification label is `insufficient_evidence`. Its dry-run revised text
and revised answer ID are null; no after-answer is invented. The other nine pairs
contain identical original/revised text and reuse the original answer ID. These
are policy-based unchanged copies, not new generated responses.

No factual-accuracy improvement or reduction in hallucinations has been measured.

## 1. Files and code interfaces

Created:

- `cs388/revision.py`: `plan_revision`, `build_messages`, `RevisionClient`,
  `apply_decisions`, `revise_answer` and model-only input projection/hashing.
- `cs388/experiments/run_revision.py`: source integrity/lineage checks,
  independent claim-review template, versioned protocol, pilot orchestration,
  before/after worksheet, resume, and summary.
- `cs388/tests/test_revision.py`: synthetic/mock regression tests.
- `cs388/step4_v1/config.json`: versioned revision policy and settings.
- `cs388/step4_v1/README.md`: exact commands, record contract and annotation guide.
- This report.

Existing modules are imported without source edits: `cs388.llm`, `cs388.schemas`,
hashing helpers, strict JSON parsing, and the Step 3 input integrity reader. No
training, retrieval or embedding model is run by this stage; evidence is reused
from saved verification records.

## 2. Preserved sources and verification condition

The loader reads the original Step 2 answer records, recovered claim records,
original Step 3 verification records, separately derived validation-recovery
records and review worksheet. It validates sealed records, original answer text,
claim-to-answer identity, the same 21 claim IDs, frozen code/configuration hashes,
and recovery provenance. Inputs are ordered by the original ten development IDs.

The automated condition uses original model judgments plus the explicitly
versioned representation recovery:

- The four Central Powers records remain originally `invalid_response`, with
  unresolved derived status and no effective model label. Their answer is retained
  unchanged; none is silently promoted to supported.
- Stormbreaker's original invalid status remains recorded separately from its
  recovered `supported` model judgment. Recovery is not a human annotation or a
  new model prediction.
- Both Hallmark Channel judgments keep their original model-supported labels.
  The independent channel-identity support flags remain visible in the human-review
  context. The automated condition does not change these labels or remove their
  claims because a human/support-review flag exists.
- The original abstention answer has no claims and is retained without a request.
- Existing extraction issues remain in the independent review context; structural
  validity is never claimed to establish faithfulness or truth.

References and evaluation-only human judgments are not revision inputs. Human
fields are excluded from the model projections and request/cache input hash. A
test confirms that changing human annotations does not change the automated
request identity or prompt. The independent annotation CSV is never consumed by
the revision decision stage.

## 3. Frozen revision policy

Version and prompt: **`cs388-selective-revision-v1`**.

| Model condition | Declared behavior |
|---|---|
| Supported | Retain exactly; do not add facts or rewrite unnecessarily. |
| Insufficient evidence | Qualify with `The retrieved evidence does not establish: ` plus the affected original span. This is an evidence-scope qualification, not a factual-false label. |
| Contradicted with explicit replacement | Permit only a literal retrieved source quotation establishing the replacement, with exact citation. Flag the correction proposition for later independent verification. |
| Contradicted without explicit replacement | Remove the affected span. If the whole answer becomes empty, use the declared `Insufficient evidence.` fallback. |
| Uncertain / invalid / API error / unresolved verification | Retain and flag; no invented correction. |
| Supported claim with independent review flags | Retain under the model-driven condition; preserve flags for independent review. |
| Actionable span overlapping protected claim | Block the group and preserve original text; avoid collateral rewriting. |
| Overlapping actionable spans | One union-span transaction. If any group claim is insufficient-evidence, qualify the group. |

All text outside permitted edit spans is preserved exactly. Removal of a partial
sentence may leave awkward grammar; this version flags the need for human review
rather than silently formatting/rephrasing other text.

The LLM chooses an allowed action/reason per eligible group; it does **not** return
a free-form replacement for the whole answer. Local code applies the edits using
already validated original spans. No model-supplied character offsets are needed.

Structured response contract:

```text
{
  decisions: [{
    group_id: exact eligible ID,
    action: qualify | remove | correct,
    reason: nonempty string,
    replacement_quote: null | {passage_id: retrieved ID, quote: exact source substring}
  }]
}
```

Every eligible group must appear once. Missing/extra/duplicate groups, attempts to
edit protected groups, free-form added answer fields, invalid JSON, disallowed
actions and non-source quotations are rejected. Only `correct` can provide a
replacement quote; only retrieved passages associated with that group's claims
are eligible. This limits arbitrary additional facts, but quotation provenance
does not prove semantic replacement adequacy. That remains a human/independent
verification responsibility.

## 4. Model client and API limits

Requested model: `gpt-4.1-mini-2025-04-14`, temperature 0, seed 42, 1,536 maximum
decision-output tokens. Other request/pacing/retry parameters come from the frozen
generation configuration: eight RPM and up to three HTTP attempts. There is at
most **one logical revision decision request per eligible answer**, with no
iterative answer regeneration or automatic JSON-repair calls.

`RevisionClient` reuses the unchanged `StageLLM` via its legacy `initial_answer`
transport channel, with an explicit `logical_stage=selective_revision`, new prompt
version, lineage hash and separate Step 4 cache. Both logical and transport stage
are recorded. It does not use the original generation prompt or regenerate an
initial answer. Credentials are environment-only; the root `.env` is not loaded.

Dry-run is the default. Live calls require `--execute-api`. Supported-only,
no-claim and unresolved-only answers never invoke the revision API. No API call
was made during implementation, including for the single eligible telescope case.

## 5. Trace and before/after record schema

Each `selective_answer_revision` record includes:

- Question, original question/answer ID, complete original text.
- Nullable revised answer ID/text, record/revision ID, prompt version and status.
- Exact model-only input hash and a complete actionable/protected group plan.
- Per-claim trace: original claim/span/offsets, original model status/label,
  effective recovered model label, verification processing status, original
  verification ID and derived record digest, verification citations/retrieved IDs,
  chosen action/reason, revised fragment and any replacement evidence.
- Retained, changed, removed and pending claim ID lists.
- Applied edit groups with original/revised fragments, source bounds and reason.
- New correction-claim candidates with stable IDs, literal source quotations,
  `requires_independent_verification=true` and `atomicity_not_assessed=true`.
- Model settings, token usage, total local revision/model-call latency, nested API
  metadata/attempts/cache/error/truncation information, and a content digest.
- `false_correction_review_required` for changed outputs and
  `false_correction_status=not_assessed`; this is not an automatic gold judgment.

Accepted changed text receives a stable revised ID linked to the same original.
Preserved text reuses the original ID. API failures, truncation, invalid responses
and unexecuted dry-run revisions have no accepted revised text/ID; their original
text remains intact. New correction quotations can contain multiple propositions,
so they are candidates for later extraction/verification, not certified atomic
facts. Qualifications also require independent scope/faithfulness review.

Records are written once and checked on resume against content digests and the
same projected model inputs. Saved failures are not silently regenerated. Model
token counts are historical saved usage, with no billed usage for policy skips;
planned dry-run request usage remains unknown. No monetary cost is fabricated.

## 6. Independent human-review layer

The **21-row `independent_claim_review.csv`** contains claim text/ID, original
model status/label, separate recovery status/label, full evidence and citations,
unresolved quote-context candidates, support/extraction flags and prior review
context. New human fields are initially blank:

- `human_extraction_faithfulness`
- `human_evidence_support`
- `human_factuality` — only when independently assessed
- `human_citation_adequacy`
- `reviewer`, `reviewer_notes`, `review_status`

For Central Powers, a human may inspect the complete passage and record support
in the human column; historical model status remains invalid. For Hallmark,
exact quote validity, full entity-number support and outside-corpus factuality
remain separate. Human judgments never become historical model predictions.

The **ten-row `before_after_review.csv`** has blank human original/revised
factuality, false-correction, claim coverage, new-claim verification and reviewer
fields. Annotation rows retain their source identity; user entries are preserved
on rerun, and association with altered original/model data is rejected.

## 7. Tests and dry-run verification

Actual final targeted result:

```text
Ran 17 tests in 0.610s
OK
```

Tests use synthetic data, mocked HTTP and network-blocked fixtures. Coverage:
supported-only preservation; exact-source contradiction correction; contradiction
removal/fallback; insufficient-evidence qualification; invalid/uncertain/unresolved
preservation; supported review-flag isolation; multiple/overlapping claims;
protected overlap blocking; disjoint-span preservation; introduced new-claim
flags; false-correction guards; reference/human-label leakage prevention;
original-record immutability; cache stage/budget isolation; API gate/failure/
truncation; immutable resume and changed-input rejection; blank/preserved review
annotations; and actual pilot lineage/actionability.

One synthetic test deliberately gives a correct original claim an incorrect
contradicted verifier label and demonstrates potential harm from removal. It is
flagged for independent false-correction review, not magically detected as false
by the automated condition. Supported-text/overlap guards prevent certain
unnecessary edits, but do not establish that every model-driven edit is correct.

The real-data dry run verifies:

- Ten original answers and exactly the same 21 claims.
- One actionable telescope claim; nine complete unchanged pairs.
- Twenty retained claim traces and one pending trace; no observed changed/removed
  claims or new claims in this unexecuted revision run.
- Four unresolved verification claims preserved; two Hallmark review flags kept
  outside the automated condition.
- Original text and IDs match the frozen answers exactly.
- Planned revision prompt contains no reference or human-annotation fields.
- Twenty-one claim-review rows and ten answer-review rows with blank human fields.
- No live `pilot/` output or paid revision call.

The report's pending telescope outcome is intentionally not an observed qualification.
Actual live revision behavior and factual effects remain untested.

## 8. Exact artifact locations and commands

Current primary run:

```text
cs388/results/revision/cs388-selective-revision-v1/
  revision_protocol_80eefad1fc8d08904dfa1a10b8c9f394881cae8f7f03b6c68a0ea0ac5d7e3c47/
```

Contents:

```text
manifest.json
prompt.json
independent_claim_review.csv
dry_run/records/<original_answer_id>.json
dry_run/before_after_pairs.jsonl
dry_run/before_after_review.csv
dry_run/summary.json
```

The version directory holds `offline_tests.log`, `dry_run.log`,
`pre_step4_snapshot.json` and `step4_verification.json`. The protocol manifest
hashes source files, settings/policy, prompt and new implementation, with a freeze
timestamp. An earlier implementation dry-run namespace remains under its own
code hash; the current runner selects the primary run above. Neither namespace
contains live revised-model output, and no historical artifact was overwritten.

From repository root, test:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest cs388.tests.test_revision -v
```

Dry run:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_revision --phase pilot --dry-run
```

Only after explicit paid-execution authorization, with `CS388_API_KEY` or
`OPENAI_API_KEY` configured:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_revision --phase pilot --execute-api
```

Only the eligible telescope answer is scheduled for a model request. The CLI has
no evaluation phase. Offline flags restrict model downloads, not an explicitly
authorized API request.

## 9. Preservation checks and remaining work

The **270 pre-existing CS388 files** in the pre-Step-4 snapshot remain unchanged.
Original generated answers, claims, Step 3 judgments, recovery records/worksheets,
frozen Step 2 configuration and code are not modified. Existing source hashes
are verified. The CS391 preservation check has **1,737 unchanged baseline
entries**, with no changed/removed/added files in its scope; private `.env` is
checked by metadata only, and Git/environments/caches/symlinks are excluded.

```sh
.venv/bin/python -B -m cs388.experiments.check_preservation
```

Remaining work before final evaluation:

1. Independently review extraction faithfulness, citations, unresolved Central
   Powers claims and Hallmark entity-number support without changing model history.
2. Explicitly authorize the development-only live revision call, if desired, then
   inspect its saved trace and possible qualification harm/readability issues.
3. Independently extract/verify any new correction propositions and assess false
   corrections, deleted information, abstention, and answer coverage. This stage
   does not provide a complete semantic new-claim detector or automatic factuality
   scorer.
4. Freeze the independent annotation/scoring protocol and any separately versioned
   policy changes before examining evaluation outcomes. The existing question pools
   were previously exposed in CS391; do not describe them as pristine unseen data.
5. Run final evaluation only in its later authorized step. No accuracy improvement,
   hallucination reduction or universal correction guarantee follows from this
   one-actionable-answer pilot, and no final paper was written.
