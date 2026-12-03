# CS388 Step 5 implementation report

Implemented the frozen final-evaluation pipeline and independent annotation
analysis. **Only offline tests and a dry run have been executed.** No paid API
calls, evaluation answer generation, human annotations, factuality findings, or
statistical improvement claims were produced during implementation.

## Implementation

New files:

| File | Purpose |
|---|---|
| `cs388/experiments/run_evaluation.py` | Exactly 50 frozen questions; original RAG → extraction → claim retrieval → verification → recovery → selective revision; paired immutable observations and safe resume |
| `cs388/evaluation.py` | Independent human metrics, denominators, paired bootstrap, worksheet utilities, operational accounting |
| `cs388/experiments/analyze_evaluation.py` | Snapshot/annotation analysis, metric tables, paired deltas, failures, potential overcorrection cases |
| `cs388/tests/test_evaluation.py` | 17 offline tests with synthetic evidence and mocked API transport |
| `cs388/step5_v1/config.json` | Predeclared metrics, annotation rubric, failure/recovery policy, seeds and budgets |
| `cs388/step5_v1/frozen_manifest.json` | Frozen question IDs, configuration/model/prompt versions, code/source/corpus hashes, environment versions |
| `cs388/step5_v1/README.md` | Execution, annotation, denominator, recovery, artifact and interpretation instructions |

The runner reuses the actual Steps 1–4 implementation: `generation.py`,
`claims.py`, `retrieval.py`, `verification.py`, `verification_recovery.py`,
`revision.py`, and existing deterministic recovery helpers. None was modified.
The Step 5 offset adapter runs only for completed extraction responses failing
offset validation: literal source-span alignment must be unambiguous, followed by
the original strict validator. Raw errors and derived recovered outputs remain
separate. Structural validity is not evidence of factual correctness.

The semantic retriever uses top-3 evidence from the same unchanged 696-passage
corpus and existing pinned MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Corpus SHA-256:
`72e22ae4e26251e90dd618dd89ee12fe5a47040ae278cc053ed4ab5dd48b415e`.
Each claim is itself the retrieval query. Question/claim retrieval never uses
reference answers or source labels. Source Hit@3 is computed by an analysis-only
join after generation.

The frozen generator is `gpt-4.1-mini-2025-04-14`, temperature 0, seed 42, with
the established prompts. Output budgets are 256 generation, 2048 extraction,
1536 verification, and 1536 revision tokens. An evaluation-specific client subclass
shares the existing pacing clock across all stages, preserving the frozen 8-RPM
policy without a separate quota for each stage. Deliberate pacing is excluded
from recorded API service latency. No prompt wording or original client was changed.

The selected 50 questions were historically exposed through CS391 training.
This is a controlled retrospective comparison, **not a pristine unseen holdout**.
The runner checks the exact ordered IDs and original question text and offers no
subset or outcome-filtering option.

## Preservation and resume

Every stage stores sealed, append-only attempt records. Successful outputs and
completed but invalid judgments are not regenerated. A normal resume reuses them.
`--retry-errors` explicitly appends operational-failure attempts only, up to three
saved attempts per identity; the existing bounded HTTP retry policy also applies.
Failed historical attempts remain in accounting. One runner process should be
used at a time.

Raw and effective verification records are separate. Invalid, uncertain,
truncated, API-error, and retrieval-error statuses are retained rather than
collapsed into factual labels. Existing limited formatting/JSON recovery is
reused; ellipsis expansion remains unresolved and review-only. No outcome-specific
Hallmark or telescope label overrides were added. Human worksheet values never
enter generation, verification, revision prompts, or model cache identities.

Snapshots and analyses are immutable and content-addressed. Only snapshot locators
and independent human worksheet cells are mutable. Worksheet source columns cannot
be silently reassociated with changed outputs. API credentials remain process
environment values; the root `.env` is neither read nor modified by this client.

Preservation checks passed:

- **1,737 CS391 baseline entries unchanged**, using the existing preservation tool.
- **328 pre-existing CS388 regular files unchanged**, checked against a pre-Step-5
  content-hash snapshot. Original pilot answers, claims, judgments, recovery outputs,
  revision records, and frozen configurations were preserved.
- Frozen Step 5 source/code hashes and all 50 ordered question IDs verified.
- No training, dataset download, paper writing, or presentation generation occurred.

## Metrics and independent review

Primary analysis compares signed revised-minus-original answer factual correctness
within the same independently annotated, decidable, non-abstained question pairs.
Correct is 1; incorrect and partially correct are 0. Uncertain labels, absent
outputs, and abstentions are excluded from conditional factuality, with coverage
and failure denominators reported separately. Multiplying the paired difference
by 100 gives percentage points. Paired bootstrap uses 10,000 question-level
replicates, seed 42, and requires at least five decidable pairs. Claims from one
answer are never treated as independent bootstrap samples.

Additional metrics include original extracted-claim factuality, original/revised
answer factuality, independent verifier accuracy, false correction, successful
correction, completeness, question relevance, abstention, information removal and
new errors. Extracted-claim factuality requires faithful extraction and independent
truth review; it is not exhaustive answer factuality. Verifier accuracy requires
independent three-way evidence labels; invalid-inclusive accuracy is separately
reported as operational performance. Missing evidence is never factual falsity.

False correction uses changed answers independently judged originally correct
and carrying explicit yes/no human harm judgments. Successful correction uses
changed originally incorrect/partially-correct answers with decidable revised
truth judgments. A mere textual change is not automatically beneficial or harmful.
At most five changed answers triggers a low-power warning.

Claim worksheets contain original-answer/claim IDs, text, evidence, raw/effective
model labels, citations, extraction flags, and blank independent support,
factuality, faithfulness, citation-adequacy, uncertainty and reviewer fields.
Answer worksheets contain the paired outputs and blank factuality, relevance,
completeness, abstention, harm, quality-change and extraction-completeness fields.
Only `reviewed`/`adjudicated` rows with a reviewer identifier contribute. Blank
human fields produce unavailable/null metrics, never zero accuracy. See the
Step 5 README for the full rubric and categorical values.

Operational analysis reports raw/effective judgments, invalid/unresolved rates,
claims per known extraction, revisions, preservation, extraction failures, retrieval
coverage, API attempts, known stage tokens and service latency. Failed extraction
has unknown claim count; a missing answer is not a perfectly factual empty answer.
Unknown token usage stays unknown. Saved-response historical usage is not a
current-invocation bill; service-time overhead is not end-to-end wall time.

## Completed validation

| Check | Observed result |
|---|---|
| Step 5 offline tests | 17 passed, 0 failures; 0.821 seconds |
| Full CS388 offline suite | 106 passed, 0 failures; 6.195 seconds |
| Frozen question dry run | 50/50 question retrievals completed, each with 3 corpus passages |
| Corpus/text/ID consistency | All 150 dry-run evidence entries matched saved corpus text |
| Prompt payload audit | Question and ordered source passages only; no reference-answer/label fields |
| Paid request attempts | 0 |
| Evaluation answers generated | 0 |
| Answer worksheet | 50 rows with blank output/human fields |
| Claim worksheet | Header only; no invented claims |
| Independent human annotations | 0 |
| Factuality/verifier-accuracy/paired-effect metrics | Unavailable, as required |
| Resume | Same immutable snapshot; no additional stage attempts |
| Live evaluation directory | Not created |

Tests cover the fully mocked generation-through-revision chain, strict extraction
recovery with raw-error preservation, abstention/empty/error denominators,
independent-label gating, feature-free human judgments, paired seeded bootstrap,
correction denominators, shared pacing, token accounting, saved-stage resume,
append-only operational retries, no resampling of completed invalid responses,
annotation preservation, and original-file preservation. All model calls in these
tests use mocked transport.

The production dry run printed actual generation payloads, but did not generate
evaluation answers or execute extraction/verification/revision API stages. Its
absence of claims is not an observed zero-claim generation outcome. The full
pipeline is tested offline with synthetic responses; live behavior is not claimed
to have been validated.

## Outputs and commands

Run ID:
`evaluation_4081d768fea90319b459018934d3e091b1dfc7986d119a97105f8cc3a5cb320a`.

All runtime outputs are under
`cs388/results/evaluation/cs388-final-evaluation-v1/`.
The run directory contains the frozen manifest, inputs, rubric, separate caches,
development illustration, and dry-run artifacts. Its current dry-run snapshot is
`snapshot_483b359fbb732d50b327c1401ac9c4caacc62b11e5f0928eeb51ce57092b14c3`.
Use `<run>/dry_run/latest_snapshot.json` to find `answer_review.csv`,
`claim_review.csv`, `paired_results.jsonl`, and the analysis directory. The dry-run
analysis generated JSON/CSV metrics, Markdown analysis, paired-delta/failure files,
and potential-overcorrection records. Primary metrics are null/unavailable.

Audit/log files: `step5_verification.json`, `pre_step5_snapshot.json`,
`offline_tests.log`, `all_offline_tests.log`, `dry_run.log`, and
`dry_run_resume.log`, directly under the versioned output root.

Offline checks and dry run, from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest discover -s cs388/tests -t . -v
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_evaluation --dry-run
.venv/bin/python -B -m cs388.experiments.analyze_evaluation --mode dry_run
.venv/bin/python -B -m cs388.experiments.check_preservation
```

The real 50-question experiment requires `CS388_API_KEY` or `OPENAI_API_KEY` in
the environment and this explicit paid-call authorization:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_evaluation --execute-api
```

Re-run the same command to resume. To explicitly retry operational errors without
resampling successful or completed-invalid model outputs:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_evaluation --execute-api --retry-errors
```

After live execution, use `<run>/live/latest_snapshot.json` to locate the review
worksheets. Complete independent review, then analyze:

```sh
.venv/bin/python -B -m cs388.experiments.analyze_evaluation --mode live
```

With successful retrieval and no retries, expected uncached requests are
**50 + E + C + R**: initial generation for 50 questions, extraction for `E <= 50`
non-abstained answers, verification for `C` accepted claims with retrieved evidence,
and revision for `R <= 50` eligible answers. Claim count is unknown until execution.
Failures may block later stages; HTTP/operational retries add attempts; cache hits
add none. No fixed total, cost estimate, or factuality improvement is fabricated.

## Limitations and development illustration

The telescope pilot is saved separately with its source hash and excluded from
final metrics. Its resolution answer received an evidence-insufficiency
qualification; this is a potential unnecessary revision due to limited corpus
coverage, not proof of factual falsity or an adjudicated false correction.
Similar qualifications are listed for human investigation without changing labels.

The corpus is small and answer-bearing; retrieved evidence is incomplete. Automated
extraction may omit claims. Human review is required for factual truth, entailment,
ambiguity, extraction completeness, and new revision facts. The worksheet displays
model labels for auditability and may bias reviewers; blinded independent review
would need a separate presentation. Exact automatic abstention detection is narrow;
human abstention fields cover broader cases. No second automated verification loop
was introduced for revised claims. API reproducibility is limited even with a fixed
model snapshot/seed. Few changed answers limit statistical power. No live evaluation
findings or improvement conclusions exist yet.
