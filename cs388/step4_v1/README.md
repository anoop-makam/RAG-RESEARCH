# Step 4 v1 — Selective answer revision

This condition pairs **each of the ten frozen original development answers** with
a revision or an unchanged copy of that same answer. It never regenerates the
baseline, changes earlier artifacts, or processes the 50 evaluation questions.
All runtime artifacts are under `cs388/results/revision/cs388-selective-revision-v1/`.

## Run

From the repository root, use the existing environment:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest cs388.tests.test_revision -v
```

Dry-run is the default and needs no credential:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_revision --phase pilot --dry-run
```

Only for a later explicitly authorized paid revision pilot, set `CS388_API_KEY`
or `OPENAI_API_KEY` in the environment, then run:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_revision --phase pilot --execute-api
```

Only one current answer is eligible: the telescope answer has an
`insufficient_evidence` judgment. Nine answers are preserved without an API call.
One eligible answer means at most one logical decision request before the existing
bounded HTTP retries. No paid call was made during implementation. Offline flags
prevent model downloads; they do not disable an explicitly authorized API request.
Existing evidence is reused; there is no model loading, retrieval or training here.

## Frozen model-driven policy

- Supported: retain original text, even where independent human support review is
  pending. A review flag does not silently become an insufficient-evidence label.
- Insufficient evidence: qualify the affected original span with the fixed prefix
  `The retrieved evidence does not establish: `. This does not declare it false.
- Contradicted: a correction is allowed only as an exact retrieved source quotation
  explicitly establishing a replacement. Otherwise remove the affected span. A
  wholly removed answer becomes `Insufficient evidence.`.
- Uncertain, invalid, API-error or unresolved verification: retain and flag; never
  invent a correction. The four Central Powers claims remain unresolved.
- Protected-span overlap: block that edit group rather than risk changing a
  supported/uncertain/unresolved proposition. Overlapping actionable spans are
  processed as one union span; a group containing insufficiency is qualified.
- No cleanup or rewriting outside permitted spans. A partially removed sentence
  may need human readability review; the code does not silently change other text.
- Every new correction quotation is a candidate factual claim requiring later
  independent verification. Qualification scope and all changed/removed claims
  also require independent harm/false-correction review.

The LLM receives the original question/answer, claim IDs/text/spans, original and
recovered model statuses/labels, evidence/citations and frozen policy. It receives
neither reference answers nor evaluation-only human annotations. A projection
allowlist removes human fields before prompt construction **and cache identity**.

The LLM does not rewrite the whole answer. It returns exactly:

```text
{
  decisions: [{
    group_id: eligible edit group ID,
    action: qualify | remove | correct,
    reason: nonempty string,
    replacement_quote: null | {passage_id: retrieved ID, quote: literal source text}
  }]
}
```

Local code applies exact original spans. `correct` requires a literal quotation
from the group's retrieved evidence. `qualify` uses the fixed prefix; `remove`
uses an empty replacement. No model-supplied offsets or free-form added facts are
accepted. Every eligible group must appear exactly once; protected/unknown groups,
extra fields, malformed responses, nonexistent quotations and disallowed actions
are rejected. Raw responses/errors are retained, not automatically repaired.

Literal source matching proves provenance, not entailment or real-world truth.
A model can select an inappropriate quotation or misclassify an originally true
claim. This policy limits arbitrary edits, but does not guarantee no false
corrections. Independent human assessment remains necessary.

## Stage client and provenance

`RevisionClient` reuses the frozen `StageLLM` transport through its legacy
`initial_answer` channel, supplying **only** the new revision prompt. Explicit
`logical_stage=selective_revision`, the new prompt version, lineage, exact payload
and isolated Step 4 cache prevent mixing original generation and revision. The
frozen client's stage allowlist/source are unchanged.

The requested model is `gpt-4.1-mini-2025-04-14`, temperature 0, seed 42, with a
1,536-token decision-output budget. Other request/retry settings come from the
frozen generation configuration. No credentials are stored in configuration or
read from the old root `.env`.

## Outputs

The runner hashes inputs, policy, prompt and code to select `<revision_run_id>`:

```text
<revision_run_id>/
├── manifest.json
├── prompt.json
├── independent_claim_review.csv           # 21 independent annotation rows
├── dry_run/
│   ├── records/<original_answer_id>.json
│   ├── before_after_pairs.jsonl
│   ├── before_after_review.csv             # ten answer pairs, human cells blank
│   └── summary.json
├── pilot/                                # only after --execute-api
│   └── ...same record/review files...
└── cache/selective_revision/              # completed API-text cache
```

Nine preserved answers have identical original/revised text and reuse the
original answer ID. The pending dry-run answer has **null** revised text/ID, not a
fabricated outcome. An accepted changed answer gets a stable ID linked to the
same original. Records contain claim actions, original/revised fragments,
verification IDs, evidence, reasons, new-claim candidates, model/usage/latency,
truncation/errors and a content digest. API failures or invalid responses produce
no accepted revised text; original text is retained for comparison.

Saved records are immutable and resumed without another logical request. Inputs
and record digests are checked before resume, and errors are preserved instead of
silently regenerated. New protocol choices require a new version/namespace. Use
the run directory reported by the current CLI; earlier implementation dry runs,
if present, remain separate under their own code/input hashes.

## Independent review

`independent_claim_review.csv` retains original model status/label separately from
any recovered model label. Full source context, quotation-recovery candidates,
extraction/support-review flags and prior annotations are included for inspection.
New fields are blank: `human_extraction_faithfulness`, `human_evidence_support`,
`human_factuality`, `human_citation_adequacy`, `reviewer`, `reviewer_notes`,
`review_status`. Record factuality only if independently assessed, with source/date
details in notes. Human evidence labels can use supported/contradicted/
insufficient_evidence/uncertain without altering historical model predictions.

For Central Powers, a reviewer may inspect the complete passage and record a
separate support judgment; original invalid status remains invalid. For Hallmark,
model labels remain supported while channel-identity support is flagged. Human
annotations in this new file are never consumed by the automated revision plan.

`before_after_review.csv` separately records blank human before/after factuality,
false-correction, coverage and new-claim-verification fields. User annotations are
preserved on rerun and cannot be reassociated with changed source/prediction rows.

See [the Step 4 report](../STEP4_IMPLEMENTATION_REPORT.md). No final factuality
evaluation or paper is produced by this stage.
