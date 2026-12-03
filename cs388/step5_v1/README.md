# Step 5: frozen 50-question evaluation

This protocol compares original top-3 semantic RAG answers with answers processed
by the existing claim verifier and selective revision policy. It uses exactly the
50 ordered questions selected previously. They were historically exposed through
CS391 training and are **not a pristine unseen holdout**. There is no question
limit, outcome-based filtering, prompt tuning, model training, or revised-answer
verification loop in this experiment.

## Commands

Run from the repository root, with the existing virtual environment and cached
pinned MiniLM model. Offline execution requires no API credentials:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest discover -s cs388/tests -t . -v
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_evaluation --dry-run
.venv/bin/python -B -m cs388.experiments.analyze_evaluation --mode dry_run
```

The default runner mode is also dry-run. It retrieves question evidence and prints
generation payloads, but generates no answers, claims, or judgments. Its 50 answer
worksheet rows have blank outputs and human fields; the claim worksheet contains
only a header. These are plans, not observed zero-claim answers.

For the real experiment, provide `CS388_API_KEY` or `OPENAI_API_KEY` in the process
environment. The client does not automatically load the root `.env`; no credential
is written into the protocol. The following command explicitly authorizes paid
requests and runs all 50 questions:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_evaluation --execute-api
```

The model and public settings come from the existing frozen configuration:
`gpt-4.1-mini-2025-04-14`, temperature 0, seed 42, shared 8-RPM pacing, and stage
output budgets 256/2048/1536/1536 for generation/extraction/verification/revision.
The semantic model is the existing pinned MiniLM, with the unchanged 696-passage
corpus. Offline flags prevent embedding-model downloads, not explicitly authorized
LLM requests. Seeds and frozen settings do not guarantee identical API generations.

Resume by running the same command. Successful stages and completed but invalid
model outputs are reused, not sampled again. To explicitly append new attempts
for operational failures only:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m cs388.experiments.run_evaluation --execute-api --retry-errors
```

There are at most three saved attempts per stage identity. Each API stage also
uses the existing bounded HTTP retry policy. Use one runner process at a time.
Failed attempts remain saved and included in operational accounting. Completion
validation failures do not authorize another model sample. Strict offset recovery
and the existing narrow verification recovery are deterministic local operations.

After live execution, annotate its worksheets and run:

```sh
.venv/bin/python -B -m cs388.experiments.analyze_evaluation --mode live
```

## Artifact layout and freezing

`cs388/step5_v1/config.json` declares the rubric and denominator policies before
outcomes. The first runner invocation writes `frozen_manifest.json`, pinning all
50 IDs, source/configuration/corpus/code hashes, model and prompt settings, package
versions, and bootstrap settings. A changed frozen implementation is rejected;
future protocol changes require a separately declared version.

All new runtime artifacts are under
`cs388/results/evaluation/cs388-final-evaluation-v1/evaluation_<hash>/`:

- `manifest.json`, `question_inputs.jsonl`, `annotation_rubric.json`.
- Separate `dry_run/` and `live/` directories with immutable
  `stages/<stage>/<input-hash>/attempt_NNNN.json` records.
- `cache/` for separate stage-response and corpus-embedding caches.
- `<mode>/snapshots/snapshot_<hash>/paired_results.jsonl`, `claims.jsonl`,
  `claim_review.csv`, and `answer_review.csv`.
- `<mode>/latest_snapshot.json`: a mutable locator, not an experimental record.
- `<snapshot>/analysis/analysis_<hash>/metrics.json`, `metrics.csv`, `analysis.md`,
  `analysis_manifest.json`, `per_question_paired_deltas.jsonl`,
  `potential_overcorrections.jsonl`, and `failures.jsonl`.
- `development_illustration.json`: sourced telescope pilot example, explicitly
  excluded from evaluation measurements.

Only human cells in review worksheets are intended for editing. Source columns
must remain unchanged. Resuming preserves existing human cells. New operational
attempts can produce a new immutable snapshot and new worksheets; never silently
transfer annotations to changed observations. Analysis is keyed by input and
worksheet hashes, preserving earlier analyses when annotations change. Inspect
`latest_snapshot.json` to locate the current worksheets. There are no invented
claim rows for failed extraction or dry-run plans.

## Independent annotation rubric

Complete `reviewer` and set `review_status` to `reviewed` or `adjudicated` before a
row contributes to human metrics. Blank or `pending` rows do not contribute.
Unknown categorical values raise an error. Use `uncertain`/`not_assessed` when
appropriate and document uncertainty and external factual sources in notes.

Claim reviewers judge extraction faithfulness against the original answer,
three-way evidence support against the retrieved passages, citation adequacy, and
factuality independently. `supported` requires direct support for the complete
claim; `contradicted` requires explicit conflict; missing support alone is
`insufficient_evidence`. A quotation being present does not establish entailment.
A factual claim may be correct outside this limited corpus while its evidence is
insufficient. Review Hallmark-type entity ambiguity and all extraction flags;
do not copy model labels into human fields. The worksheet exposes model judgments
for auditing, so blinded independent annotation would require a separate view;
this is a potential review-bias limitation.

Answer reviewers assess original/revised factuality, question relevance,
completeness, abstention, information incorrectly removed, new errors, and overall
quality change. Inspect all answer sentences, including unextracted or newly
introduced facts. Mark extraction completeness separately. An unnecessary
qualification can worsen quality even without introducing a false factual claim;
record that distinction rather than inferring harm from a string change.

Allowed categories are frozen in `config.json`. Factuality is `correct`,
`incorrect`, `partially_correct`, `uncertain`, `abstained`, or `not_assessed`.
Completeness is `complete`, `partial`, `incomplete`, `uncertain`, or `not_assessed`.
Binary review fields accept `yes`, `no`, `uncertain`, or `not_assessed`. Quality
change is `improved`, `worsened`, `preserved`, `uncertain`, or `not_assessed`.

## Metrics and denominators

- Primary paired change is the **signed revised-minus-original** independently
  annotated answer-correctness proportion (multiply by 100 for percentage points).
  Only the same questions with decidable, non-abstained, nonempty answers in both
  conditions contribute. `correct=1`; `incorrect` and `partially_correct=0`.
- Original extracted-claim factuality uses independently reviewed, faithful claims
  with decidable truth labels. It does not measure exhaustive answer factuality.
  Original and revised answer factuality are also reported separately.
- Verifier accuracy compares usable predictions to independent three-way support
  judgments on faithful claims. Invalid-inclusive accuracy additionally counts
  missing predictions as operational misses, not false claims.
- False correction rate uses changed, originally correct answers with an explicit
  independent yes/no harm judgment. Successful correction rate uses changed,
  originally incorrect/partially-correct answers with decidable revised factuality;
  the numerator is revised correct. Both report actual eligible denominators.
- Human completeness and question relevance are distinct from output availability.
  Human abstention labels supplement exact-string automatic abstention detection;
  broader abstention wording requires manual review.
- API failures and absent outputs retain question rows. They are not correct empty
  answers or observed zero-claim answers. Failed extraction has unknown claim count.
  Conditional factuality excludes failures/abstentions/uncertain labels; output
  coverage, failure counts, and excluded denominators must be considered alongside it.
- Empty human fields yield `null`/unavailable metrics, never zero accuracy. Model
  support labels never supply human factuality or independent verifier gold labels.
- Source Hit@3 is original-question annotated-source recovery only. Claim retrieval
  success is operational coverage, not claim relevance recall or factual support.

Secondary results include claim counts, raw/effective judgment distributions,
invalid/unresolved rates, revised/unchanged proportions, extraction failures,
stage latency, known token usage, request attempts and overhead versus initial
RAG. Cached historical usage is not a bill for the current invocation. Unknown
usage remains unknown. Known service-time overhead excludes setup, deliberate
pacing and unlogged local work; it is not end-to-end wall time.

Use 10,000 paired question-level bootstrap replicates, seed 42, for a 95% percentile
interval when at least five decidable paired questions exist. Claims are not treated
as independent bootstrap samples. At most five changed answers triggers a low-power
warning. No significance or improvement conclusion is inferred automatically.

Pilot issues receive no question-specific label overrides. Only established unique
literal extraction-offset alignment and narrow JSON/quotation-format recovery are
allowed. Original records remain intact; unresolved/uncertain/truncated/error
responses remain distinct. Ellipsis expansion remains review-only. The telescope
pilot is a potential evidence-coverage-driven overcorrection, not an adjudicated
false fact and not an evaluation observation.

## Expected calls

With successful retrieval and no HTTP retries, the uncached request count is
**50 + E + C + R**: 50 initial answers, `E <= 50` non-abstained answer extractions,
`C` verifications for accepted extracted claims with retrieved evidence, and
`R <= 50` eligible answer-level revision calls. `C` is unknown before generation.
Failures can block later stages; retries add attempts; cache hits add none. At
the frozen shared 8 RPM, runtime depends on the observed number of claims and
eligible revisions. No answer-quality or cost outcome is assumed.
