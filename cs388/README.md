# CS388: Evidence-Based Verification — Steps 1–2

Implemented: read-only dataset integration, local-only semantic retrieval, versioned
factual answer generation, and structured atomic claim extraction. Claim verification,
selective revision, and final factuality evaluation are **not implemented**.

All commands run from the repository root using the existing environment. The `-B`
and `PYTHONDONTWRITEBYTECODE=1` options prevent imported CS391 modules from creating
bytecode caches in the original directories. All new artifacts stay under `cs388/`.

## Offline tests

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m unittest cs388.tests.test_data cs388.tests.test_retrieval cs388.tests.test_llm cs388.tests.test_generation cs388.tests.test_claims -v
```

These tests use synthetic data, known embeddings, and mocked HTTP. They block network
connections, do not load pretrained weights or train models, and write temporary files
only under `cs388/results/test_tmp/`. Do not substitute the old full test suite: some
CS391 tests regenerate artifacts or fit toy models.

## Dry run: no LLM key or paid calls

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=cs388/results/cache/huggingface HF_HUB_CACHE=cs388/results/cache/hub TORCH_HOME=cs388/results/cache/torch XDG_CACHE_HOME=cs388/results/cache/system TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_generation --phase pilot --dry-run
```

Dry run is also the default when neither mode flag is present. It loads the pinned
local MiniLM snapshot and retrieves semantic top-3 passages, then prints/saves exact
generation payloads and explicitly marked extraction templates. No answer or claim
is generated; the extraction placeholder is `<INITIAL_ANSWER_NOT_GENERATED>`.
Missing local weights cause an error rather than a download.

Step 2 freezes exactly the seed-42 proposal: ten development questions from CS391
validation and 50 evaluation questions from CS391 training. Both pools are historically
exposed through CS391, **not a pristine independent holdout**. All ten development
questions are retained, including short/ambiguous cases. Step 2 has no evaluation-set
execution mode and does not filter questions based on generated outcomes.

## Later paid development pilot: explicit authorization required

Set `CS388_API_KEY` (or `OPENAI_API_KEY`) in the environment without pasting the
credential into source/configuration or versioned files. This client does not read or
modify the root `.env`. Model settings come from frozen configuration, not environment
overrides. Only when ready to authorize a paid ten-question development run, use:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m cs388.experiments.run_generation --phase pilot --execute-api
```

The offline Hugging Face flags prevent model downloads; they do not disable the
explicitly authorized LLM HTTP requests. `--dry-run` and `--execute-api` are mutually
exclusive. There is at most one initial generation and one extraction per question
before retries; recognized abstentions skip extraction. No paid pilot was executed
during implementation. The 50 evaluation questions are never processed by this CLI.

## Outputs, freezing, and resume

Frozen exports under `cs388/data/`:

- `protocol_v1.json`: protocol identity, freeze timestamp, source/code/config hashes.
- `configuration_frozen_v1.json`, `selection_frozen_v1.json`, `prompt_manifest_v1.json`.
- `development_inputs_v1.jsonl`, `evaluation_inputs_v1.jsonl`: label-free inputs.
- `evaluation_only/references_v1.jsonl`: separate references/provenance; never passed
  to a model or used to select evidence.

Run outputs are separated into `cs388/results/dry_run/<protocol_id>/` and, only after
a real API run, `cs388/results/pilot/<protocol_id>/`. They contain immutable answer and
extraction JSON records, `per_question.jsonl`, `claims.jsonl`, `summary.json`, and
`development_review.csv`. Review judgments start blank and are preserved on resume.
An empty dry-run claims file is not an observed zero-claim model result; dry-run claim
counts and answer IDs/text are null.

Original answer/extraction records are written once and content-checked on resume.
They are reused instead of regenerating the baseline. Failed saved originals are also
preserved, not silently retried. Stage-specific API-text caches live under
`cs388/results/cache/generation/`; invalid extraction JSON is reported without an
automatic repair call. Any protocol change requires a new version and new paths,
not deletion/overwriting of frozen artifacts to bypass checks.

Initial generation uses `cs388-factual-answer-v1`, allows up to two or three relevant
sentences, imposes no minimum, and allows abstention. Extraction uses
`cs388-atomic-claims-v1`, requires exact answer spans/Unicode offsets, and records
uncertainty/decontextualization. Structure validation does not establish atomicity,
completeness, factuality, or support; those still need independent human review.

## Reusable read-only interfaces

```python
from cs388.data import NQDataset

dataset = NQDataset()
selection = dataset.select()  # in-memory proposal; runner checks frozen exports
inputs = dataset.input_records(selection, "development")
labels = dataset.evaluation_records(selection, "development")  # evaluation only
```

`input_records()` permits only experiment/question IDs and question text. References,
annotated passage IDs, and source-row labels are isolated in the evaluation API.
Future dataset adapters can keep this boundary without using NQ answer offsets.

```python
from cs388.retrieval import ClaimRetriever

retriever = ClaimRetriever()  # create once; cached local weights, no download
candidates = retriever.retrieve("Penicillin was discovered by Alexander Fleming.")
text = retriever.get_text(candidates[0]["passage_id"])
```

Results contain passage ID, 1-based rank, cosine similarity, exact text, and one query
latency repeated across rows. Do not sum it across passages. Setup costs are separate.
Similarity is never factual support or contradiction. No BM25/reranker instance or
chunk index is added. The shared corpus remains 696 answer-bearing contexts.

## Preservation and documentation

```sh
.venv/bin/python -B -m cs388.experiments.check_preservation
```

This read-only check compares 1,737 pre-existing entries outside `cs388/`, including
ignored research artifacts. It hashes regular files; `.env` is checked by size/mtime
without reading secrets. Git, environments, caches, and symlinks are excluded. Later
intentional non-CS388 changes will correctly cause a mismatch with that baseline.

See [record schemas](RECORD_SCHEMAS.md), [Step 2 report](STEP2_IMPLEMENTATION_REPORT.md),
and [dataset suitability](data/dataset_suitability.md). The [Step 1 report](STEP1_IMPLEMENTATION_REPORT.md)
records the foundation's earlier state; it is preserved as historical documentation.
