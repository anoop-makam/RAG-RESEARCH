# CS388 Step 1 implementation report

Date: November 30, 2026.

Project: **Evaluating Evidence-Based Verification for Reducing Hallucinations in
RAG Systems**.

## Delivered scope

Implemented an isolated `cs388/` foundation: versioned proposed configuration,
read-only Natural Questions integration, separated model-input and reference
APIs, deterministic question selection, local-only semantic claim retrieval,
dataset suitability inspection, and offline tests.

**Not implemented:** multi-sentence answer generation, atomic claim extraction,
evidence-support classification, selective revision, or factuality evaluation.
No LLM/API call, answer generation, remote model loading, dataset download,
training, or CS391 experiment execution occurred.

`NLP_REUSE_ASSESSMENT.md` was read before implementation. The assessment already
existed at the start of this step and was not modified.

## 1. Files created

```text
cs388/
├── __init__.py
├── README.md
├── STEP1_IMPLEMENTATION_REPORT.md
├── config.json
├── config.py
├── .gitignore
├── data.py
├── retrieval.py
├── experiments/
│   ├── __init__.py
│   └── check_preservation.py
├── tests/
│   ├── __init__.py
│   ├── fixtures.py
│   ├── test_data.py
│   └── test_retrieval.py
├── data/
│   ├── dataset_suitability.md
│   └── cs391_preservation_manifest.json
└── results/
    ├── .gitkeep
    ├── step1_offline_tests.log
    └── step1_verification.json
```

The empty `results/test_tmp/` directory may remain after test cleanup. Runtime
logs, verification JSON, caches, and temporary artifacts are ignored by the new
local `.gitignore`; source/configuration/docs and the preservation manifest are
not ignored by it. No selection export or generated-answer file was created.

Additional files beyond the proposed minimum have specific purposes:

- `config.py`: shared path containment and configuration validation, without
  duplicating policy between data and retrieval.
- `tests/fixtures.py`: shared synthetic data and deterministic mock embeddings.
- Preservation manifest and `experiments/check_preservation.py`: reproducible
  content-integrity comparison, including ignored research results.
- `results/.gitkeep`: preserves the empty artifact directory in a source checkout.
- Test log and verification JSON: record actual checks rather than assumed success.

## 2. Existing modules reused

| Module | Interfaces reused | Role |
|---|---|---|
| `src/bm25.py` | `read_jsonl` | Existing JSONL reader with line-level errors. No BM25 retriever is constructed. |
| `src/dataset.py` | `normalize_question`, `prepare_answers`, `stable_id` | Existing normalization, exact text/offset validation, and stable hashes. `prepare_dataset` and `load_dataset` are not called. |
| `src/semantic.py` | `SemanticRetriever` | Existing normalized embeddings and FAISS index/search implementation, injected with a mock encoder during tests. |

There is no import or construction of the optional logistic reranker in the
adapter. Tests prohibit `joblib.load`. Existing source files were reused through
imports, without patches to their implementation. Mock patches exist only inside
the new tests.

## 3. Tests and actual verification results

The final targeted test execution completed successfully:

```text
Ran 16 tests in 4.487s
OK
```

Full log: `cs388/results/step1_offline_tests.log`. This contains an informational
PyTorch message about unsupported multiprocessing redirects on macOS; it did not
cause a failure. No real pretrained embedding model was loaded. Synthetic
unit-vector encodings were searched using the existing FAISS implementation.

Coverage includes:

- Valid dataset loading, malformed JSON, checksum mismatch, invalid questions,
  answer text/offset validation, missing references, and missing provenance.
- Stable, unique question IDs across source splits; deterministic disjoint
  selection; incompatible/overlapping/forged selections and size errors.
- Allowlisted model inputs without reference answers, relevant source IDs, or
  source-row labels; evaluation records returned separately as independent copies.
- Corpus ID/text hashes, exact text deduplication, immutable lookup, missing IDs.
- Arbitrary declarative claim queries, known-vector ranking, index/ID order,
  query-result schema, finite similarity scores, rank and latency fields.
- One-time index construction/reuse, K clamping, invalid queries/K, unknown or
  duplicate result IDs, wrong source text, and unordered rankings.
- Production constructor arguments: pinned local snapshot, pinned revision,
  `local_files_only=True`, CS388 cache path; missing snapshots fail without a
  fallback download. This constructor test still uses a mock model loader.
- Artifact containment including symlink escapes; explicit exclusion of CS391
  test paths and prevention of pristine-holdout declarations.
- Read-only loading and adapter operations with write/mkdir guards; network
  connection blockers and a prohibition on reranker deserialization.

A separate **read-only integration check**, using actual processed files and no
embedding model, successfully validated both configured source pools (500 train
and 50 validation questions) against the 696-passage corpus and metadata. The
default in-memory proposal contained ten development and 50 evaluation questions,
with no answer/source-label fields in model inputs. The returned manifest status
was `proposed_not_frozen`. No evaluation outcomes or generated responses exist.

The preservation comparison found **1,737 baseline entries and 1,737 current
entries**, with no changed, removed, or added files outside `cs388/` in its scope.
Existing regular files are content-hashed; private `.env` is checked only by
size/mtime. Git internals, environments, Python/tool caches, and symlinks are
excluded. The original ignored data, model payloads, results, and paper/submission
files are included as regular files. The verification summary is saved under
`cs388/results/step1_verification.json`.

## 4. Configuration and data choices

`config.json` uses schema version 1 and config version `cs388-foundation-v1`.
All research settings are initial proposals, not validated hyperparameters.

| Setting | Initial value / interpretation |
|---|---|
| Project ID | `cs388-evidence-verification` |
| Random seed | 42, local RNG over sorted question IDs |
| Generation model identifier | `gpt-4.1-mini-2025-04-14`, historical CS391 identifier only; generation disabled |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Source dataset | `LLukas22/nq-simplified`, revision `d0b4aa2c6b142fda852d4f4f371c1134560b69fa` |
| Source corpus | Read-only `data/processed/corpus.jsonl`, pinned SHA-256 |
| Retrieval | Semantic, K=3, no reranker |
| Model loading policy | Explicit local snapshot, `local_files_only=True`; no automatic download |
| Development proposal | Ten questions sampled from CS391 validation |
| Evaluation proposal | 50 questions sampled from CS391 training; target range 40–60 |
| Holdout status | Proposed, not frozen; previously exposed CS391 pools, not pristine |
| Prompt versions | Null placeholders for initial answer, extraction, verification, and revision |
| Independent evaluation | Human judgments required; source support separate from factual correctness; uncertainty allowed; second-reviewer subset/schema still to be finalized |
| New artifact locations | Explicit paths under `cs388/data/` and `cs388/results/`, including separate caches |

Evaluation defaults to training-source questions only as a provisional reuse
choice: these were used in CS391 and are explicitly exposed. This is not evidence
that they constitute an unseen NLP holdout. The previously inspected CS391 test
set is not loaded by this reader. Original Hugging Face source split/row remains
available in evaluation-only provenance; it is distinct from the later CS391
train/validation/test partition.

`NQDataset` validates references but does not expose them through `input_records`.
It preserves exact parent passage IDs and source hashes. Experiment identity is
derived from configuration and source hashes; CS388 question identity is derived
from the project identifier and original stable question ID. Identical settings
and data reproduce identities and selections. The selection manifest records
actual selected IDs and is only returned in memory, never automatically saved.

The semantic adapter reads the original local model snapshot while directing its
cache destination to `cs388/results/cache/embeddings/`. Real snapshot loading was
not exercised in Step 1. Query results contain `passage_id`, 1-based `rank`,
`similarity_score`, exact `text`, and `retrieval_latency_ms`. Query latency excludes
setup, which is exposed separately. The same total query latency is repeated per
result row and must not be summed across rows. Similarity never becomes a
support/contradiction label.

## 5. Dataset suitability findings

See `cs388/data/dataset_suitability.md` for the inspected examples and scope.
The seed-42 development proposal contains both plausible explanatory questions
and weak candidates. The First World War and Central Powers contexts contain
several related statements. Film/music contexts contain additional facts despite
questions requesting only one name. The Hallmark/DirecTV context contains just 26
characters, making forced multi-sentence generation particularly inappropriate.

Some other validation facts are dated, including old restaurant counts and TV
announcements. Flattened tables can lose relationships, and single-surname
contexts can be ambiguous. Across 50 validation questions, context lengths are
26–14,088 characters (median 525.5); length does not prove evidential coverage.

Conclusion: the collection can support a bounded retrospective pilot, but not a
blanket assumption that every question has enough evidence for several claims.
Expanded questions or a different dataset may be required for the final design.
Such changes need a separate protocol, IDs, and human annotations before outcome
inspection. No eligibility filter or gold factuality labels were created here.

## 6. Limitations

- No factuality improvement has been measured; the verification pipeline does
  not yet exist.
- Semantic behavior was tested with deterministic embeddings, not a pretrained
  model quality run. Local model availability was inspected, not executed.
- Existing NQ references are extractive alternatives, not multi-claim answer gold.
- The corpus is a controlled answer-bearing prototype, not full Wikipedia. It
  may lack evidence for generated claims, distractors, or contradictory sources.
- The embedding model's 256-token window truncates long contexts; no chunk index
  was introduced. Missing evidence is not contradiction.
- Reused question pools are historically exposed; final holdout and expanded
  question policies remain unresolved.
- Future adapters must implement their own source validation while retaining
  the model-input/evaluation-only boundary. This step adds one NQ adapter, not a
  general dataset framework.
- Artifact path validation applies to this foundation; future writers must use
  it rather than introducing unvalidated output paths. The preservation utility
  detects content changes in its stated scope, not every possible system effect.
- No secrets were read, no packages installed, and original dependency/configuration
  files were not changed.

## 7. Exact test and preservation commands

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -B -m unittest cs388.tests.test_data cs388.tests.test_retrieval -v
```

```sh
.venv/bin/python -B -m cs388.experiments.check_preservation
```

These are the only new test modules required for this step. The preservation
command is read-only and exits nonzero on differences. Detailed read-only usage
examples for data selection and future retrieval are in `cs388/README.md`.

## 8. Remaining work for Step 2

1. Resolve question suitability and expansion policy on development material;
   declare the evaluation exposure/holdout limitations and freeze a selection
   before inspecting CS388 outcomes.
2. Design independent human claim-level annotation and review protocols, with
   support, factuality, uncertainty, coverage, and false-correction definitions.
3. Add a separate prompt-aware LLM client and versioned multi-sentence initial
   answer prompt. Reuse CS391 low-level HTTP/accounting helpers without editing
   its fixed short-answer prompt or caches.
4. Add structured atomic claim extraction, then claim evidence verification and
   bounded selective revision in later stages. Keep references out of all model
   inputs and record stage-specific failures, usage, latency, and lineage.
5. Introduce API experiments only under a separately authorized run; offline
   foundation tests alone do not validate factual judgments or model settings.

**Preservation confirmed:** all existing CS391 research files remain unchanged.
All additions from this implementation step are under `cs388/`.
