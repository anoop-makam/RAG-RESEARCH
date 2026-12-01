# CS388 NLP Reuse Assessment

Assessment date: November 30, 2026.

CS391: **Evaluating Retrieval Strategies for Retrieval-Augmented Generation**.

Proposed CS388: **Evaluating Evidence-Based Verification for Reducing Hallucinations in RAG Systems**.

## Scope and principal finding

This assessment is based on inspection of source code, tests, public configuration, dataset schemas, saved manifests, and saved results. Existing experiments were not executed; no models were loaded or trained, datasets downloaded, or LLM requests made. The actual `.env` credentials file was not read. This report is the only intended repository addition.

**Implemented:** a reproducible, short-answer RAG research pipeline with three retrieval methods, a frozen relevance reranker, API generation, caching, integrity audits, paired statistical analysis, plots, and human-reviewed answer-level failure cases.

**Not implemented:** a multi-claim generation/verification/revision pipeline or claim-level factuality evaluation. Retrieval accepts arbitrary claim text already, but the corpus and trained relevance model do not establish whether a claim is true. The strongest reuse opportunities are retrieval, corpus identifiers, API transport/accounting patterns, and paired experiment infrastructure.

All new paths and capabilities identified as **proposed** below are recommendations, not completed implementation.

## 1. Repository structure and pipeline entry points

The relevant inspected structure is shown below. Repeated cache files and individual figure files are abbreviated.

```text
RAG-RESEARCH/
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── bm25.py
│   ├── semantic.py
│   ├── reranker_features.py
│   ├── reranker.py
│   ├── generation.py
│   ├── answer_evaluation.py
│   └── evaluation.py
├── experiments/
│   ├── compare_retrievers.py
│   ├── prepare_reranker_data.py
│   ├── train_reranker.py
│   ├── generate_answers.py
│   ├── evaluate_rag.py
│   ├── validate_rag_results.py
│   ├── analyze_rag_results.py
│   ├── generate_rag_figures.py
│   └── analyze_rag_failures.py
├── tests/
│   ├── test_dataset.py
│   ├── test_retrieval.py
│   ├── test_semantic.py
│   ├── test_comparison.py
│   ├── test_reranker_features.py
│   ├── test_reranker.py
│   ├── test_generation.py
│   ├── test_rag_evaluation.py
│   ├── test_validate_rag_results.py
│   ├── test_analyze_rag_results.py
│   ├── test_generate_rag_figures.py
│   └── test_analyze_rag_failures.py
├── data/
│   ├── processed/
│   │   ├── train.jsonl                  # 500 questions
│   │   ├── val.jsonl                    # 50 questions
│   │   ├── test.jsonl                   # 150 questions
│   │   ├── corpus.jsonl                 # 696 distinct contexts
│   │   ├── metadata.json
│   │   ├── reranker_train.csv
│   │   └── reranker_val.csv
│   └── raw/models/                      # cached embedding model
├── models/logistic_reranker.joblib
├── results/
│   ├── bm25_evaluation.json
│   ├── bm25_hit_at_k.csv
│   ├── bm25_predictions.jsonl
│   ├── retrieval_comparison_val.csv
│   ├── retrieval_comparison_val.jsonl
│   ├── retrieval_metrics_val.json
│   ├── reranker_dataset_statistics.json
│   ├── reranker_val_metrics.json
│   ├── reranker_feature_coefficients.csv
│   ├── reranker_comparison.png
│   ├── cs391_experiment_manifest.json
│   ├── cs391_answer_metrics.csv
│   ├── cs391_answer_metrics.json
│   ├── cs391_per_question_results.jsonl # 1,500 scored test records
│   ├── cs391_*.png
│   ├── cs391/pilot/                     # five questions × ten conditions
│   ├── cs391/test/                      # raw generations, scores, figures
│   ├── generation/                      # early pilot, dry-run, response cache
│   ├── validation/                      # integrity audit and recomputed metrics
│   ├── analysis/                        # paired/bootstrap/K analyses
│   ├── figures/                         # publication figures, tables, captions
│   └── failure_analysis/                # selection, manual review, case studies
├── docs/
│   ├── generation.md
│   └── controlled_rag_evaluation.md
├── paper/
│   ├── build_paper.py
│   ├── reference_sources.json
│   ├── cs391_final_paper.md
│   └── ...                             # paper sources and validation reports
├── papers/
├── submission/
│   ├── package_submission.py
│   ├── README.md
│   └── submission_verification.md
├── requirements.txt
├── .env.example                        # public configuration template
├── .env                                # private; not inspected
└── .gitignore
```

No research notebooks were found. There is no root `README.md`; the submission README and two documentation files provide existing execution guidance. No CS388 implementation package was found.

### Existing entry points

These describe existing interfaces; none were executed for this assessment.

| Stage | Entry point | Actual behavior |
|---|---|---|
| Preparation | `python -m src.dataset` | Loads the pinned Hugging Face dataset, validates, samples, and writes processed data and provenance. |
| Individual retrieval | `python -m src.bm25` / `python -m src.semantic` | Searches a configured corpus for a supplied query. |
| Retrieval comparison | `python -m experiments.compare_retrievers` | Compares BM25 and semantic retrieval on validation questions. |
| Reranker preparation/training | `python -m experiments.prepare_reranker_data` / `python -m experiments.train_reranker` | Generates labeled candidate features and fits/selects a logistic model. These are training operations. |
| Small generation run | `python -m experiments.generate_answers` | Uses `RetrievalConditions` and `AnswerGenerator` for four conditions on validation questions. |
| Controlled RAG experiment | `python -m experiments.evaluate_rag --phase pilot` or `--phase test` | Runs ten configurations: baseline plus three retrievers at K=3,5,10; enforces the existing pilot/freeze protocol. |
| Audit and analysis | `experiments/validate_rag_results.py`, `analyze_rag_results.py`, `generate_rag_figures.py`, `analyze_rag_failures.py` | Check and derive CS391 artifacts; these are specialized research scripts, not generic verification engines. |

`experiments/generate_answers.py::RetrievalConditions.retrieve()` is the retrieval composition point. `src/generation.py::AnswerGenerator.generate_answer()` is the generation point. `experiments/evaluate_rag.py::run_experiment()` orchestrates the completed evaluation.

## 2. Dataset

### Source, download, and processing

`src/dataset.py` uses Hugging Face `datasets.load_dataset` with:

- Dataset: **`LLukas22/nq-simplified`**, a simplified Natural Questions dataset with Wikipedia contexts.
- Source identifier: `https://huggingface.co/datasets/LLukas22/nq-simplified`.
- Pinned dataset revision: **`d0b4aa2c6b142fda852d4f4f371c1134560b69fa`**.
- Sampling seed: **42**.

The dataset reference above identifies the source configured in code; no remote source was fetched during this assessment. Download/cache handling is delegated to Hugging Face, with an optional `cache_dir`. The loader does not imply that raw NQ files were saved under `data/raw/`.

`inspect_schema()` checks actual split features. `prepare_answers()` accepts nonempty answer strings paired with integer offsets and verifies that each answer exactly matches its substring in the context. `collect_candidates()` visits source splits in sorted order, rejects unusable rows, and keeps the first usable occurrence of a normalized question. Normalization uses Unicode NFKC, case folding, word extraction, and whitespace joining; stored question text is preserved.

The saved metadata describes **90,882 original training rows and 16,039 original test rows**, pooled before the new research split. There were 65 normalized question duplicates, leaving 106,856 usable unique questions. `build_outputs()` samples 700 sorted question keys with `random.Random(42)` and partitions them into 500/50/150. Thus, these are project-defined splits, not the original Hugging Face train/test boundary. Source split and row index remain in metadata.

### Actual schemas

Source rows consumed by the preparation code:

```python
{
    "question": str,
    "context": str,
    "answers": {"text": list[str], "answer_start": list[int]}
}
```

Each processed question has exactly the following research fields:

```python
{
    "question_id": "q_<SHA256 of normalized question>",
    "question": str,
    "answers": {"text": list[str], "answer_start": list[int]},
    "relevant_passage_id": "p_<SHA256 of exact context>"
}
```

Corpus records are `{"passage_id": str, "text": str}`. Question records do not contain context text: join `relevant_passage_id` to `corpus.jsonl`. Answer offsets are relative to that original full context, not to generated answers or future chunks. Metadata provides `question_sources[question_id]` with original split, row index, and relevant passage ID.

### Construction and limits of the 696-passage corpus

The corpus contains the full contexts of the 700 selected questions, deduplicated by **exact context text**, with stable SHA-256 passage IDs and sorted output. Multiple questions can point to the same retained passage; therefore 700 questions yield **696 distinct contexts**. This is not a collection of independently sampled Wikipedia distractors or a complete Wikipedia index. It includes source contexts for training, validation, and test questions in one shared, fixed retrieval corpus.

These contexts vary from 9 to 48,026 characters. They are not uniformly sized evidence chunks. Processed records do not retain Wikipedia titles, URLs, article IDs, or dates; provenance is limited to source dataset location and text hashes. This limits citation tracing and time-sensitive factuality analysis.

### Suitability for longer answers and claim retrieval

The preparation code has no explicit short-answer length cap, so a long **contiguous extractive span** can pass validation. It does not produce free-form multi-sentence reference answers, atomic claims, proposition coverage labels, or support/contradiction judgments. Existing acceptable answer spans are evaluated as alternatives, not a checklist of facts required in a paragraph.

The corpus can be searched for any claim string. However, a new claim may concern a fact absent from these 696 answer-bearing contexts. Failure to retrieve support means **insufficient evidence in the available collection**, not that the claim is false. The original question's annotated source is not automatically relevant to every claim in a longer answer.

**Proposed:** keep these files immutable. If adding chunked evidence, distractors, expanded questions, or new reference annotations, create a separate CS388 corpus/manifest with parent passage IDs, offsets, and new identifiers. Existing context hashes make the parent mapping straightforward. New evidence coverage must be measured rather than assumed.

## 3. Retrieval

### BM25

`src/bm25.py::BM25Retriever(corpus_path=...)` loads and validates corpus records, sorts them by passage ID, tokenizes using lowercase word matches, and builds an in-memory `rank_bm25.BM25Okapi` index. There is no stemming or stop-word removal in `tokenize()`.

Public search: `BM25Retriever.retrieve(question, top_k=5)`. Module-level `retrieve(question, top_k=5)` lazily caches the default retriever. It returns a ranked list of dictionaries:

```python
{"passage_id": str, "score": float, "text": str}
```

Ties are resolved by passage ID. The result count is bounded by corpus size. Any nonempty, tokenizable query is accepted; the argument name `question` does not require an original dataset question. A factual claim can be passed unchanged. BM25 returns top-ranked passages even when none is adequate evidence; it has no factual-support threshold.

### Semantic search

`src/semantic.py::SemanticRetriever` accepts `corpus_path`, `model_name`, `cache_folder`, `local_files_only`, optional injected `model`, and optional `revision`. The default model is **`sentence-transformers/all-MiniLM-L6-v2`**. Saved experiment metadata pins revision **`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`**, whose cache is present under `data/raw/models/`.

The cached model configuration specifies 384 embedding dimensions and a maximum sequence length of 256 tokens. The constructor encodes passages as normalized `float32` vectors and builds a FAISS **`IndexFlatIP`**. Inner products of normalized vectors give cosine similarity. It uses CPU execution with thread controls. Passage IDs follow the exact corpus-row/vector-row order; BM25's ordering need not be the same because comparisons use IDs.

`SemanticRetriever.retrieve(question, top_k=5)` and the module-level convenience function return the same three result fields as BM25. Queries can be arbitrary nonempty strings, including claims. The constructor records model-loading, corpus-embedding, and index-construction times in `setup_timings_ms`.

No saved FAISS index was found. A new instance rebuilds corpus embeddings and the index; cached model weights are not cached corpus embeddings. `local_files_only=True` prevents model downloads. The default is false, so a naïve default constructor can contact Hugging Face. Long contexts are truncated for embedding even though their full text is returned and can enter a generation prompt. This is a material evidence-retrieval limitation for long contexts.

### Logistic relevance reranker

`src/reranker.py::LogisticReranker.load(path, extractor=...)` loads `models/logistic_reranker.joblib`; `.rerank(question, candidate_passages)` scores candidate IDs or passage dictionaries and returns descending `score` / `relevance_probability` with passage ID and full text. Module-level `rerank()` provides a cached default instance. No fitting is necessary for inference.

Required infrastructure includes the saved joblib bundle, its exact corpus, the matching BM25/semantic retrievers, and `RerankerFeatureExtractor`. The trained pipeline is `StandardScaler` followed by `LogisticRegression`; feature order is:

1. `bm25_score`
2. `semantic_similarity`
3. `word_overlap` — fraction of unique query tokens present in a passage
4. `passage_length` — word-token count

Saved training metadata reports 8,794 training pairs: 500 positives and 8,294 negatives. Twelve positive pairs were force-included during training only. Balanced class weights were used; validation MRR@10 selected **C=0.01** from 0.01, 0.1, 1, 10. The model was not refit on validation labels. The underlying labels indicate the single annotated NQ source, not exhaustive relevance or entailment.

The loader checks corpus provenance when constructing its own extractor. Saved metadata contains an absolute local corpus path, so relocation requires care. Supplying an extractor allows infrastructure sharing but must not bypass corpus/model compatibility checks. The default lazy path may create additional retrievers and download missing embeddings. Explicit construction is preferable in a future CS388 runner.

`src/reranker_features.py::candidate_union()` produces an insertion-ordered mapping from candidate passage IDs to source labels (`BM25`, `semantic`, or `both`). CS391 inference unions BM25 top-10 and semantic top-10 and reranks those naturally retrieved candidates. It cannot recover a passage absent from that pool.

The extractor accepts a factual claim as its query. However, a question-trained relevance model has not been validated on declarative claims. Its predicted relevance probability is **not a calibrated probability of truth, evidential support, or contradiction**. Negation and high lexical overlap can defeat such an interpretation. Frozen inference is an optional reuse experiment, not an already established claim verifier.

### Retrieving text from IDs

`BM25Retriever.passages` and `SemanticRetriever.passages` contain loaded record dictionaries. `RerankerFeatureExtractor.passages` is already a `passage_id -> text` mapping. A proposed corpus adapter can also build this mapping with `src.bm25.read_jsonl()`:

```python
text_by_id = {row["passage_id"]: row["text"] for row in corpus_records}
```

Validate uniqueness and nonempty text before constructing a dictionary, so duplicate IDs cannot be silently overwritten. Claim retrieval requires no answer annotations or original relevant-passage IDs as inputs. BM25 and cosine scores have different scales and must not be compared as support probabilities.

## 4. LLM generation

### Actual model and client

Historical saved experimental records use **OpenAI `gpt-4.1-mini-2025-04-14`**, temperature 0, seed 42, maximum output 64 tokens, and prompt version **`nq-short-answer-v1`**. This identifies the completed experiment, not a live availability check or a guarantee of deterministic outputs.

`src/generation.py` uses Python standard-library `urllib.request`, not an OpenAI SDK. `GenerationConfig` supports `openai`, `openai_compatible`, and `anthropic`; `request_payload()`, `http_transport()`, and `parse_response()` adapt payloads and responses. Provider support is implemented in code; the saved project evidence establishes the OpenAI run, not a new execution of every provider branch.

### Prompt construction and customization boundary

`build_messages(question, passages=None)` constructs the fixed system instruction plus a JSON user message with the question and condition. Evidence passages retain their order and appear as `source_number`, `passage_id`, and `text`. `None` selects the no-retrieval baseline; an empty list selects an evidence-based condition with no sources. Reference answers are not needed or passed by this function.

The current system instruction requests a short name/date/place/phrase with no explanation. Evidence-based responses must use supplied evidence and abstain with `Insufficient evidence.` when necessary; the baseline can use model knowledge and answer `I don't know.`. Questions and sources are treated as data rather than instructions.

**Important:** `AnswerGenerator.generate_answer()` has no custom-system-prompt or custom-messages argument. It always calls the module's fixed `build_messages()` and uses its prompt version. Increasing the output-token limit alone does not create a suitable multi-sentence answer pipeline. Lower-level `request_payload(config, messages)` does accept arbitrary messages and can be reused by a new stage-aware wrapper. Do not monkey-patch the existing system prompt or reuse the CS391 prompt version for new tasks.

### Configuration, retries, caching, and logging

`GenerationConfig.from_env()` and `load_env()` read public settings and credentials from environment variables or a chosen env file; existing environment variables take precedence. `.env.example` documents the existing configuration; `.gitignore` excludes `.env`. Credentials are not hardcoded or included in public settings. Settings cover provider/model/base URL, temperature, output limit, seed where supported, token-limit field, timeout, request pacing, retry limits, and optional input/output prices.

`AnswerGenerator` provides bounded exponential backoff, retryable HTTP-status handling, sanitized API errors, numeric/date `Retry-After`, and request pacing. Defaults include three attempts, an eight-second maximum backoff, and eight requests per minute. Requests with terminal errors are recorded rather than silently discarded. Successful results are cached using exact payload/settings, prompt version, condition, question identity, and provenance. Failed attempts are not treated as completed cache entries. Dry-run mode emits the payload without an API request.

The generated record includes question identity/text, retrieval method, K, ordered passage IDs, messages, answer, provider/model/settings, prompt version, provenance, cache key/status, response model/ID, finish reason, fingerprint, input/output usage, generation and retrieval latency, total elapsed generation time, pacing wait, attempt count/errors, status, timestamp, and optional estimated cost. Generation latency excludes deliberate pacing; total generation time includes it. A cache hit preserves the historical generation information while recording that the current call used the cache.

Costs are estimated only when prices are explicitly configured. Saved pricing is unset, so token counts are available but a defensible dollar total is not. Missing usage must remain missing; retries can incur usage not exposed by a failed response. Cached historical tokens must not be mistaken for newly billed calls.

**Proposed reuse:** retain the transport, configuration, error-sanitization, response-parsing, and hashing helpers. Adapt the cache/retry/accounting design into a new wrapper with explicit stage-specific messages, prompt versions, schema validation, and independent output directories. Claim extraction, verification, and revision need structured-output validation and truncation/error handling that the short-answer wrapper does not supply.

## 5. Evaluation, analysis, and experiment records

### Answer and retrieval metrics

`src/answer_evaluation.py::normalize_answer()` and `score_answer()` implement normalized Exact Match and token-level multiset F1. Normalization handles case, punctuation, articles, and whitespace. Multiple reference spans are scored independently and the best score is used. Empty predictions and recognized abstentions score zero. The scoring version is `nq-squad-em-f1-v1`.

These functions can process longer strings syntactically, but lexical agreement with short NQ references does not measure paragraph factuality, entailment, contradiction, or claim coverage. Keep them only as optional continuity metrics, not the CS388 primary outcome.

`src/evaluation.py::hit_at_k()` and `reciprocal_rank_at_k()` evaluate one annotated relevant passage ID against ranked result dictionaries. `evaluate_retrieval()` aggregates Hit@K using records with question identifiers and source labels. These helpers can support claim retrieval only after independent claim-specific relevance annotations exist. They do not infer relevant evidence from a claim or support multiple acceptable evidence sets without an adapter/new metric.

### Controlled evaluation and integrity checks

`experiments/evaluate_rag.py` validates ordered prompts against actual corpus text, keeps reference scoring outside generation, freezes settings, records hashes/versions/configurations, scores failures explicitly, aggregates usage/timing, and prints paired examples. `validate_rag_results.py` independently recomputes lexical metrics and checks combinations, labels, rankings, and artifact provenance. This is **integrity checking**, not verification of generated facts.

The saved audit reports `READY_WITH_DOCUMENTED_LIMITATIONS`, with 47 passes, eight warnings, no failures, and two unverified items. These are historical report contents; this assessment did not rerun the audit. The test set contains 1,500 scored records: 150 questions across ten configurations.

### Paired statistics and plots

`experiments/analyze_rag_results.py` contains `bootstrap_indices(n, iterations=10000, seed=42)`, `paired_comparison()`, configuration summaries, K sensitivity, and disagreement analysis. It aligns the same question IDs and uses paired resampling with percentile confidence intervals. However, the full analysis runner requires CS391's ten conditions and 150 questions; `paired_comparison()` explicitly expects EM/F1, latency, and usage fields. It is not a generic claim-factuality analyzer.

Existing outputs in `results/analysis/` include:

- `configuration_summary.csv` and `.json`
- `paired_comparisons.csv`
- `bootstrap_confidence_intervals.csv`
- `k_sensitivity.csv`
- `retrieval_answer_relationship.csv`
- `question_disagreements.csv`
- `statistical_analysis.md` and `analysis_manifest.json`

`experiments/generate_rag_figures.py` generates publication-style figures, tables, captions, and manifests under `results/figures/`. Plot styling and export patterns can be adapted, but input validation, labels, configurations, and metrics are specific to CS391.

**Proposed:** reuse bootstrap sampling with new metric aggregation and paired **question-level** resampling. Claims from the same answer are dependent; do not treat each claim as an independent experimental unit to obtain artificially narrow intervals.

### Qualitative and human review infrastructure

`experiments/analyze_rag_failures.py` selects cases, builds source excerpts with offsets, creates/preserves manual-review worksheets, and produces descriptive case studies. `results/failure_analysis/manual_review.csv` contains **24 reviewed cases** with answer-level factual-correctness, evidence-support, failure-cause, notes, and reviewed fields.

Support categories already include supported, contradicted, insufficient, and uncertain in the **human worksheet**. This does not mean an automatic three-way verifier exists. The cases concern short-answer CS391 outputs, not a claim-level gold benchmark. Heuristics flagging lexical mismatch, honorifics, or units are review aids, not semantic factuality judgments. Selection, annotation preservation, and excerpt provenance are useful patterns for new claim-level review.

### Result-format reuse

Existing JSONL stores detailed raw and scored per-question/per-condition records. Scored records add references, EM/F1, abstention, source rank, context-source hit, and candidate-pool hit. CSV/JSON aggregate tables, experiment manifests, checksums, caches, and separate analysis manifests support traceability. CS388 should preserve this layered design but add answer, claim, evidence, judgment, and revision identities rather than overloading existing CS391 records.

## 6. Reusability boundaries and dependencies

The final reuse matrix lists exact modules, interfaces, dependencies, and required changes. Several practical boundaries deserve emphasis:

1. **Read existing data; do not call preparation.** `read_jsonl()` is reusable; `prepare_dataset()` writes the frozen dataset and may download data.
2. **Construct retrievers explicitly once.** Share a validated corpus and encoder/index. Avoid module-level lazy defaults when offline behavior, model revision, or paths matter.
3. **Treat the saved reranker as optional frozen relevance infrastructure.** No training is needed, and no trained artifact is a claim-support classifier.
4. **Use a new prompt-aware LLM layer.** Low-level helpers are reusable; the existing high-level short-answer wrapper is not a general conversation/task client.
5. **Adapt analysis helpers, not entire runners.** Several runners assume 150 questions, ten conditions, specific paths, or exact historical manifests. Some tests invoke these writers; running the entire test suite is not a read-only inspection operation.
6. **Separate all new artifacts.** Existing audits and analysis take broad snapshots of CS391 data/models/results. A new `results/cs388/` folder can enter those snapshots and change future integrity comparisons even if old files are untouched. Prefer a separate root `cs388/` workspace.

The existing `requirements.txt` is a frozen broad environment, including `datasets==5.1.0`, `rank-bm25==0.2.2`, `sentence-transformers==6.2.0`, `faiss-cpu==1.15.1`, `numpy==2.5.4`, `torch==2.15.0`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pandas==3.1.0`, and `matplotlib==3.11.2`. Generation uses standard-library HTTP rather than requiring an API SDK. Installed generic transformer libraries do not establish an implemented NLI model or claim extractor. No dependency installation was performed here.

Some dependencies are transitive: importing semantic retrieval imports BM25; importing reranker features imports `normalize_question` from `src.dataset`, which imports `datasets`. Retaining the original environment is simpler than prematurely attempting production packaging.

## 7. NLP implementation gaps

| Capability | What actually exists | New functionality needed |
|---|---|---|
| Multi-sentence factual generation | Short-answer system prompt, 64-token historical budget | Separate versioned paragraph prompt, suitable questions and token budget, stop/truncation handling, frozen CS388 settings. |
| Atomic claim extraction | No extractor or claim schema | Structured claims with stable IDs, answer-span provenance, decontextualized entities/time qualifiers, validation and coverage checks. |
| Claim-level evidence retrieval | Arbitrary-text BM25/semantic/reranker APIs | Claim-to-query adapter, per-claim rankings and timing, explicit evidence budget, corpus coverage checks; optionally a separately versioned chunk index. |
| Evidence support scoring | Relevance/cosine/BM25 scores; human worksheet labels | A reference-blind evidence-conditioned verifier with exact source IDs/quotes and independently evaluated judgments. Similarity is not support. |
| Supported/contradicted/insufficient classification | Answer-level human categories only | Structured three-way output and definitions; contradiction requires conflicting evidence, not merely lack of support. Separate invalid/API-error status. |
| Confidence/abstention rules | Fixed answer-level abstention strings; no claim calibration | Predeclared insufficient-evidence and uncertainty policy. Do not interpret an LLM confidence number or reranker probability as calibrated factual confidence. |
| Selective revision | No revision stage | Edit only flagged claims, preserve supported content, handle insufficient evidence by a declared remove/qualify/abstain rule, record change traces. |
| Claim-level factuality evaluation | Short-answer EM/F1 and single-source retrieval metrics | Independent before/after claim judgments, factuality/support denominators, contradiction/unknown rates, answer completeness and extraction coverage. |
| Human validation | 24 answer-level reviewed failure cases and worksheet-preservation logic | New claim-level annotation protocol, adjudication/uncertainty, verifier-label checks, preferably a second reviewer on a subset. |
| False-correction analysis | No claim-aligned revision records | Align original and revised claims; count originally correct claims damaged by revision, including newly introduced unsupported claims and deletions. |
| Token/latency comparison | Per-generation usage, retrieval/setup times, retries, optional prices | Aggregate initial generation, extraction, all claim searches/verifications, revision, and optional rechecks; separate cached history from new calls. |

Neither retrieving the original source nor quoting an exact span proves entailment. Passage text may be incomplete, ambiguous, or outdated. Evidence-supportedness and real-world factual correctness must be reported separately. Unsupported claims are not automatically false claims.

## 8. Recommended smallest practical implementation

### Isolation and experimental scope

**Proposed:** create a new `cs388/` package and artifact workspace, importing reusable `src` modules without editing them. Run future modules from the repository root as `python -m cs388.experiments.run_verification` so the parent `src` package remains unambiguous. This is a recommended future interface, not a command available now.

Keep the original dataset, model, configuration, caches, results, manifests, paper, and ZIP unchanged. Use an explicit new configuration file and stage-specific cache under `cs388/`. Future secrets should come from environment variables or an explicitly ignored new env file. A proposed `cs388/.gitignore` should exclude its generated artifacts and secrets without editing the original ignore file.

Start with **one fixed retriever**, preferably the existing semantic retriever using its cached pinned revision. Hold retrieval settings fixed to study verification. A frozen reranker comparison can follow, with its question-to-claim domain limitation reported. Repeating the entire three-retriever-by-three-K grid is unnecessary for the smallest verification study.

Use the same initially generated answer for the before/after pair. Compare that answer with a selective revision of it; do not regenerate a different baseline for each arm. A proposed pilot might request two to four sentences containing three to five factual claims with a larger, explicitly frozen output budget. These are design suggestions, not settings already tested.

NQ questions often ask one short fact. Requesting length alone can encourage irrelevant elaboration. Pilot the suitability of the questions and, if necessary, define separate expanded questions and annotation IDs. Do not treat the existing short answer spans as a complete paragraph reference.

### Data separation and human evaluation

The CS391 test set has already been evaluated and examples reviewed. It is not automatically a pristine unseen CS388 holdout. Use validation material for development, predeclare a separate holdout protocol before CS388 outcomes are inspected, and label any reuse of the exposed 150 questions as retrospective controlled reuse. A genuinely new holdout would require future data selection and authorization; no such dataset was created here.

Keep references and annotation labels out of initial generation, extraction, claim search, verification, and revision inputs. Use them only in the evaluation layer. Verify the verifier against independent human judgments; grading the same outputs with its own labels does not demonstrate factuality improvement.

Report support rate, contradiction rate, insufficient/uncertain rate, abstention, claim coverage, and independent factual accuracy where human labels support it. Predeclare denominators. An empty or fully abstained answer must not receive perfect factuality merely because it expresses no false claims. Bootstrap paired outcomes by question.

False-correction reporting should distinguish the fraction of all originally correct claims harmed from the fraction of changed correct claims harmed. Track deletions, new claims, and unmatched claims separately rather than hiding them in an alignment failure.

### Proposed implementation order and paths

| Order | Proposed new paths | Responsibility |
|---|---|---|
| 1 | `cs388/__init__.py`, `cs388/config.json`, `cs388/.gitignore`, `cs388/data.py` | Isolated namespace; read-only source bridge; fixed question IDs, corpus/model hashes, configuration, independent holdout declaration. |
| 2 | `cs388/retrieval.py` | Validated ID-to-text store; shared explicit retriever; arbitrary-claim search; retained ranks/scores/text and retrieval timing. Optional separate chunk-to-parent map. |
| 3 | `cs388/llm.py`, `cs388/prompts.py` | Stage-aware custom messages, versioned prompts, reusable HTTP/config/parsing helpers, retries/pacing, stage cache, structured response validation, token and error accounting. |
| 4 | `cs388/claims.py` | Atomic extraction; stable claim IDs and original answer spans; decomposition and coverage validation. |
| 5 | `cs388/verification.py` | Per-claim search and three-way evidence judgments with passage IDs, exact quoted evidence, structured uncertainty, and explicit failure states. |
| 6 | `cs388/revision.py` | Deterministic selection policy and bounded selective revision; preserve supported facts; record old/new claims and reasons. |
| 7 | `cs388/evaluation.py`, `cs388/data/` | Human annotation schema/templates, before/after alignment, false-correction and coverage metrics, paired analysis inputs. No claim labels inferred from NQ source IDs alone. |
| 8 | `cs388/experiments/run_verification.py`, `cs388/results/` | Validation pilot then frozen evaluation; append-only stage records, resumable caches, manifests, no original artifact writes. |
| 9 | `cs388/experiments/analyze_results.py`, `cs388/experiments/plot_results.py` | Question-level paired intervals, before/after support/factuality/coverage, false corrections, token and latency tables. |
| Throughout | `cs388/tests/test_retrieval.py`, `test_llm.py`, `test_claims.py`, `test_verification.py`, `test_revision.py`, `test_evaluation.py` | Synthetic fixtures and mocked API transport; no paid calls or training required for unit tests. |

A minimal pipeline is: initial answer → extract claims → retrieve evidence separately for each claim → classify evidence support → revise only flagged claims → independent before/after evaluation. An optional single bounded recheck of changed/new claims can identify unresolved revision errors; it should not become an unlimited revision loop.

Each new record should link `experiment_id`, `question_id`, `answer_id`, stage/prompt version, `claim_id`, source answer span, evidence IDs/ranks/quotes, judgment, revision lineage, status, model settings, tokens, attempts, and latency. Cache identity must include the exact stage input and evidence, so one claim or stage cannot receive another's cached judgment. Quote validation must confirm that the quoted text occurs in the cited passage, while recognizing that occurrence alone does not establish support.

### Reuse matrix

“Direct” means the inspected interface is usable for its stated role, not that it has already been validated for CS388. “Adapt” means implement an isolated new adapter or analogous function; do not change the listed CS391 file.

| Exact existing path | Relevant interfaces | Dependencies | Reuse decision and new work |
|---|---|---|---|
| `src/dataset.py` | `normalize_question`, `stable_id`, `inspect_schema`, `prepare_answers`, `prepare_dataset` | Standard library, `datasets` | Direct normalization/ID concepts and provenance reading. Do not execute preparation. New paragraph/claim schemas and separate data manifest needed. |
| `src/bm25.py` | `read_jsonl`, `tokenize`, `BM25Retriever.retrieve`, module `retrieve` | Standard library, `rank_bm25` | Direct arbitrary-claim ranking and corpus reads; new claim/evidence adapter and support evaluation. |
| `src/semantic.py` | `SemanticRetriever`, `.retrieve`, `.setup_timings_ms` | FAISS, NumPy, PyTorch, Sentence Transformers, BM25 module | Direct fixed-corpus claim search with explicit cached revision/local-only loading. Chunking and claim-retrieval validation are new. |
| `src/reranker_features.py` | `FEATURE_COLUMNS`, `candidate_union`, `RerankerFeatureExtractor.extract`, `build_feature_rows` | NumPy, retrieval modules, `datasets` transitively | Direct union and frozen inference features. Training data generation is not needed. No support/contradiction features exist. |
| `src/reranker.py` | `feature_matrix`, `rank_feature_rows`, `LogisticReranker.load`, `.rerank` | Joblib, NumPy, scikit-learn, feature extractor | Optional direct frozen reranking with artifact compatibility checks. Claim-domain performance and probability calibration are unestablished. No fitting proposed. |
| `src/generation.py` | `GenerationConfig`, `request_payload`, `http_transport`, `parse_response`, `api_error_details`, `retry_after_seconds`, `json_hash`; `AnswerGenerator` | Standard library HTTP/JSON/filesystem | Direct low-level helpers; adapt cache/retry/pacing into new prompt-aware stage wrapper. Fixed high-level short-answer prompts cannot directly serve all NLP stages. |
| `src/answer_evaluation.py` | `normalize_answer`, `score_answer` | Standard library | Direct optional lexical metrics. New claim-level support/factuality/coverage metrics required. |
| `src/evaluation.py` | `hit_at_k`, `reciprocal_rank_at_k`, `evaluate_retrieval` | Standard library, BM25 module | Direct single-gold evidence recovery only when new claim annotations exist. Adapt for multiple evidence IDs/sets. |
| `experiments/compare_retrievers.py` | `validate_inputs`, `check_rankings`, `evaluate_method`, `run_comparison` | Retrieval modules, NumPy, PyTorch, Matplotlib | Adapt validation/timing patterns; runner assumes existing validation schema/count. |
| `experiments/prepare_reranker_data.py` | `prepare_reranker_data`, `write_and_verify_csv` | Feature/retrieval/data modules, NumPy/PyTorch | Reference only for data validation; no new training pairs required for minimal CS388. |
| `experiments/train_reranker.py` | `ranking_metrics`, `tune_pipeline`, `coefficient_rows`, `train_reranker` | Scikit-learn pipeline, retrieval/features, plotting | Preserve as completed provenance. Do not run or retrain; it is not verifier training code. |
| `experiments/generate_answers.py` | `RetrievalConditions`, `.retrieve`, `run_generation` | Generation module and lazily imported retrievers/model | Adapt shared setup and latency patterns. Existing runner always builds all retrieval infrastructure and targets validation short-answer conditions. |
| `experiments/evaluate_rag.py` | `frozen_spec`, `validate_prompt`, `score_records`, `aggregate_results`, `run_experiment` | Existing generation/retrieval/scoring, plotting | Adapt manifest, leak checks, failure accounting, and pilot gates; new runner needed for stage/claim records and isolated paths. |
| `experiments/validate_rag_results.py` | `Audit`, `independent_scores`, `combination_audit` | Mostly standard library; optional model/retrieval audit dependencies | Adapt integrity invariants. Current full audit is CS391-specific and can perform model checks/write reports. Not a factual verifier. |
| `experiments/analyze_rag_results.py` | `bootstrap_indices`, `align_records`, `paired_comparison` | NumPy, audit/scoring helpers | Direct bootstrap index helper; adapt paired metrics and grouping for claim outcomes. Do not execute the fixed CS391 runner. |
| `experiments/generate_rag_figures.py` | Styling, export, plot/table helpers, `load_inputs` | Matplotlib, NumPy, pandas, Pillow | Adapt visual style and exports; new metric labels, inputs, and provenance required. |
| `experiments/analyze_rag_failures.py` | `select_cases`, `excerpt`, `review_template`, `load_review`, `descriptive_counts` | NumPy, pandas, existing analysis/scoring | Adapt human-review selection, provenance, and annotation preservation; new claim labels, revision pairs, and agreement checks required. |
| `tests/test_dataset.py`, `tests/test_retrieval.py`, `tests/test_semantic.py`, `tests/test_comparison.py` | Existing preparation/retrieval tests and fake encoder | Unit-test tools, relevant source dependencies | Reuse fixture patterns in new tests; add claim queries, same-ID mapping, corpus boundaries. Do not run writers as part of inspection. |
| `tests/test_reranker_features.py`, `tests/test_reranker.py` | Feature ordering, missing values, ranking checks | NumPy/scikit-learn and relevant modules | Reuse invariants; some tests fit toy models, so the full suite was not executed. No new training is necessary. |
| `tests/test_generation.py`, `tests/test_rag_evaluation.py` | Mock HTTP/clock, cache, retry, scoring, controlled-run checks | Standard library mocks and tested modules | Strong patterns for offline stage tests; add JSON/claim/quote validation, truncation, no-label-leakage, and stage cache isolation. |
| `tests/test_validate_rag_results.py`, `tests/test_analyze_rag_results.py`, `tests/test_generate_rag_figures.py`, `tests/test_analyze_rag_failures.py` | Audit, paired analysis, plots, annotation preservation tests | Analysis/plot/review dependencies | Adapt integrity patterns. Some invoke artifact-writing pipelines; not a read-only test suite or proof of CS388 correctness. |
| `requirements.txt`, `.env.example`, `.gitignore` | Frozen dependencies, public config, exclusions | Existing environment | Reference directly; create separate CS388 config/ignores if needed. Do not edit credentials or existing experiment settings. |
| `docs/generation.md`, `docs/controlled_rag_evaluation.md`, `submission/README.md` | Existing execution and protocol documentation | None | Reference only; new CS388 instructions must describe its distinct pipeline. |
| `paper/build_paper.py`, `paper/reference_sources.json` | Paper assembly, citation/readiness checks | Standard library; external document/rendering tools depending on path | Optional reporting-pattern reuse; not required for the verification experiment. |
| `submission/package_submission.py` | Source packaging and archive verification | Standard library | Optional later packaging pattern; leave the completed CS391 submission unchanged. |
| `data/processed/`, `models/logistic_reranker.joblib`, cached embedding snapshot | Immutable data, fitted relevance model, encoder weights | Respective loaders | Read-only reuse with recorded hashes. New annotations, evidence variants, caches, and outputs belong under `cs388/`. |

### Prioritized development checklist

- [ ] **P0 — Freeze scope:** declare the new questions/holdout status, one fixed corpus/retriever, independent human evaluation, and primary factuality/support/coverage outcomes.
- [ ] **P0 — Isolate artifacts:** create the proposed `cs388/` workspace, separate configuration/cache/output paths, and read-only source manifests. Preserve all CS391 files and hashes.
- [ ] **P1 — Build the offline skeleton:** validate corpus IDs, claim schemas, exact evidence quotes, prompt leakage guards, structured failures, and stage cache keys with synthetic fixtures/mocked HTTP.
- [ ] **P1 — Add stage-aware generation:** new multi-sentence, extraction, verification, and revision prompt versions with explicit budgets and complete per-stage accounting.
- [ ] **P1 — Implement atomic claims and evidence search:** retain answer spans and claim identities; distinguish retrieval absence from contradiction.
- [ ] **P1 — Implement three-way verification and bounded selective revision:** preserve supported content, log every change, and track unresolved or newly introduced claims.
- [ ] **P2 — Human-validate a separate development pilot:** check extraction coverage, support labels, ambiguity, revision harm, and evidence provenance before freezing settings. Future API runs require a separately authorized execution; none were performed here.
- [ ] **P2 — Freeze and evaluate:** reuse each initial answer for paired before/after analysis; avoid test-driven prompt/model changes and label leakage.
- [ ] **P2 — Analyze honestly:** question-level paired confidence intervals, factuality and evidence support separately, false corrections, coverage/abstention, complete token/latency/error totals, and costs only with configured prices.
- [ ] **P3 — Extend only if justified:** separately version chunked evidence or distractors, assess frozen reranking on claims, and consider additional reviewers or a bounded revision recheck without altering the completed CS391 experiment.
