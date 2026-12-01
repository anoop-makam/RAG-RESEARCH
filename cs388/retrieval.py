"""Local-only semantic claim search; similarity is not evidence support."""

import math
from time import perf_counter

from cs388.config import load_config, source_path, artifact_path, validate_config
from cs388.data import CorpusStore, file_sha256


class ClaimRetriever:
    """Build one shared SemanticRetriever per adapter instance, with exact IDs.

    An injected embedding model is for offline tests. Production reads weights
    from the pinned local snapshot; any cache destination stays under cs388.
    Import alone does not load a model, build an index, or write files.
    """

    def __init__(self, config=None, *, model=None):
        self.config = load_config() if config is None else validate_config(config)
        dataset = self.config["dataset"]
        self.corpus = CorpusStore(source_path(dataset["corpus_path"]), dataset["corpus_sha256"])
        embedding = self.config["embedding_model"]
        snapshot = source_path(embedding["source_snapshot"])
        if model is None and (not snapshot.is_dir() or snapshot.name != embedding["revision"]):
            raise FileNotFoundError("Pinned embedding snapshot is missing; no download will be attempted.")
        # Lazy import keeps the dataset reader and configuration model-free.
        from src.semantic import SemanticRetriever

        self._retriever = SemanticRetriever(
            corpus_path=self.corpus.path, model_name=str(snapshot),
            cache_folder=artifact_path(self.config["artifacts"]["embedding_cache"]),
            local_files_only=True, model=model, revision=embedding["revision"],
        )
        if (self._retriever.passage_ids != self.corpus.passage_ids
                or any(row["text"] != self.corpus.get_text(row["passage_id"])
                       for row in self._retriever.passages)
                or self._retriever.index.ntotal != len(self.corpus)
                or file_sha256(self.corpus.path) != self.corpus.sha256):
            raise ValueError("Semantic index and source corpus are not aligned.")
        self.setup_timings_ms = dict(self._retriever.setup_timings_ms)

    def get_text(self, passage_id):
        return self.corpus.get_text(passage_id)

    def retrieve(self, claim, top_k=None):
        """Return ranked evidence candidates, NOT supported/contradicted labels.

        retrieval_latency_ms is one total query duration repeated in its rows;
        do not sum it across passages. One-time setup is reported separately.
        """
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be a nonempty string.")
        k = self.config["retrieval"]["top_k"] if top_k is None else top_k
        if type(k) is not int or k < 1:
            raise ValueError("top_k must be a positive integer.")
        started = perf_counter()
        ranked = self._retriever.retrieve(question=claim, top_k=k)
        elapsed = (perf_counter() - started) * 1000
        results, seen = [], set()
        previous = math.inf
        if len(ranked) != min(k, len(self.corpus)):
            raise ValueError("Unexpected number of retrieved passages.")
        for rank, row in enumerate(ranked, start=1):
            pid, score = row.get("passage_id"), row.get("score")
            if not isinstance(pid, str) or pid not in self.corpus.text_by_id or pid in seen:
                raise ValueError("Retriever returned an unknown or duplicate passage ID.")
            if row.get("text") != self.corpus.get_text(pid):
                raise ValueError("Retrieved text differs from the exact source passage.")
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or score > previous + 1e-7
                    or score < -1.0001 or score > 1.0001):
                raise ValueError("Invalid or unordered cosine similarity scores.")
            results.append({"passage_id": pid, "rank": rank,
                            "similarity_score": float(score), "text": row["text"],
                            "retrieval_latency_ms": elapsed})
            previous = score
            seen.add(pid)
        return results
