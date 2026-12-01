"""Known-vector semantic ranking tests; no real embedding model is loaded."""

import json
from pathlib import Path
from unittest.mock import patch

from cs388.data import file_sha256
from cs388.retrieval import ClaimRetriever
from cs388.tests.fixtures import FakeEncoder, OfflineFixture


class ClaimRetrievalTests(OfflineFixture):
    def make_retriever(self):
        self.model = FakeEncoder()
        with patch("src.semantic.SentenceTransformer", side_effect=AssertionError("Real model loading forbidden")):
            return ClaimRetriever(self.config, model=self.model)

    def test_claim_search_schema_ids_ranking_and_latency(self):
        retriever = self.make_retriever()
        results = retriever.retrieve("Penicillin was discovered by Fleming.")
        self.assertEqual([r["passage_id"] for r in results], [r["passage_id"] for r in self.corpus_rows])
        self.assertEqual([r["rank"] for r in results], [1, 2, 3])
        for row, expected_score in zip(results, (.8, .6, 0.)):
            self.assertEqual(set(row), {"passage_id", "rank", "similarity_score", "text", "retrieval_latency_ms"})
            self.assertAlmostEqual(row["similarity_score"], expected_score, places=6)
            self.assertGreaterEqual(row["retrieval_latency_ms"], 0.)
            self.assertEqual(row["text"], retriever.get_text(row["passage_id"]))
            self.assertNotIn("supported", row)
        json.dumps(results, allow_nan=False)
        self.assertEqual(len({r["retrieval_latency_ms"] for r in results}), 1)
        self.assertEqual(set(retriever.setup_timings_ms), {"model_loading", "corpus_embedding", "index_construction"})

    def test_index_built_once_and_reused(self):
        retriever = self.make_retriever()
        index = retriever._retriever.index
        for _ in range(2):
            retriever.retrieve("Penicillin was discovered by Fleming.", top_k=1)
        self.assertIs(retriever._retriever.index, index)
        self.assertEqual([len(call) for call in self.model.calls], [3, 1, 1])
        self.assertEqual(self.model.calls[0], self.texts)

    def test_lookup_clamping_and_invalid_queries(self):
        retriever = self.make_retriever()
        with self.assertRaises(KeyError):
            retriever.get_text("missing")
        self.assertEqual(len(retriever.retrieve("Penicillin was discovered by Fleming.", top_k=10)), 3)
        for query in ("", " ", None, 42):
            with self.assertRaises(ValueError):
                retriever.retrieve(query)
        for k in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                retriever.retrieve("Penicillin was discovered by Fleming.", top_k=k)

    def test_unknown_duplicate_wrong_text_and_unordered_results_rejected(self):
        retriever = self.make_retriever()
        base = [{"passage_id": r["passage_id"], "text": r["text"], "score": s}
                for r, s in zip(self.corpus_rows, (.8, .6, 0.))]
        invalid = [[dict(base[0], passage_id="unknown"), *base[1:]],
                   [base[0], base[0], base[2]],
                   [dict(base[0], text="wrong source"), *base[1:]],
                   [dict(base[0], score=float("nan")), *base[1:]],
                   [base[1], base[0], base[2]], base[:1]]
        for rows in invalid:
            with patch.object(retriever._retriever, "retrieve", return_value=rows):
                with self.assertRaises(ValueError):
                    retriever.retrieve("Any factual claim.")

    def test_constructor_enforces_local_snapshot_revision_and_cache(self):
        snapshot = self.directory / self.config["embedding_model"]["revision"]
        snapshot.mkdir()
        self.config["embedding_model"]["source_snapshot"] = str(snapshot)
        # Mock the constructor itself, proving production arguments, without loading weights.
        with patch("src.semantic.SentenceTransformer", return_value=FakeEncoder()) as loader:
            retriever = ClaimRetriever(self.config)
        kwargs = loader.call_args.kwargs
        self.assertEqual(loader.call_args.args[0], str(snapshot))
        self.assertTrue(kwargs["local_files_only"])
        self.assertEqual(kwargs["revision"], snapshot.name)
        self.assertIn("cs388/results/cache/embeddings", kwargs["cache_folder"])
        self.assertEqual(len(retriever.corpus), 3)
        self.config["embedding_model"]["source_snapshot"] = str(self.directory / "missing")
        with patch("src.semantic.SentenceTransformer") as loader:
            with self.assertRaises(FileNotFoundError):
                ClaimRetriever(self.config)
            loader.assert_not_called()

    def test_adapter_does_not_write_source_files_or_initialize_reranker(self):
        before = {p: file_sha256(p) for p in self.directory.iterdir()}
        original_open = Path.open

        def read_only(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError(f"Unexpected write: {path}")
            return original_open(path, mode, *args, **kwargs)

        # All fixture embeddings are injected, so even cache writes are unnecessary.
        with patch.object(Path, "open", read_only), patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected mkdir")), patch("joblib.load", side_effect=AssertionError("Reranker loading forbidden")):
            retriever = self.make_retriever()
            retriever.retrieve("Penicillin was discovered by Fleming.")
        self.assertEqual(before, {p: file_sha256(p) for p in self.directory.iterdir()})
