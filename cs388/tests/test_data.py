"""Read-only loading, deterministic selection, and label isolation tests."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

from cs388.config import ROOT, artifact_path, validate_config
from cs388.data import CorpusStore, NQDataset, QuestionSelection, file_sha256
from cs388.tests.fixtures import OfflineFixture


class DataTests(OfflineFixture):
    def test_load_and_separate_reference_api(self):
        dataset = NQDataset(self.config)
        selection = dataset.select()
        inputs = dataset.input_records(selection, "development")
        self.assertEqual(set(inputs[0]), {"experiment_id", "cs388_question_id", "question_id", "question"})
        self.assertNotIn("answers", json.dumps(inputs))
        self.assertNotIn("relevant_passage_id", json.dumps(inputs))
        self.assertTrue(inputs[0]["cs388_question_id"].startswith("cs388_q_"))
        evaluation = dataset.evaluation_records(selection, "development")
        self.assertEqual(evaluation[0]["answers"], self.rows[0]["answers"])
        self.assertEqual(evaluation[0]["provenance"]["source"]["row_index"], 0)
        self.assertTrue(evaluation[0]["provenance"]["previous_cs391_exposure"])
        evaluation[0]["answers"]["text"].clear()
        inputs[0]["question"] = "changed caller copy"
        self.assertEqual(dataset.evaluation_records(selection, "development")[0]["answers"], self.rows[0]["answers"])
        self.assertEqual(dataset.input_records(selection, "development")[0]["question"], self.rows[0]["question"])

    def test_deterministic_disjoint_selection_and_proposed_manifest(self):
        dataset = NQDataset(self.config)
        first = dataset.select()
        second = NQDataset(deepcopy(self.config)).select()
        self.assertEqual(first, second)
        self.assertFalse(set(first.development) & set(first.evaluation))
        manifest = dataset.selection_manifest(first)
        self.assertEqual(manifest["status"], "proposed_not_frozen")
        self.assertFalse(manifest["pristine_holdout"])
        self.assertEqual(len(manifest["source_sha256"]["corpus"]), 64)
        with self.assertRaisesRegex(ValueError, "only"):
            dataset.select(evaluation_size=3)
        for size in (0, -1, True, 1.2):
            with self.assertRaises(ValueError):
                dataset.select(development_size=size)

    def test_question_uniqueness_across_and_within_splits(self):
        for train, val in (([self.rows[0]], [self.rows[0]]),
                           (self.rows[1:], [self.rows[0], self.rows[0]])):
            self.refresh(train=train, val=val)
            with self.assertRaisesRegex(ValueError, "unique"):
                NQDataset(self.config)

    def test_invalid_question_answers_mapping_and_provenance(self):
        invalid = [self.changed(question=" "), self.changed(question_id="wrong"),
                   self.changed(answers={"text": ["wrong"], "answer_start": [0]}),
                   self.changed(answers={"text": ["Fleming"], "answer_start": [True]}),
                   self.changed(relevant_passage_id="missing")]
        for row in invalid:
            self.refresh(val=[row])
            with self.assertRaises(ValueError):
                NQDataset(self.config)
        self.refresh()
        meta = json.loads(self.metadata_path.read_text())
        meta["question_sources"] = {}
        self.metadata_path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "provenance"):
            NQDataset(self.config)

    def test_corpus_integrity_and_exact_lookup(self):
        corpus = CorpusStore(self.corpus_path)
        self.assertEqual(len(corpus), 3)
        self.assertEqual(corpus.get_text(self.corpus_rows[0]["passage_id"]), self.texts[0])
        with self.assertRaises(KeyError):
            corpus.get_text("unknown")
        with self.assertRaises(TypeError):
            corpus.text_by_id["p_other"] = "cannot mutate"
        with self.assertRaisesRegex(ValueError, "checksum"):
            CorpusStore(self.corpus_path, "0" * 64)
        for rows in ([], self.corpus_rows + [self.corpus_rows[0]],
                     [{"passage_id": "p_bad", "text": "text"}],
                     [{"passage_id": "p_bad", "text": " "}]):
            self.refresh(corpus=rows)
            with self.assertRaises(ValueError):
                CorpusStore(self.corpus_path)

    def test_bad_json_and_source_checksum_are_explicit(self):
        self.val_path.write_text("not JSON\n")
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            NQDataset(self.config)
        self.refresh()
        meta = json.loads(self.metadata_path.read_text())
        meta["sha256"] = {"val.jsonl": "0" * 64}
        self.metadata_path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "checksum"):
            NQDataset(self.config)

    def test_reject_forged_or_overlapping_selection(self):
        dataset = NQDataset(self.config)
        selected = dataset.select()
        invalid = [QuestionSelection("wrong", selected.development, selected.evaluation, 42),
                   QuestionSelection(selected.experiment_id, selected.development, selected.development, 42),
                   QuestionSelection(selected.experiment_id, ("unknown",), selected.evaluation, 42),
                   QuestionSelection(selected.experiment_id, selected.development, selected.evaluation, 99),
                   QuestionSelection(selected.experiment_id, selected.evaluation, selected.development, 42)]
        for selection in invalid:
            with self.assertRaises(ValueError):
                dataset.input_records(selection, "development")
        with self.assertRaises(ValueError):
            dataset.input_records(selected, "other")

    def test_config_protects_artifacts_and_exposed_holdout(self):
        for value in ("results/cs388/new.json", "cs388/../src/new.json", "/tmp/cs388.json"):
            with self.assertRaises(ValueError):
                artifact_path(value)
        bad = deepcopy(self.config)
        bad["embedding_model"]["local_files_only"] = False
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = deepcopy(self.config)
        bad["dataset"]["question_files"]["train"] = "data/processed/test.jsonl"
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = deepcopy(self.config)
        bad["dataset"]["question_files"]["test"] = "data/processed/test.jsonl"
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = deepcopy(self.config)
        bad["selection"]["pristine_holdout"] = True
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_artifact_symlink_escape_is_rejected(self):
        link = self.directory / "escape"
        link.symlink_to(ROOT / "results", target_is_directory=True)
        with self.assertRaises(ValueError):
            artifact_path(link / "new.json")

    def test_source_reader_and_selection_perform_no_writes(self):
        before = {p: file_sha256(p) for p in self.directory.iterdir()}
        original_open = Path.open

        def read_only(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError(f"Unexpected write: {path}")
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", read_only), patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected mkdir")):
            dataset = NQDataset(self.config)
            selected = dataset.select()
            dataset.input_records(selected, "development")
            dataset.evaluation_records(selected, "evaluation")
            dataset.selection_manifest(selected)
        self.assertEqual(before, {p: file_sha256(p) for p in self.directory.iterdir()})
