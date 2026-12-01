"""Synthetic NQ fixtures and known unit vectors; all files stay under cs388."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cs388.config import WORKSPACE, load_config
from cs388.data import file_sha256
from src.dataset import normalize_question, stable_id


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = {
            "Fleming discovered penicillin.": [1., 0., 0.],
            "Curie studied radioactivity.": [0., 1., 0.],
            "Einstein developed relativity.": [0., 0., 1.],
            "Penicillin was discovered by Fleming.": [.8, .6, 0.],
        }
        return np.array([vectors[text] for text in texts], dtype=np.float32)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class OfflineFixture(unittest.TestCase):
    def setUp(self):
        # Fail immediately on accidental network use, including paid APIs.
        for target in ("socket.create_connection", "socket.socket.connect"):
            blocker = patch(target, side_effect=AssertionError("Network forbidden in offline tests"))
            blocker.start()
            self.addCleanup(blocker.stop)
        temp_root = WORKSPACE / "results" / "test_tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.config = load_config()
        self.config["selection"].update(pilot_size=1, evaluation_target=1)
        self.texts = ["Fleming discovered penicillin.", "Curie studied radioactivity.",
                      "Einstein developed relativity."]
        # Deliberately preserve a non-ID-sorted corpus order.
        self.corpus_rows = [{"passage_id": stable_id("p", text), "text": text} for text in self.texts]
        self.corpus_path = self.directory / "corpus.jsonl"
        self.rows = []
        for question, answer, index in (("Who discovered penicillin?", "Fleming", 0),
                                         ("Who studied radioactivity?", "Curie", 1),
                                         ("Who developed relativity?", "Einstein", 2)):
            self.rows.append({"question_id": stable_id("q", normalize_question(question)),
                              "question": question,
                              "answers": {"text": [answer], "answer_start": [self.texts[index].index(answer)]},
                              "relevant_passage_id": self.corpus_rows[index]["passage_id"]})
        self.train_path, self.val_path = self.directory / "train.jsonl", self.directory / "val.jsonl"
        self.metadata_path = self.directory / "metadata.json"
        self.refresh()

    def refresh(self, train=None, val=None, corpus=None):
        write_rows(self.corpus_path, self.corpus_rows if corpus is None else corpus)
        write_rows(self.train_path, self.rows[1:] if train is None else train)
        write_rows(self.val_path, self.rows[:1] if val is None else val)
        dataset = self.config["dataset"]
        dataset.update(corpus_path=str(self.corpus_path), corpus_sha256=file_sha256(self.corpus_path),
                       metadata_path=str(self.metadata_path),
                       question_files={"train": str(self.train_path), "val": str(self.val_path)})
        origins = {r["question_id"]: {"split": "synthetic", "row_index": n,
                                    "relevant_passage_id": r["relevant_passage_id"]}
                   for n, r in enumerate(self.rows)}
        self.metadata_path.write_text(json.dumps({"dataset": dataset["identifier"],
                                                 "revision": dataset["revision"],
                                                 "question_sources": origins}), encoding="utf-8")

    def changed(self, row_index=0, **changes):
        row = deepcopy(self.rows[row_index])
        row.update(changes)
        return row
