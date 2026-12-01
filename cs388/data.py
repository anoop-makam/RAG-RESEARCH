"""Read-only NQ bridge with label-free pipeline inputs and separate references.

Future dataset adapters should expose the same input/evaluation record boundary;
the later verification pipeline need not depend on Natural Questions offsets.
"""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from types import MappingProxyType

from src.bm25 import read_jsonl
from src.dataset import normalize_question, prepare_answers, stable_id

from cs388.config import load_config, source_path, validate_config


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False).encode("utf-8")).hexdigest()


class CorpusStore:
    """Validated immutable ID-to-exact-text view; never creates an index or writes."""

    def __init__(self, path, expected_sha256=None):
        self.path = Path(path).resolve()
        self.sha256 = file_sha256(self.path)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError("Source corpus checksum differs from configured corpus.")
        passages = {}
        seen_text = set()
        for row in read_jsonl(self.path):
            pid, text = row.get("passage_id"), row.get("text")
            if not isinstance(pid, str) or not pid.strip() or pid in passages:
                raise ValueError("Corpus passage IDs must be nonempty and unique.")
            if not isinstance(text, str) or not text.strip() or text in seen_text:
                raise ValueError("Corpus text must be nonempty and exactly deduplicated.")
            if pid != stable_id("p", text):
                raise ValueError("Source passage ID does not match its exact text hash.")
            passages[pid] = text
            seen_text.add(text)
        if not passages:
            raise ValueError("Corpus is empty.")
        self.text_by_id = MappingProxyType(passages)
        self.passage_ids = tuple(passages)

    def get_text(self, passage_id):
        try:
            return self.text_by_id[passage_id]
        except KeyError as exc:
            raise KeyError(f"Unknown corpus passage ID: {passage_id}") from exc

    def __len__(self):
        return len(self.text_by_id)


@dataclass(frozen=True)
class QuestionSelection:
    """Proposed, reproducible question selection, not a frozen experimental run."""

    experiment_id: str
    development: tuple
    evaluation: tuple
    seed: int


class NQDataset:
    """Dataset-specific validation; no answers or source labels in input_records."""

    def __init__(self, config=None):
        self.config = load_config() if config is None else validate_config(config)
        dataset = self.config["dataset"]
        if dataset["adapter"] != "processed_natural_questions":
            raise ValueError("This reader supports processed_natural_questions only.")
        self.corpus = CorpusStore(source_path(dataset["corpus_path"]), dataset["corpus_sha256"])
        meta_path = source_path(dataset["metadata_path"])
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("dataset") != dataset["identifier"] or metadata.get("revision") != dataset["revision"]:
            raise ValueError("Dataset identifier/revision differs from source metadata.")
        expected_corpus = metadata.get("sha256", {}).get("corpus.jsonl")
        if expected_corpus is not None and expected_corpus != self.corpus.sha256:
            raise ValueError("Source metadata corpus checksum mismatch.")
        self.source_hashes = {"corpus": self.corpus.sha256, "metadata": file_sha256(meta_path)}
        self._records, self._splits, self._origins = {}, {}, {}
        seen_questions = set()
        for split, filename in sorted(dataset["question_files"].items()):
            path = source_path(filename)
            rows = read_jsonl(path)
            if not rows:
                raise ValueError(f"Empty question split: {split}")
            self.source_hashes[split] = file_sha256(path)
            expected = metadata.get("sha256", {}).get(path.name)
            if expected is not None and expected != self.source_hashes[split]:
                raise ValueError(f"Source question checksum mismatch: {split}")
            self._splits[split] = []
            for row in rows:
                qid, question = row.get("question_id"), row.get("question")
                if not isinstance(question, str) or not normalize_question(question):
                    raise ValueError("Question text must be nonempty and contain words.")
                normalized = normalize_question(question)
                if qid != stable_id("q", normalized) or qid in self._records or normalized in seen_questions:
                    raise ValueError("Question IDs/text must be stable and unique across source splits.")
                pid = row.get("relevant_passage_id")
                if not isinstance(pid, str) or pid not in self.corpus.text_by_id:
                    raise ValueError("Question references a passage missing from the corpus.")
                answers = prepare_answers(row.get("answers"), self.corpus.get_text(pid))
                if answers is None:
                    raise ValueError(f"Invalid reference answer annotations: {qid}")
                origin = metadata.get("question_sources", {}).get(qid)
                if (not isinstance(origin, dict) or origin.get("relevant_passage_id") != pid
                        or not isinstance(origin.get("split"), str)
                        or type(origin.get("row_index")) is not int or origin["row_index"] < 0):
                    raise ValueError(f"Missing/invalid original dataset provenance: {qid}")
                self._records[qid] = {"question_id": qid, "question": question,
                                      "answers": answers, "relevant_passage_id": pid}
                self._origins[qid] = deepcopy(origin)
                self._splits[split].append(qid)
                seen_questions.add(normalized)
        self.experiment_id = stable_id("cs388_exp", canonical_hash({
            "config": self.config, "source_sha256": self.source_hashes,
        }))

    def select(self, development_size=None, evaluation_size=None):
        """Sample from sorted IDs, excluding development IDs from evaluation.

        This method only returns a proposal in memory. It does not approve/freeze
        a holdout, save files, or inspect answer-generation outcomes.
        """
        settings = self.config["selection"]
        sizes = (settings["pilot_size"] if development_size is None else development_size,
                 settings["evaluation_target"] if evaluation_size is None else evaluation_size)
        rng = random.Random(self.config["random_seed"])
        chosen = []
        for role, size in zip(("development", "evaluation"), sizes):
            if type(size) is not int or size < 1:
                raise ValueError("Selection sizes must be positive integers.")
            used_ids = {qid for ids in chosen for qid in ids}
            pool = sorted(set(self._splits[settings[f"{role}_source_split"]]) - used_ids)
            if size > len(pool):
                raise ValueError(f"Need {size} {role} questions; only {len(pool)} available.")
            chosen.append(tuple(rng.sample(pool, size)))
        return QuestionSelection(self.experiment_id, chosen[0], chosen[1], self.config["random_seed"])

    def _ids(self, selection, role):
        if (role not in ("development", "evaluation") or selection.experiment_id != self.experiment_id
                or selection.seed != self.config["random_seed"]):
            raise ValueError("Unknown selection role or incompatible experiment identity.")
        all_ids = selection.development + selection.evaluation
        if len(set(all_ids)) != len(all_ids) or any(qid not in self._records for qid in all_ids):
            raise ValueError("Selection contains duplicate or unknown question IDs.")
        for selected_role in ("development", "evaluation"):
            allowed = self._splits[self.config["selection"][f"{selected_role}_source_split"]]
            if any(qid not in allowed for qid in getattr(selection, selected_role)):
                raise ValueError("Selection question is outside its declared source pool.")
        return getattr(selection, role)

    def input_records(self, selection, role):
        """Allowlisted model inputs: intentionally omit all reference/source labels."""
        return [{"experiment_id": self.experiment_id,
                 "cs388_question_id": stable_id("cs388_q", self.config["project_id"] + ":" + qid),
                 "question_id": qid, "question": self._records[qid]["question"]}
                for qid in self._ids(selection, role)]

    def evaluation_records(self, selection, role):
        """Evaluation-only labels and provenance, never pass these to a model."""
        records = []
        for item in self.input_records(selection, role):
            qid = item["question_id"]
            records.append({**item, "answers": deepcopy(self._records[qid]["answers"]),
                            "relevant_passage_id": self._records[qid]["relevant_passage_id"],
                            "provenance": {
                                "dataset": self.config["dataset"]["identifier"],
                                "revision": self.config["dataset"]["revision"],
                                "source": deepcopy(self._origins[qid]),
                                "source_sha256": dict(self.source_hashes),
                                "previous_cs391_exposure": True,
                            }})
        return records

    def selection_manifest(self, selection):
        for role in ("development", "evaluation"):
            self._ids(selection, role)
        return {"schema_version": 1, "experiment_id": self.experiment_id,
                "status": "proposed_not_frozen", "pristine_holdout": False,
                "random_seed": selection.seed, "source_sha256": dict(self.source_hashes),
                "development_question_ids": list(selection.development),
                "evaluation_question_ids": list(selection.evaluation),
                "selection_settings": deepcopy(self.config["selection"])}
