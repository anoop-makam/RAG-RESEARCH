"""Versioned record boundaries and immutable, CS388-only artifact writes."""

import json
from hashlib import sha256

from cs388.config import artifact_path

SCHEMA_VERSION = "cs388-records-v1"
INPUT_FIELDS = {"experiment_id", "cs388_question_id", "question_id", "question"}
FORBIDDEN_FIELDS = {"answers", "reference_answers", "references", "relevant_passage_id",
                    "gold_annotations", "gold_labels", "gold_answer"}


def check_no_labels(value):
    """Check structured label fields; cannot detect arbitrary semantic leakage."""
    if isinstance(value, dict):
        if FORBIDDEN_FIELDS.intersection(value):
            raise ValueError("Reference/gold fields are forbidden in model inputs.")
        for child in value.values():
            check_no_labels(child)
    elif isinstance(value, list):
        for child in value:
            check_no_labels(child)


def model_input(record):
    if not isinstance(record, dict) or set(record) != INPUT_FIELDS:
        raise ValueError("Model input must use the explicit label-free input schema.")
    if any(not isinstance(v, str) or not v.strip() for v in record.values()):
        raise ValueError("Model input fields must be nonempty strings.")
    return dict(record)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def seal_record(record):
    record = {key: value for key, value in record.items() if key != "record_sha256"}
    record["record_sha256"] = sha256(json_text(record).encode("utf-8")).hexdigest()
    return record


def verify_record(record):
    if record.get("record_sha256") != seal_record(record)["record_sha256"]:
        raise ValueError("Stored original record integrity check failed.")
    return record


def write_once(path, value):
    """Never replace frozen originals; identical reruns are safe."""
    path = artifact_path(path)
    content = json_text(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Immutable artifact differs: {path.name}")
        return
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)


def write_jsonl_once(path, records):
    path = artifact_path(path)
    content = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Immutable JSONL differs: {path.name}")
        return
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)
