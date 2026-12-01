"""Read and validate the isolated, proposed Step 1 configuration without writes."""

from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "cs388"
CONFIG_PATH = WORKSPACE / "config.json"


def source_path(value):
    """Resolve a read-only source path; relative paths are repository-relative."""
    return (ROOT / Path(value)).resolve()


def artifact_path(value):
    """Reject artifact destinations outside cs388, including symlink escapes."""
    path = source_path(value)
    if not path.is_relative_to(WORKSPACE) or path == WORKSPACE:
        raise ValueError(f"CS388 artifact path must be inside {WORKSPACE}: {value}")
    return path


def load_config(path=CONFIG_PATH):
    """Validate settings only; do not freeze selections or create artifacts."""
    with Path(path).open(encoding="utf-8") as handle:
        return validate_config(json.load(handle))


def validate_config(config):
    config = deepcopy(config)
    if config.get("schema_version") != 1 or not config.get("project_id"):
        raise ValueError("Unsupported configuration schema or missing project ID.")
    if type(config.get("random_seed")) is not int:
        raise ValueError("random_seed must be an integer.")
    if config["retrieval"]["method"] != "semantic" or config["retrieval"]["reranker_enabled"]:
        raise ValueError("Step 1 supports semantic retrieval only, without reranking.")
    k = config["retrieval"]["top_k"]
    if type(k) is not int or k < 1:
        raise ValueError("top_k must be a positive integer.")
    if config["embedding_model"]["local_files_only"] is not True:
        raise ValueError("Step 1 requires local_files_only=True.")
    if not config["embedding_model"]["revision"] or not config["embedding_model"]["identifier"]:
        raise ValueError("Embedding model identifier and pinned revision are required.")
    dataset = config["dataset"]
    if dataset["source_read_only"] is not True or dataset["cs391_test_reuse_allowed"] is not False:
        raise ValueError("Step 1 sources are read-only and exclude CS391 test questions.")
    if ("test" in dataset["question_files"] or any(
            source_path(value) == ROOT / "data/processed/test.jsonl"
            for value in dataset["question_files"].values())):
        raise ValueError("CS391 test questions are excluded from this foundation.")
    selection = config["selection"]
    for role in ("development", "evaluation"):
        if selection[f"{role}_source_split"] not in dataset["question_files"]:
            raise ValueError(f"Unknown {role} source split.")
    for name in ("pilot_size", "evaluation_target"):
        if type(selection[name]) is not int or selection[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if selection["pristine_holdout"] is not False:
        raise ValueError("Previously used CS391 pools must not be declared pristine.")
    if not config.get("artifacts"):
        raise ValueError("Explicit CS388 artifact paths are required.")
    for value in config["artifacts"].values():
        artifact_path(value)
    if config["evaluation"]["reference_answers_allowed_in_model_inputs"] is not False:
        raise ValueError("Reference answers must remain evaluation-only.")
    return config
