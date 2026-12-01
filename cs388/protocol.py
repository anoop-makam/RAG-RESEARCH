"""Freeze the Step 1 seed-42 proposal before any new evaluation outcomes."""

from datetime import datetime, timezone
import json

from cs388.config import ROOT, artifact_path
from cs388.data import file_sha256, canonical_hash
from cs388.prompts import prompt_metadata
from cs388.schemas import SCHEMA_VERSION, write_once, write_jsonl_once

CODE_PATHS = ["cs388/config.py", "cs388/data.py", "cs388/retrieval.py", "cs388/schemas.py",
              "cs388/llm.py", "cs388/prompts.py", "cs388/generation.py", "cs388/claims.py",
              "cs388/protocol.py", "cs388/experiments/run_generation.py", "src/generation.py",
              "src/semantic.py"]


def freeze_protocol(dataset):
    """Idempotent immutable exports; altered settings/code require a new protocol."""
    config = dataset.config
    def reject_secrets(value):
        if isinstance(value, dict):
            if {"api_key", "api_token", "authorization", "password"}.intersection(value):
                raise ValueError("Credentials must not be stored in frozen configuration.")
            for child in value.values():
                reject_secrets(child)
        elif isinstance(value, list):
            for child in value:
                reject_secrets(child)
    reject_secrets(config)
    selection = dataset.select()
    manifest = dataset.selection_manifest(selection)
    manifest.update(status="frozen_selection", selection_policy=(
        f"Seed-{selection.seed} stdlib RNG over sorted source question IDs; {len(selection.development)} CS391 val development "
        f"questions and {len(selection.evaluation)} CS391 train evaluation questions; retain all cases; no outcome-based filtering."))
    settings = config["selection"]
    # Production policy; synthetic fixtures can use smaller explicitly configured pools.
    if settings["development_source_split"] != "val" or settings["evaluation_source_split"] != "train":
        raise ValueError("Step 2 freezes only the declared validation/training source pools.")
    prompts = prompt_metadata()
    for stage, metadata in prompts.items():
        if config["prompt_versions"][stage] != metadata["version"]:
            raise ValueError("Prompt and configuration versions differ.")
    protocol = {"schema_version": SCHEMA_VERSION, "record_type": "frozen_protocol",
                "experiment_id": dataset.experiment_id, "selection": manifest,
                "configuration_sha256": canonical_hash(config), "prompts": prompts,
                "source_sha256": dataset.source_hashes,
                "code_sha256": {p: file_sha256(ROOT / p) for p in CODE_PATHS},
                "exposure": "Historically exposed CS391 questions; not a pristine independent test set.",
                "step2_execution_scope": "development only; no evaluation outcomes",
                "freezing_scope": "selection and initial generation/extraction protocol; future verification stages remain unimplemented"}
    protocol["protocol_id"] = "cs388_protocol_" + canonical_hash(protocol)
    paths = config["artifacts"]
    protocol_path = artifact_path(paths["frozen_protocol"])
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocol["frozen_at_utc"] = old.get("frozen_at_utc")
    else:
        protocol["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    # Check protocol first so incompatible reruns cannot silently update exports.
    write_once(artifact_path(paths["frozen_protocol"]), protocol)
    write_once(artifact_path(paths["frozen_configuration"]), config)
    write_once(artifact_path(paths["frozen_selection"]), manifest)
    write_once(artifact_path(paths["prompt_manifest"]), prompts)
    write_jsonl_once(artifact_path(paths["development_inputs"]), dataset.input_records(selection, "development"))
    write_jsonl_once(artifact_path(paths["evaluation_inputs"]), dataset.input_records(selection, "evaluation"))
    labels = {"development": dataset.evaluation_records(selection, "development"),
              "evaluation": dataset.evaluation_records(selection, "evaluation")}
    write_jsonl_once(artifact_path(paths["evaluation_only_references"]),
                     [dict(r, selection_role=role) for role, rows in labels.items() for r in rows])
    return protocol, selection
