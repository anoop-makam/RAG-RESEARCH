"""Analyze immutable evaluation snapshots and independent human annotations only."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from cs388.config import ROOT, artifact_path
from cs388.data import canonical_hash, file_sha256
from cs388.evaluation import analyze_records, read_annotations, proportion
from cs388.schemas import verify_record, write_once, write_jsonl_once


def analyze(root, mode="live", snapshot_id=None):
    root = artifact_path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    settings = manifest["configuration"]
    for path in ("cs388/evaluation.py", "cs388/experiments/analyze_evaluation.py"):
        if file_sha256(ROOT / path) != manifest["code_sha256"][path]:
            raise ValueError("Frozen analysis code changed; use a separately declared analysis protocol.")
    if snapshot_id is None:
        snapshot_id = json.loads((root / mode / "latest_snapshot.json").read_text())["snapshot_id"]
    snapshot = artifact_path(root / mode / "snapshots" / snapshot_id)
    records = [verify_record(json.loads(s)) for s in (snapshot / "paired_results.jsonl").read_text().splitlines()]
    if len(records) != 50 or [r["question_id"] for r in records] != manifest["question_ids"]:
        raise ValueError("Analysis requires all 50 frozen questions, including failures.")
    if any(r["mode"] != mode for r in records):
        raise ValueError("Snapshot mode mismatch.")
    claims = read_annotations(snapshot / "claim_review.csv", "claim_id")
    answers = read_annotations(snapshot / "answer_review.csv", "question_id")
    result = analyze_records(records, claims, answers, settings)
    # Retrieval source recovery is an analysis-only label join, never model input.
    frozen = json.loads((ROOT / settings["configuration_source"]).read_text())
    source = {r["question_id"]: r["relevant_passage_id"]
              for path in frozen["dataset"]["question_files"].values()
              for r in map(json.loads, (ROOT / path).read_text().splitlines())}
    hits = [int(source[r["question_id"]] in {p["passage_id"] for p in r["question_retrieval"]["passages"]})
            for r in records if r["mode"] == "live" and r["question_retrieval"]["status"] == "completed"]
    result["secondary_metrics"]["annotated_question_source_hit_at3"] = proportion(hits,
        "Single original annotated source recovery, not claim support or exhaustive relevance recall.")
    hashes = {name: file_sha256(snapshot / name) for name in ("paired_results.jsonl", "claim_review.csv", "answer_review.csv")}
    analysis_id = "analysis_" + canonical_hash({"input_sha256": hashes, "code": manifest["code_sha256"]["cs388/evaluation.py"],
                                              "analysis_code": file_sha256(Path(__file__))})
    output = snapshot / "analysis" / analysis_id
    write_once(output / "metrics.json", result)
    write_once(output / "analysis_manifest.json", {"snapshot": snapshot_id, "mode": mode, "input_sha256": hashes,
                "configuration_version": settings["version"], "human_annotations_are_independent": True})
    csv_rows = []
    for name, metric in result["primary_metrics"].items():
        if isinstance(metric, dict) and ("value" in metric or "estimate" in metric):
            csv_rows.append({"metric": name, "value": metric.get("value", metric.get("estimate")),
                             "denominator": metric.get("denominator", metric.get("paired_questions")),
                             "ci_95": json.dumps(metric.get("ci_95")), "note": metric.get("note", "")})
    stream = StringIO(newline=""); writer = csv.DictWriter(stream, fieldnames=["metric", "value", "denominator", "ci_95", "note"])
    writer.writeheader(); writer.writerows(csv_rows)
    output.mkdir(parents=True, exist_ok=True)
    table = output / "metrics.csv"
    if table.exists() and table.read_text() != stream.getvalue().replace("\r\n", "\n"):
        raise ValueError("Immutable analysis table differs.")
    if not table.exists():
        with table.open("x", encoding="utf-8", newline="") as handle:
            handle.write(stream.getvalue())
    write_jsonl_once(output / "per_question_paired_deltas.jsonl", result["per_question_deltas"])
    patterns = [{"question_id": r["question_id"], "question": r["question"],
                 "original_text": r["original_text"], "revised_text": r["revised_text"],
                 "interpretation": "Potential evidence-coverage-driven qualification, not proof of factual falsity or an adjudicated false correction."}
                for r in records if r["revision_status"] == "revised" and any(
                    t["action"] == "qualify" for t in r["revision"].get("claim_trace", []))]
    write_jsonl_once(output / "potential_overcorrections.jsonl", patterns)
    failures = [{"question_id": r["question_id"], "generation_status": r["generation_status"],
                 "raw_extraction_status": r["raw_extraction_status"], "effective_extraction_status": r["extraction"]["status"],
                 "revision_status": r["revision_status"]} for r in records
                if r["generation_status"] not in {"completed", "dry_run"} or r["extraction"]["status"] == "error"]
    write_jsonl_once(output / "failures.jsonl", failures)
    lines = ["# Frozen CS388 evaluation analysis", "", f"Mode: {mode}; questions retained: 50.", "",
             "Blank independent annotations produce unavailable metrics, not zero accuracy.", "",
             "| Metric | Value | Independent denominator |", "|---|---:|---:|"]
    for row in csv_rows:
        value = "Unavailable" if row["value"] is None else f"{row['value']:.4f}"
        lines.append(f"| {row['metric']} | {value} | {row['denominator']} |")
    lines += ["", "Warnings:", ""] + ["- " + w for w in result["warnings"]]
    lines += ["", "Development telescope findings are stored separately and excluded from these measurements.",
              "No verifier prediction is used as its own gold label; no significance claim or factuality improvement is assumed."]
    report = output / "analysis.md"; text = "\n".join(lines) + "\n"
    if report.exists() and report.read_text() != text:
        raise ValueError("Immutable analysis report differs.")
    if not report.exists(): report.write_text(text)
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--mode", choices=["live", "dry_run"], default="live")
    parser.add_argument("--snapshot-id")
    args = parser.parse_args()
    if args.run_root is None:
        pin = json.loads((ROOT / "cs388/step5_v1/frozen_manifest.json").read_text())
        root = ROOT / pin["configuration"]["output_root"] / pin["run_id"]
    else:
        root = args.run_root
    try:
        result, output = analyze(root, args.mode, args.snapshot_id)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Analysis unavailable ({type(exc).__name__}); check mode, snapshot and independent annotations.\n")
    print(json.dumps({"output": str(output), "annotation_coverage": result["annotation_coverage"],
                      "warnings": result["warnings"]}, indent=2))


if __name__ == "__main__": main()
