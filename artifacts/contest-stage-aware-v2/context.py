"""Appended to the v1 model_decisions module inside the image."""

import hashlib
from pathlib import Path

_recorded_request = request_decision


def request_decision(rnd, context, plans, diagnostics_path):
    task = context["dataset"]
    folder = diagnostics_path.parent
    start_file = folder / f"stage-starts-{task}.json"
    history_file = folder / f"history-{task}.json"
    starts = json.loads(start_file.read_bytes()) if start_file.exists() else {}
    records = json.loads(history_file.read_bytes()) if history_file.exists() else []
    history = [completed_stage(r, starts.get(str(r["round"]), {})) for r in records]
    projection = Path(rnd.data.validation_path)
    with projection.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    baseline = context["parent_validation"]
    evidence = stage_evidence(task, rnd.parent.artifact_id, baseline, history, checksum, plans)
    compact = dict(context, previous_experiments=evidence["recent_outcomes"], stage_evidence=evidence,
                   host_history=[{"id": h["id"]} for h in context["host_history"] if "id" in h],
                   decision_instruction="Use the measured change and recent failed routes. Choose one allowed "
                   "experiment or retain the parent. In reason, cite a current observation and why the action fits. "
                   "A changed validation projection can change scores even for identical weights.")
    result = _recorded_request(rnd, compact, plans, diagnostics_path)
    starts[str(context["round"])] = {"metrics": baseline, "projection": checksum, "parent_id": rnd.parent.artifact_id}
    start_file.write_text(json.dumps(starts, allow_nan=False), encoding="utf-8")
    return result
