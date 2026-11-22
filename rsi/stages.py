"""Compact public evidence available before the next contest model request."""

import math


def stage_evidence(task, parent_id, metrics, history, projection=None, options=None):
    primary = "macro_f1" if task == "A" else "rmse"
    direction = 1 if task == "A" else -1
    latest = history[-1] if history else None
    same = bool(latest and parent_id and latest["selected_id"] == parent_id)
    same_path = []
    for row in reversed(history):
        if not parent_id or row["selected_id"] != parent_id:
            break
        same_path.append(row)
    previous = latest.get("selected_metrics", {}) if same else {}
    value = metrics.get(primary)
    previous_value = previous.get(primary)
    values = [r["selected_metrics"][primary] for r in same_path if primary in r["selected_metrics"]]
    gain = None
    loss_from_best = None
    if value is not None:
        if previous_value is not None:
            gain = direction * (value - previous_value)
        if values:
            loss_from_best = max(0.0, max(direction * (v - value) for v in values))
    if any(x is not None and not math.isfinite(x) for x in (gain, loss_from_best)):
        raise ValueError("Non-finite public validation metric")
    evidence = {
        "primary": primary,
        "parent_validation": metrics,
        "same_as_last_selection": same,
        "signed_improvement_since_last_selection": gain,
        "loss_from_best_on_same_artifact": loss_from_best,
        "same_public_projection": (
            projection == latest["projection"] if same and projection and latest.get("projection") else None
        ),
        "recent_outcomes": [{k: r[k] for k in ("round", "family", "outcome")} for r in history[-4:]],
    }
    # Dashboard values can be rounded. Preserve raw deltas and flag a persistent
    # drawdown only after it exceeds a millipoint in the task's native metric.
    if loss_from_best is not None and loss_from_best > 0.001:
        evidence["review"] = (
            "verify_repeat_measurement"
            if evidence["same_public_projection"] is True
            else "reassess_retained_parent_on_current_projection"
        )
    if options is not None:
        attempted = {
            r["family"] for r in history if r.get("parent_id") == parent_id and r["outcome"] != "held"
        }
        evidence["untried_training_routes_on_parent"] = sorted(set(options) - attempted)
    return evidence


def completed_stage(record, start):
    trained = record.get("training")
    outcome = "held" if not trained else "promoted" if trained["best_epoch"] else "rejected"
    return {
        "round": record["round"],
        "family": record["family"],
        "outcome": outcome,
        "selected_id": record["selected_artifact_id"],
        "parent_id": start.get("parent_id"),
        "selected_metrics": (trained["selected"] if trained else start.get("metrics", {})),
        "projection": start.get("projection"),
    }


def replay_stages(rows):
    """Project each recorded public round before making its outcome available."""
    histories = {}
    timeline = []
    for row in rows:
        task = row["task"]
        history = histories.setdefault(task, [])
        if row["round"] != len(history) + 1:
            raise ValueError("Replay needs consecutive rounds per task")
        evidence = stage_evidence(
            task, row["parent_id"], row["parent_metrics"], history, row.get("projection")
        )
        timeline.append(
            {
                "task": task,
                "round": row["round"],
                "before_decision": evidence,
                "observed_action": row["family"],
                "observed_outcome": row["outcome"],
            }
        )
        history.append(row)
    return timeline
