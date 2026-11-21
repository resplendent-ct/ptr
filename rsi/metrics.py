"""Public validation diagnostics and paired promotion at fixed seed endpoints."""

import math
from statistics import mean

import numpy as np


def validation_metrics(task, model, data, metadata):
    pred = model.predict(data["x"])
    target = data["y"]
    if task == "A":
        labels = model.meta["classes"]
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(cm, (target, pred.argmax(1)), 1)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(len(labels)), where=denom > 0)
        return {
            "macro_f1": float(f1.mean()),
            "accuracy": float(cm.trace() / len(target)),
            "labels": labels,
            "confusion": cm.tolist(),
        }
    err = pred - target

    def errors(e):
        return {"rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.abs(e).mean())}

    result = errors(err)
    groups = {}
    for i, row in enumerate(metadata):
        if task == "B" and isinstance(row.get("bearing"), str) and row["bearing"]:
            key = row["bearing"]
        elif task == "C" and isinstance(row.get("source_subset"), str) and type(row.get("unit")) is int:
            key = f"{row['source_subset']}/{row['unit']}"
        else:
            groups.clear()
            break
        groups.setdefault(key, []).append(i)
    result["devices"] = {key: errors(err[indices]) for key, indices in groups.items()}
    if task == "C":
        result.update(
            nasa=float(np.expm1(np.where(err < 0, -err / 13, err / 10)).sum()),
            overestimate_p95=float(np.quantile(np.maximum(err, 0), 0.95)),
        )
    return result


def brief(metrics):
    result = {k: v for k, v in metrics.items() if k != "devices"}
    if metrics.get("devices"):
        name, worst = max(metrics["devices"].items(), key=lambda item: item[1]["rmse"])
        result["worst_device"] = {"name": name, **worst}
    return result


def paired_diagnostics(base, branch):
    """Pair by seed first, then summarize changes over the same public examples."""
    pairs = list(zip(branch, base, strict=True))
    changes = {}
    for name in ("accuracy", "mae", "nasa", "overestimate_p95"):
        if name in base[0]:
            changes[name] = mean(m[name] - b[name] for m, b in pairs)
    if base[0].get("devices"):
        devices = {
            k: mean(m["devices"][k]["rmse"] - b["devices"][k]["rmse"] for m, b in pairs)
            for k in base[0]["devices"]
        }
        changes["largest_device_rmse_deltas"] = dict(sorted(devices.items(), key=lambda p: -p[1])[:3])
    if "labels" in base[0]:
        deltas = {}
        for i, label in enumerate(base[0]["labels"]):
            support = sum(base[0]["confusion"][i])
            if support:
                deltas[label] = mean(
                    (m["confusion"][i][i] - b["confusion"][i][i]) / support for m, b in pairs
                )
        changes["recall_delta"] = deltas
    return changes


def guarded_choice(config, baseline, revealed):
    synthetic = config["backend"] == "mock"
    up = synthetic or config["task"] == "A"
    primary = "score" if synthetic else "macro_f1" if up else "rmse"
    secondary = None if synthetic else "accuracy" if up else "mae"
    margin = 1e-8 if up else 0.001
    direction = 1 if up else -1
    eligible = {}
    checks = {}
    for branch in ("A", "B"):
        pairs = list(zip(revealed[branch]["metrics"], baseline, strict=True))
        gains = [direction * (m[primary] - base[primary]) for m, base in pairs]
        guard = [direction * (m[secondary] - base[secondary]) if secondary else 0 for m, base in pairs]
        passes = [g > margin and s >= -1e-12 for g, s in zip(gains, guard, strict=True)]
        ok = (
            passes[0]
            and sum(passes) >= math.ceil(len(pairs) * 2 / 3)
            and mean(gains) > margin
            and mean(guard) >= -1e-12
        )
        checks[branch] = {
            "primary_gain": mean(gains),
            "secondary_gain": mean(guard),
            "paired_pass": passes,
            "eligible": ok,
        }
        if ok:
            eligible[branch] = (mean(gains), mean(guard))
    return {"selected": max(eligible, key=eligible.get) if eligible else "baseline", "checks": checks}
