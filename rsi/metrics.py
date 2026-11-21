"""Public validation diagnostics and paired promotion at fixed seed endpoints."""

import copy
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
    if task == "B":
        if groups:
            for key, indices in groups.items():
                result["devices"][key]["rows"] = len(indices)
            result["equal_device_rmse"] = math.sqrt(mean(d["rmse"] ** 2 for d in result["devices"].values()))
        head = model.meta.get("source_polynomial")
        if head:
            # An intervention on the trained endpoint. All trained arrays and other heads are identical.
            off = copy.copy(model)
            off.meta = model.meta | {"source_polynomial": head | {"strength": 0.0}}
            off_err = off.predict(data["x"]) - target
            result["polynomial_ablation"] = {
                "strength": head["strength"],
                "off": errors(off_err),
                "off_devices": {key: errors(off_err[indices]) for key, indices in groups.items()},
            }
    if task == "C":
        if groups:
            fleets = {}
            for i, row in enumerate(metadata):
                fleets.setdefault(row["source_subset"], []).append(i)
            result["subsets"] = {
                name: {"rows": len(indices), **errors(err[indices])} for name, indices in fleets.items()
            }
        result.update(
            nasa=float(np.expm1(np.where(err < 0, -err / 13, err / 10)).sum()),
            overestimate_p95=float(np.quantile(np.maximum(err, 0), 0.95)),
        )
    return result


def brief(metrics):
    result = {k: v for k, v in metrics.items() if k not in ("devices", "polynomial_ablation")}
    if "polynomial_ablation" in metrics:
        ablation = metrics["polynomial_ablation"]
        result["polynomial_head"] = {"strength": ablation["strength"], "off": ablation["off"]}
    if metrics.get("devices"):
        name, worst = max(metrics["devices"].items(), key=lambda item: item[1]["rmse"])
        result["worst_device"] = {"name": name, **worst}
    return result


def paired_diagnostics(base, branch):
    """Pair by seed first, then summarize changes over the same public examples."""
    pairs = list(zip(branch, base, strict=True))
    changes = {}
    for name in ("accuracy", "mae", "nasa", "overestimate_p95", "equal_device_rmse"):
        if name in base[0] and all(name in m for m in branch):
            changes[name] = mean(m[name] - b[name] for m, b in pairs)
    if all("polynomial_ablation" in m for m in branch):
        changes["polynomial_off_minus_on"] = {
            k: mean(m["polynomial_ablation"]["off"][k] - m[k] for m in branch) for k in ("rmse", "mae")
        }
    if base[0].get("devices"):
        devices = {
            k: mean(m["devices"][k]["rmse"] - b["devices"][k]["rmse"] for m, b in pairs)
            for k in base[0]["devices"]
        }
        changes["largest_device_rmse_deltas"] = dict(sorted(devices.items(), key=lambda p: -p[1])[:3])
    if base[0].get("subsets") and all("subsets" in m for m in branch):
        changes["subset_rmse_delta"] = {
            k: mean(m["subsets"][k]["rmse"] - b["subsets"][k]["rmse"] for m, b in pairs)
            for k in base[0]["subsets"]
        }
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


def paired_bearing_effects(branch_a, branch_b):
    """Explain the A/B difference on matched devices after both endpoints are revealed."""
    pairs = list(zip(branch_a, branch_b, strict=True))
    devices = pairs[0][0].get("devices", {}) if pairs else {}
    if not devices or any("rows" not in d for d in devices.values()):
        return {}
    counts = {name: d["rows"] for name, d in devices.items()}
    for a, b in pairs:
        for endpoint in (a, b):
            if {k: d.get("rows") for k, d in endpoint.get("devices", {}).items()} != counts:
                return {}  # Legacy or incomplete diagnostics cannot establish a matched projection.
    total = sum(counts.values())
    effects = {}
    for name, rows in counts.items():
        rmse_pairs = [(a["devices"][name]["rmse"], b["devices"][name]["rmse"]) for a, b in pairs]
        effects[name] = {
            "rows": rows,
            "row_share": rows / total,
            "rmse_A_minus_B": mean(x - y for x, y in rmse_pairs),
            "pooled_mse_A_minus_B_contribution": rows / total * mean(x * x - y * y for x, y in rmse_pairs),
        }
    return {
        "devices": effects,
        "devices_favoring_A": sum(d["rmse_A_minus_B"] < 0 for d in effects.values()),
        "devices_favoring_B": sum(d["rmse_A_minus_B"] > 0 for d in effects.values()),
    }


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
