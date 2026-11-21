"""Verify a revealed A/C pair, its standalone SDK predictor and its subgroup results."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rsi.config import ROOT
from rsi.metrics import validation_metrics
from rsi.storage import Journal, atomic, digest, encoded, file_hash, read


def require(value, message):
    if not value:
        raise ValueError(message)


def projection(path, model, app):
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    data = app.rows_data(rows, model)
    return data["x"], data["y"], [r["meta"] for r in rows], [r["inputs"] for r in rows[:3]]


def evaluate(task, model, projection, backbone=False):
    x, y, meta, _ = projection
    pred = (model.predict_backbone if backbone else model.predict)(x)
    group_key = "source_batch" if task == "A" else "source_subset"
    groups = np.array([str(row[group_key]) for row in meta])

    def score(idx):
        frozen = SimpleNamespace(predict=lambda _: pred[idx], meta=model.meta)
        metric = validation_metrics(task, frozen, {"x": None, "y": y[idx]}, [meta[i] for i in idx])
        return metric

    pooled = score(np.arange(len(meta)))
    device_errors = {k: v["rmse"] for k, v in pooled.pop("devices", {}).items()}
    by_group = {}
    for name in sorted(set(groups)):
        indices = np.flatnonzero(groups == name)
        values = score(indices)
        by_group[name] = {
            "rows": len(indices),
            **{k: v for k, v in values.items() if k not in ("devices", "labels")},
        }
    return {
        "pooled": pooled,
        "groups": by_group,
        "prediction_sha256": digest(pred.astype("<f8").tobytes()),
    }, device_errors


def sdk_check(app, task, state, inputs, model):
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp) / "artifact"
        descriptor = app.package_candidate(task, state, dest)
        rows = [inputs[i] for i in (2, 0, 1, 2)]
        encoded_rows = "".join(json.dumps({"task": model.meta["task"], "inputs": x}) + "\n" for x in rows)
        env = dict(
            os.environ,
            PYTHONPATH="",
            CONTEST_ARTIFACT_PATH=str(dest / "checkpoint.npz"),
            CONTEST_SUBMISSION="contest_submission",
            CONTEST_DATASET_KEY=task,
            CONTEST_TASK=model.meta["task"],
        )
        process = subprocess.run(
            [sys.executable, str(dest / "harness.py"), "predict"],
            cwd=dest,
            env=env,
            input=encoded_rows,
            text=True,
            capture_output=True,
            timeout=60,
            check=True,
        )
        actual = [json.loads(line)["outputs"] for line in process.stdout.splitlines()]
        for row, response in zip(rows, actual, strict=True):
            value = model.predict(np.asarray([app.flatten(row)[1]]))[0]
            if task == "A":
                require([r["label"] for r in response] == model.meta["classes"], "SDK class order")
                response = [r["score"] for r in response]
            else:
                response = response["value"]
            np.testing.assert_allclose(response, value, atol=1e-9, rtol=1e-10)
        return len(descriptor["code_paths"])


def verify(root, task, temporal, stage, replication):
    events = Journal(root).events

    def event(kind, label=None):
        records = [e["payload"] for e in events if e["event"] == kind and e["branch"] == label]
        require(len(records) == 1, f"Expected one {kind} event for {label}")
        return records[0]

    require(event("experiment_ended")["reason"] == "max_rounds", "Incomplete experiment")
    protocol = read(Path(__file__).with_name("protocol.json"))
    node = read(root / "nodes/N1/node.json")
    seeds = read(Path(__file__).with_name("replication.json"))["seeds"] if replication else protocol["seeds"]
    require(node["seeds"] == seeds, "Unexpected seeds")
    routes = protocol["controls"][task]
    parent_hash = read(ROOT / f"research/rsi-stage-search/official-{task.lower()}.json")["checkpoint_sha256"]
    if stage == "followup":
        recipe = read(Path(__file__).with_name("followup.json"))[task]
        routes = [recipe["control"], recipe["candidate"]]
        parent_hash = recipe.get("parent_sha256", parent_hash)
    if stage == "pair":
        require(task == "A", "The pair-scope experiment is A only")
        recipe = read(Path(__file__).with_name("pair-scope.json"))
        routes = [recipe["control"], recipe["candidate"]]
    require(
        all(node["files"][f"{s}.npz"] == parent_hash for s in node["seeds"]), "Unexpected initial checkpoint"
    )
    runtime = root / "inputs/runtime"
    sys.path[:0] = [str(runtime), str(runtime / "official-sdk")]
    import contest_submission as app

    parent = app.backend(task).load(root / f"nodes/N1/state/{seeds[0]}.npz")
    data = {"official": projection(root / "inputs/validation.jsonl", parent, app)}
    hashes = {k: node["data"][k] for k in ("train.jsonl", "validation.jsonl")}
    if task == "A":
        expected = read(ROOT / "output/A_batch_audit_20261121/local-validation/data-verification.json")
        require(file_hash(temporal) == expected["validation_sha256"], "Temporal projection digest")
        hashes["temporal"] = file_hash(temporal)
        data["temporal"] = projection(temporal, parent, app)
    previous = {name: evaluate(task, parent, p)[0] for name, p in data.items()}
    result = {
        "task": task,
        "inputs": hashes,
        "parent_sha256": parent_hash,
        "code": node["environment"],
        "seeds": node["seeds"],
        "stage": stage,
        "selected_on_official": event("next_node_chosen")["selected"],
        "parent": previous,
        "arms": {},
    }
    reveal = event("score_revealed")
    device_errors = {}
    shared = {}
    heads = {}
    for label, route in zip(("B", "A"), routes, strict=True):
        start = event("train_started", label)
        finished = event("train_finished", label)
        require(
            start["parameters"] == {"route": route, "learning_rate": 0.0001}
            and start["seeds"] == node["seeds"]
            and start["parent_sha256"] == digest(encoded(node["files"])),
            "Unexpected branch or parent",
        )
        sealed = reveal[label]
        commitment = event("score_sealed", label)["commitment"]
        require(
            digest(encoded({k: sealed[k] for k in ("scores", "metrics")}) + bytes.fromhex(sealed["nonce"]))
            == commitment,
            "Invalid commitment",
        )
        records = []
        for i, seed in enumerate(node["seeds"]):
            filename = f"{seed}.npz"
            state = root / f"branches/1-{label}" / filename
            require(file_hash(state) == finished["files"][filename], "Checkpoint digest")
            model = app.backend(task).load(state)
            steps = model.meta["steps"] - parent.meta["steps"]
            require(finished["steps"][i] == steps == (16 if task == "A" else 884), "Unmatched update budget")
            tensors = {
                f"{group}/{key}": digest(a.tobytes())
                for group in ("params", "first", "second")
                for key, a in getattr(model, group).items()
            }
            signature = digest(
                encoded(
                    tensors
                    | {
                        "mean": digest(model.mean.tobytes()),
                        "scale": digest(model.scale.tobytes()),
                        "metadata": {k: v for k, v in model.meta.items() if k != "sensor_readout"},
                    }
                )
            )
            if label == "B":
                shared[seed] = signature
            require(shared[seed] == signature, "Matched backbone or optimizer differs")
            if stage == "pair":
                head = {k: v for k, v in model.meta["sensor_readout"].items() if k != "route"}
                if label == "B":
                    heads[seed] = digest(encoded(head))
                require(heads[seed] == digest(encoded(head)), "Selective fusion changed the trained readout")
            item = {
                "seed": seed,
                "steps": steps,
                "checkpoint_sha256": file_hash(state),
                "backbone_sha256": signature,
            }
            for name, p in data.items():
                score, devices = evaluate(task, model, p)
                item[name] = score
                if stage == "pair" and label == "A":
                    base = model.predict_backbone(p[0])
                    fitted = model.predict(p[0])
                    pair = [model.meta["classes"].index(k) for k in ("Ethanol", "Acetaldehyde")]
                    inside = np.isin(base.argmax(1), pair)
                    np.testing.assert_array_equal(fitted[~inside], base[~inside])
                    np.testing.assert_array_equal(
                        np.delete(fitted, pair, axis=1), np.delete(base, pair, axis=1)
                    )
                    np.testing.assert_allclose(
                        fitted[:, pair].sum(1), base[:, pair].sum(1), atol=1e-14, rtol=0
                    )
                    item[name]["scope_check"] = {
                        "eligible_rows": int(inside.sum()),
                        "unchanged_outside": int((~inside).sum()),
                        "changed_class": int((fitted.argmax(1) != base.argmax(1)).sum()),
                    }
                    item["matched_readout_sha256"] = heads[seed]
                if label == "B":
                    item[name + "_backbone"] = evaluate(task, model, p, True)[0]
                if name == "official":
                    metric = "macro_f1" if task == "A" else "rmse"
                    np.testing.assert_allclose(score["pooled"][metric], sealed["scores"][i], rtol=1e-11)
                    if devices:
                        if label == "B":
                            device_errors[seed] = devices
                        else:
                            require(devices.keys() == device_errors[seed].keys(), "Different engine sets")
                            item["engines_improved_vs_control"] = sum(
                                v < device_errors[seed][k] for k, v in devices.items()
                            )
                            item["engine_count"] = len(devices)
            if i == 0:
                item["sdk_declared_code_files"] = sdk_check(app, task, state, data["official"][3], model)
            records.append(item)
        result["arms"][route] = {
            "commitment": commitment,
            "nonce": sealed["nonce"],
            "committed_payload": {k: sealed[k] for k in ("scores", "metrics")},
            "records": records,
        }
    return result


def publish(path, result):
    if path.suffix == ".jsonl":
        lines = [{"event": "experiment", **{k: v for k, v in result.items() if k != "arms"}}]
        for route, data in result["arms"].items():
            lines.append(
                {"event": "commitment", "route": route, **{k: v for k, v in data.items() if k != "records"}}
            )
            lines.extend({"event": "endpoint", "route": route, **record} for record in data["records"])
        atomic(path, b"\n".join(encoded(line) for line in lines) + b"\n")
    else:
        atomic(path, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("A", "C"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--stage", choices=("primary", "followup", "pair"), default="primary")
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.output, verify(args.run, args.task, args.temporal, args.stage, args.replication))
