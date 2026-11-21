"""Measure transfer on entire unseen source bearings, starting from freshly fitted fold parents."""

import argparse
import json
import math
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from rsi.config import ROOT, V15
from rsi.storage import atomic, encoded, file_hash, read
from rsi.worker import ptr


def run(source, output):
    sys.path[:0] = [str(V15), str(V15 / "official-sdk")]
    from harness_b_router_v17.data import read_dataset
    from harness_b_router_v17.model import Model

    protocol = read(Path(__file__).with_name("device-protocol.json"))
    source_rows = defaultdict(list)
    for line in source.read_bytes().splitlines(keepends=False):
        row = json.loads(line)
        bearing = row["meta"]["bearing"]
        if not isinstance(bearing, str) or not bearing.strip():
            raise ValueError("Missing physical group")
        source_rows[bearing].append(line + b"\n")
    if len(source_rows) < 2:
        raise ValueError("At least two physical bearings are required")
    folds = []
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp)
        shutil.copytree(V15, inputs / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
        plan = read(ROOT / "output/continuation_averaging_v15_20261120/protocol.json")["plans"]["B"]
        atomic(inputs / "v15-plan.json", encoded(plan))
        for held, holdout in sorted(source_rows.items()):
            train = inputs / "train.jsonl"
            valid = inputs / "validation.jsonl"
            train.write_bytes(
                b"".join(line for name, rows in source_rows.items() if name != held for line in rows)
            )
            valid.write_bytes(b"".join(holdout))
            src = read_dataset(train, "regression")
            args = protocol["parent"].copy()
            epochs = args.pop("epochs")
            parent = Model("regression", src["paths"], [], src["x"], src["y"], **args)
            parent.fit(src["x"], src["y"], epochs)
            state = inputs / "checkpoint.npz"
            state.unlink(missing_ok=True)
            parent.save(state)
            parent_hash = file_hash(state)
            c = protocol["continuation"]
            budget = {
                "epochs": c["epochs"],
                "steps": c["epochs"] * math.ceil(len(src["y"]) / args["batch_size"]),
            }
            _, used, _, reference = ptr(
                c["seed"],
                state,
                {"route": c["route"], "learning_rate": c["learning_rate"]},
                True,
                budget,
                {"task": "B"},
                inputs,
            )
            trained = Model.load(state)
            test = read_dataset(valid, "regression", expected_paths=src["paths"])
            metrics = {}
            for weight in (0.0, 0.10, 0.25):
                # Only this in-memory inference copy changes. No optimizer runs on the holdout.
                head = trained.meta["source_polynomial"]
                head.update(strength=weight, max_strength=weight)
                err = trained.predict(test["x"]) - test["y"]
                metrics[f"{weight:.2f}"] = {
                    "rmse": float((err @ err / len(err)) ** 0.5),
                    "mae": float(abs(err).mean()),
                }
            if not math.isclose(reference["rmse"], metrics["0.10"]["rmse"]) or used != budget["steps"]:
                raise ValueError("Fold endpoint did not reproduce")
            folds.append(
                {
                    "bearing": held,
                    "held_rows": len(holdout),
                    "train_rows": len(src["y"]),
                    "parent_sha256": parent_hash,
                    "endpoint_sha256": file_hash(state),
                    "steps": used,
                    "fit_rows_sha256": file_hash(train),
                    "held_rows_sha256": file_hash(valid),
                    "metrics": metrics,
                }
            )
            print(f"completed {held}", flush=True)
    n = sum(f["held_rows"] for f in folds)
    summary = {}
    for weight in folds[0]["metrics"]:
        mses = [f["metrics"][weight]["rmse"] ** 2 for f in folds]
        summary[weight] = {
            "pooled_rmse": math.sqrt(sum(m * f["held_rows"] for m, f in zip(mses, folds, strict=True)) / n),
            "pooled_mae": sum(f["metrics"][weight]["mae"] * f["held_rows"] for f in folds) / n,
            "equal_device_rmse": math.sqrt(sum(mses) / len(folds)),
        }
    wins = sum(f["metrics"]["0.25"]["rmse"] < f["metrics"]["0.10"]["rmse"] for f in folds)
    result = {
        "train_sha256": file_hash(source),
        "folds": folds,
        "summary": summary,
        "device_rmse_wins": wins,
        "transfer_gate": wins > len(folds) / 2
        and all(summary["0.25"][k] < v for k, v in summary["0.10"].items()),
    }
    atomic(output, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "cpu-b-rul-20261110-v1/public/train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.train, args.output)
