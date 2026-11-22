"""Verify the revealed experiments, attribution controls and the earlier 10% endpoint."""

import argparse
import json
import math
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np

from rsi.storage import Journal, atomic, digest, encoded, file_hash, read

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def endpoint_signature(path, expected_strength):
    with zipfile.ZipFile(path) as archive:
        arrays = {name: digest(archive.read(name)) for name in archive.namelist() if name != "metadata.npy"}
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    head = metadata["source_polynomial"]
    require(
        head.pop("strength") == head.pop("max_strength") == expected_strength, "Unexpected output mixture"
    )
    return digest(encoded({"tensors": arrays, "remaining_metadata": metadata}))


def verify_run(root, seeds, protocol, previous):
    events = Journal(root).events

    def event(kind, branch=None):
        rows = [e["payload"] for e in events if e["event"] == kind and e["branch"] == branch]
        require(len(rows) == 1, f"Expected one {kind} record for {branch}")
        return rows[0]

    require(event("experiment_ended")["reason"] == "max_rounds", "Incomplete experiment")
    reveal = event("score_revealed")
    node = read(root / "nodes/N1/node.json")
    require(node["seeds"] == seeds, "Unexpected seeds")
    require(all(node["data"][k] == v for k, v in previous["input_sha256"].items()), "Public input differs")
    require(
        all(node["files"][f"{s}.npz"] == previous["parent_files"]["42.npz"] for s in seeds),
        "Unexpected starting checkpoint",
    )
    arms = {}
    signatures = {}
    parent = digest(encoded(node["files"]))
    for label, route, weight in (("A", protocol["candidate"], 0.25), ("B", protocol["control"], 0.1)):
        result = reveal[label]
        start, end = event("train_started", label), event("train_finished", label)
        require(start["parent_sha256"] == parent and start["seeds"] == seeds, "Unpaired branch")
        budget = protocol["paired_budget_per_seed"]
        require(
            start["parameters"] == {"route": route, "learning_rate": budget["learning_rate"]},
            "Unexpected plan",
        )
        require(
            start["budget"]["epochs"] == budget["epochs"]
            and end["steps"] == [budget["optimizer_steps"]] * len(seeds),
            "Unmatched optimizer budget",
        )
        payload = {k: result[k] for k in ("scores", "metrics")}
        commitment = event("score_sealed", label)["commitment"]
        require(
            digest(encoded(payload) + bytes.fromhex(result["nonce"])) == commitment,
            "Invalid score commitment",
        )
        require(result["scores"] == [m["rmse"] for m in result["metrics"]], "Score differs from metric")
        arm_dir = root / "branches" / f"1-{label}"
        signatures[label] = []
        for seed in seeds:
            name = f"{seed}.npz"
            require(file_hash(arm_dir / name) == end["files"][name], "Endpoint differs from receipt")
            signatures[label].append(endpoint_signature(arm_dir / name, weight))
        arms[route] = {**payload, "commitment": commitment, "nonce": result["nonce"], "steps": end["steps"]}
    require(signatures["A"] == signatures["B"], "Tensors, scalers, optimizer or non-mixture metadata differ")
    c, ref = (arms[protocol[name]]["metrics"] for name in ("candidate", "control"))
    gains = []
    for new, old in zip(c, ref, strict=True):
        require(
            all(
                new["polynomial_ablation"][k] == old["polynomial_ablation"][k] for k in ("off", "off_devices")
            ),
            "Head-off evaluations differ",
        )
        gains.append({k: old[k] - new[k] for k in ("rmse", "mae", "equal_device_rmse")})
    passed = sum(g["rmse"] > 0 and g["mae"] > 0 for g in gains) >= math.ceil(2 * len(gains) / 3) and all(
        mean(g[k] for g in gains) > 0 for k in ("rmse", "mae")
    )
    return {
        "seeds": seeds,
        "environment": node["environment"],
        "arms": arms,
        "paired_gains": gains,
        "matched_tensor_and_metadata_sha256": signatures["A"],
        "paired_gate": passed,
    }


def summarize(runs):
    protocol = read(HERE / "protocol.json")
    previous = read(HERE.parent / "rsi-stage-search/b-paired.json")
    samples = {
        name: verify_run(runs / ("head-" + name), protocol[key], protocol, previous)
        for name, key in (("primary", "seeds"), ("replication", "replication_seeds"))
    }
    require(previous["seeds"] == protocol["seeds"], "Historical seed mismatch")
    control = samples["primary"]["arms"][protocol["control"]]["metrics"]
    effects = []
    for new, old, clean in zip(
        control, previous["branches"]["A"]["metrics"], previous["branches"]["B"]["metrics"], strict=True
    ):
        require(
            all(math.isclose(new[k], old[k], rel_tol=0, abs_tol=1e-8) for k in ("rmse", "mae")),
            "Previous 10% endpoint failed to reproduce",
        )
        off = new["polynomial_ablation"]["off"]["rmse"]
        effects.append(
            {
                "clean_minus_head_off": clean["rmse"] - off,
                "head_off_minus_10pct": off - new["rmse"],
                "clean_minus_10pct": clean["rmse"] - new["rmse"],
            }
        )
    return {
        "parent_sha256": previous["parent_files"]["42.npz"],
        "input_sha256": previous["input_sha256"],
        "samples": samples,
        "rmse_decomposition_primary": effects,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atomic(args.output, (json.dumps(summarize(args.runs), indent=2, allow_nan=False) + "\n").encode())
