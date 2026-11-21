"""Execute a frozen paired study using the RSI CLI and the precommitted human control."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from rsi.config import ROOT
from rsi.storage import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("A", "C"))
    parser.add_argument("stage", choices=("primary", "followup", "pair"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--replication", action="store_true", help="Use the predeclared second seed set")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / f"rsi.{args.task.lower()}-sensors.yaml").read_bytes())
    cfg["dataset"] = str(ROOT / cfg["dataset"])
    if args.replication:
        cfg["seeds"] = read(Path(__file__).with_name("replication.json"))["seeds"]
    if args.stage == "primary":
        routes = read(Path(__file__).with_name("protocol.json"))["controls"][args.task]
        cfg["mutable_space"]["route"], cfg["parameters"]["route"] = routes, routes[0]
        if args.task == "A":
            cfg["goal"] = "Compare absolute log response and across-sensor relative response."
    if args.stage == "pair":
        if args.task != "A":
            parser.error("The pair-scope experiment is A only")
        recipe = read(Path(__file__).with_name("pair-scope.json"))
        cfg["mutable_space"]["route"] = [recipe["control"], recipe["candidate"]]
        cfg["parameters"]["route"] = recipe["control"]
        cfg["goal"] = recipe["hypothesis"]
    if args.stage == "followup":
        recipe = read(Path(__file__).with_name("followup.json"))[args.task]
        cfg["mutable_space"]["route"] = [recipe["control"], recipe["candidate"]]
        cfg["parameters"]["route"] = recipe["control"]
        cfg["goal"] = recipe["readout"]
        if args.task == "C":
            cfg["initial_checkpoint"] = {
                "path": str(ROOT / recipe["parent"]),
                "sha256": recipe["parent_sha256"],
            }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "rsi",
            "run",
            f"{args.stage}-{args.task.lower()}" + ("-rep" if args.replication else ""),
            "--config",
            str(path),
            "--runs",
            str(args.runs.resolve()),
        ]
        subprocess.run(cmd, input=b'edit\n{"changes":[]}\n', check=True)


if __name__ == "__main__":
    main()
