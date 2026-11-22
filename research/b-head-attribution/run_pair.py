"""Run one prespecified blind comparison through the regular RSI CLI."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=["primary", "replication"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if not os.environ.get("RSI_SEAL_KEY"):
        parser.error("Provide RSI_SEAL_KEY for this experiment")
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "rsi.b-head.yaml").read_bytes())
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
    config["seeds"] = protocol["seeds" if args.sample == "primary" else "replication_seeds"]
    config["dataset"] = str((root / config["dataset"]).resolve())
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "config.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        # The no-change control is fixed before branch A starts and receives the same training budget.
        cmd = [
            sys.executable,
            "-m",
            "rsi",
            "run",
            f"head-{args.sample}",
            "--runs",
            str(args.runs.resolve()),
            "--config",
            str(path),
        ]
        subprocess.run(cmd, input=b'edit\n{"changes":[]}\n', check=True)


if __name__ == "__main__":
    main()
