"""Rebuild the previously approved A development projection with its published byte digest."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from rsi.config import ROOT
from rsi.storage import atomic, digest, file_hash, read


def extract(archive, output):
    reference = read(ROOT / "output/A_batch_audit_20261121/local-validation/data-verification.json")
    if file_hash(archive) != reference["archive_sha256"]:
        raise ValueError("UCI archive differs from the temporal development manifest")
    classes = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
    lines = []
    with ZipFile(archive) as data:
        for batch in (3, 4, 5, 6):
            for index, line in enumerate(data.read(f"Dataset/batch{batch}.dat").decode().splitlines(), 1):
                label, *features = line.split()
                row = {
                    "id": f"local-uci224-b{batch:02d}-r{index:05d}",
                    "inputs": {"features": [float(item.split(":")[1]) for item in features]},
                    "answer": classes[int(label) - 1],
                    "meta": {"source_batch": batch, "source_index": index, "scope": "local_research_only"},
                }
                lines.append(json.dumps(row, separators=(",", ":"), allow_nan=False))
    raw = ("\n".join(lines) + "\n").encode()
    if digest(raw) != reference["validation_sha256"]:
        raise ValueError("Temporal rows differ from the previously measured projection")
    atomic(output, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.archive, args.output)
