"""Read-only provenance audit. Never opens Batch 3-10 rows, labels or raw archives.

Searches accessible first-party code/records; this is not an OS access log and
cannot certify the absence of unrecorded work or work on another computer.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/A_batch_audit_20261121"
SELF = "A_batch_audit_20261121"
ROOTS = ["scripts", "training", "harness", "tests", "runs", "reports", "docs",
         "output", "artifacts", "synced", "tmp", "experiments", "cpu-a-guide-20261110-v1"]
EXCLUDED_PARTS = {"github-workspace", "repo-payload", "payload", ".venv", "venv",
    "deps", "vendor", "site-packages", "node_modules", "wheel_source", "__pycache__",
    "data", "datasets", "public", ".pytrio-runtime", ".git", "logs", "log", "swanlog"}
SUFFIXES = {".py", ".sh", ".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".csv"}
PATTERNS = {
    "explicit_heldout_reference": re.compile(
        r"evaluator_only|stream\.npz|stream_index|batch(?:0?[3-9]|10)\.dat|"
        r"batch(?:es)?[ _-]?(?:3|03)\s*(?:\.\.|[-–—]|to)\s*10|frames\[2:", re.I),
    "indirect_gas_loading": re.compile(
        r"gas.{0,30}stream|stream.{0,30}gas|gas.{0,30}raw|raw.{0,30}gas|"
        r"batch\{[a-z]\}|\[.stream.\]|source_batch", re.I),
}
REFERENCE_KEYS = {"train_sha256", "validation_sha256", "train_batches", "validation_batches",
                  "train_rows", "validation_rows", "source_rows"}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def save(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def inventory():
    names = subprocess.check_output(["rg", "--files", *ROOTS], cwd=ROOT, text=True).splitlines()
    accepted, excluded = [], collections.Counter()
    for name in sorted(set(names)):
        p = Path(name)
        if SELF in p.parts or p.suffix not in SUFFIXES:
            continue
        if set(p.parts) & EXCLUDED_PARTS:
            excluded["excluded_directory"] += 1
            continue
        if re.search(r"(?:credential|secret|token|api.?key|login)", p.name, re.I):
            excluded["potential_auth_file"] += 1
            continue
        if p.name in {"train.jsonl", "validation.jsonl", "labels.jsonl", "labels.json", "stream.jsonl"}:
            excluded["row_payload"] += 1
            continue
        if (ROOT / p).is_symlink():
            excluded["symlink"] += 1
            continue
        accepted.append(name)
    return accepted, dict(excluded)


def walk_refs(value, path="$"):
    if isinstance(value, dict):
        for key, child in value.items():
            loc = path + "." + key
            if key in REFERENCE_KEYS and (isinstance(child, (str, int, float)) or
                    isinstance(child, list) and len(child) <= 20):
                yield loc, child
            if isinstance(child, (list, dict)):
                yield from walk_refs(child, loc)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            if isinstance(child, (list, dict)):
                yield from walk_refs(child, f"{path}[{i}]")


def scan():
    files, excluded = inventory()
    manifest, hits, refs = [], [], []
    unique, parse_errors = set(), []
    for name in files:
        raw = (ROOT / name).read_bytes()
        digest = sha_bytes(raw)
        manifest.append(dict(path=name, sha256=digest, bytes=len(raw)))
        unique.add(digest)
        text = raw.decode("utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            for kind, pattern in PATTERNS.items():
                if pattern.search(line):
                    hits.append(dict(path=name, line=i, kind=kind, excerpt=line[:900],
                                     truncated=len(line) > 900))
        if name.endswith(".json"):
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                parse_errors.append(name)
                continue
            for loc, value in walk_refs(obj):
                refs.append(dict(path=name, field=loc, value=value))
    save("inventory.json", manifest)
    save("search-hits.json", hits)
    save("structured-data-references.json", refs)
    summary = dict(files_scanned=len(manifest), unique_file_contents=len(unique),
        bytes_scanned=sum(x["bytes"] for x in manifest), excluded_counts=excluded,
        scope_roots=ROOTS, excluded_directories=sorted(EXCLUDED_PARTS),
        matches_by_kind=dict(collections.Counter(x["kind"] for x in hits)),
        matched_files=len({x["path"] for x in hits}), structured_reference_count=len(refs),
        unparsed_json_files=parse_errors,
        files_by_root=dict(collections.Counter(Path(x["path"]).parts[0] for x in manifest)))
    save("scan-summary.json", summary)
    return summary


def current_model_provenance():
    import numpy as np
    pack = ROOT / "cpu-a-guide-20261110-v1"
    source = pack / "public/train.jsonl"
    development = pack / "public/validation.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in development.read_text().splitlines() if line.strip()]
    x = np.asarray([r["inputs"]["features"] for r in rows], dtype=np.float64)
    current = ROOT / "output/continuation_fusion_v17_20261121/jobs/A-fusion-anchor-lr2e-05-seed42/last.npz"
    original = pack / "checkpoint.npz"
    with np.load(current, allow_pickle=False) as cp, np.load(original, allow_pickle=False) as base:
        meta = json.loads(str(cp["metadata"].item()))
        checks = {"backbone_mean_equals_original": bool(np.array_equal(cp["mean"], base["mean"])),
                  "backbone_scale_equals_original": bool(np.array_equal(cp["scale"], base["scale"])),
                  "backbone_mean_matches_source": bool(np.allclose(cp["mean"], x.mean(0), rtol=1e-12, atol=1e-12)),
                  "backbone_scale_matches_source": bool(np.allclose(cp["scale"], x.std(0), rtol=1e-12, atol=1e-12))}
        log = np.log(np.maximum(np.abs(x), 1e-6))
        shape = (log.reshape(-1, 16, 8)[:, :, 2:] - log.reshape(-1, 16, 8)[:, :, :1]).reshape(-1, 96)
        experts = {}
        for name, state in meta["gas_experts"].items():
            raw = shape if state["kind"] == "shape" else log
            mean, scale = raw.mean(0), raw.std(0)
            scale[scale < 1e-12] = 1
            z = (raw - mean) / scale
            for key, expected in [("mean", mean), ("scale", scale), ("centers", z)]:
                checks[name + "_" + key + "_matches_source"] = bool(np.allclose(state[key], expected, rtol=1e-12, atol=1e-12))
            experts[name] = dict(source_rows=len(rows), stored_center_shape=list(np.asarray(state["centers"]).shape))
        pair = meta["gas_pair"]
        classes = meta["classes"]
        y = np.asarray([classes.index(r["answer"]) for r in rows])
        centers, labels = [], []
        for label, cls in enumerate(pair["pair"]):
            unique = np.unique(shape[y == cls], axis=0)
            if len(unique) > 256:
                unique = unique[np.linspace(0, len(unique)-1, 256, dtype=int)]
            centers.extend(unique.tolist())
            labels.extend([label] * len(unique))
        checks["pair_centers_match_source"] = bool(np.allclose(pair["centers"], centers, rtol=1e-12, atol=1e-12))
        checks["pair_labels_match_source"] = bool(np.array_equal(pair["labels"], labels))
        evidence = dict(checkpoint=str(current.relative_to(ROOT)), checkpoint_sha256=sha_bytes(current.read_bytes()),
            train_file_sha256=sha_bytes(source.read_bytes()), validation_file_sha256=sha_bytes(development.read_bytes()),
            train_rows=len(rows), validation_rows=len(val_rows),
            train_batches=sorted({str(r["meta"]["source_batch"]) for r in rows}),
            validation_batches=sorted({str(r["meta"]["source_batch"]) for r in val_rows}),
            checks=checks, experts=experts, pair_center_count=len(centers),
            model_prediction_called=False, model_updated=False, batch3_to_10_rows_opened=False)
    save("current-model-provenance.json", evidence)
    return evidence


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = scan()
    current = current_model_provenance()
    rounds = []
    for path in sorted((ROOT / "runs/A").glob("round-*/training.json")):
        record = json.loads(path.read_text())
        ok = record["train_sha256"].removeprefix("sha256:") == current["train_file_sha256"] and record["validation_sha256"].removeprefix("sha256:") == current["validation_file_sha256"]
        rounds.append(dict(path=str(path.relative_to(ROOT)), train_sha256=record["train_sha256"],
            validation_sha256=record["validation_sha256"], matches_official_source_and_development=ok))
    save("early-round-provenance.json", rounds)
    status = dict(created_at=datetime.now(timezone.utc).isoformat(), scan=summary,
        early_rounds_checked=len(rounds), early_rounds_matching=sum(r["matches_official_source_and_development"] for r in rounds),
        current_model_source_checks=current["checks"], audit_is_not_complete_execution_history=True,
        platform_permission_confirmed=False, split_activated=False, new_validation_executed=False,
        sealed_test_evaluated=False, qwen_calls=0, platform_submitted=False)
    save("audit.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
