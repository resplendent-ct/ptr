"""Atomic state and content-addressed evidence; state.json is authoritative."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from .platform_support import exclusive_lock


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def parse_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result
    def reject(value):
        raise ValueError(f"invalid JSON constant: {value}")
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def publish_directory(stage, destination):
    """Atomic publication; tolerate transient Windows scanner/open-handle races."""
    for attempt in range(6):
        try:
            os.rename(stage, destination)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 5 or Path(destination).exists():
                raise
            time.sleep(.1 * (attempt + 1))


@contextmanager
def run_lock(root):
    """Children inherit this lock, so an orphan worker blocks a second controller."""
    with exclusive_lock(Path(root) / ".lock") as fd:
        yield fd


def commit(root, state, event, **details):
    state["events"].append({"sequence": len(state["events"]) + 1,
                            "time": datetime.now(timezone.utc).isoformat(),
                            "event": event, **details})
    write_json(Path(root) / "state.json", state)
    # A rebuildable projection; never use this file to recover decisions.
    atomic_text(Path(root) / "events.jsonl", "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in state["events"]))


def manifest(folder):
    folder = Path(folder)
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts}


def verify_manifest(folder):
    folder = Path(folder)
    expected = read_json(folder / "manifest.json")
    if manifest(folder) != expected:
        raise ValueError(f"artifact integrity mismatch: {folder}")
