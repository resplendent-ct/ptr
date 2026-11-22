"""Crash boundaries: publish artifacts first, then append a durable event."""

import contextlib
import hashlib
import json
import os
import secrets
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree(path):
    return {p.relative_to(path).as_posix(): file_hash(p) for p in sorted(path.rglob("*")) if p.is_file()}


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


@contextlib.contextmanager
def exclusive(root):
    with (root / ".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Experiment is busy") from exc
        yield  # closing the descriptor releases the OS lock, including after a crash


class Journal:
    def __init__(self, root, repair=False):
        self.path = root / "events.jsonl"
        data = self.path.read_bytes() if self.path.exists() else b""
        end = data.rfind(b"\n") + 1
        if repair and end < len(data):
            with self.path.open("r+b") as stream:
                stream.truncate(end)
        self.events = [json.loads(line) for line in data[:end].splitlines()]

    def append(self, k, kind, node, branch=None, **payload):
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "round": k,
            "event": kind,
            "node_id": node,
            "branch": branch,
            "payload": payload,
        }
        with self.path.open("ab") as stream:
            stream.write(encoded(event) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)
        return payload


def seal(path, key, scores, training_curve=None, metrics=None):
    nonce = secrets.token_bytes(32)
    score_json = scores if metrics is None else {"scores": scores, "metrics": metrics}
    commitment = digest(encoded(score_json) + nonce)
    record = {"scores": scores, "nonce": nonce.hex(), "training_curve": training_curve or []}
    if metrics is not None:
        record["metrics"] = metrics
    atomic(path, Fernet(key).encrypt(encoded(record)))
    return commitment


def unseal(path, key, commitment):
    try:
        record = json.loads(Fernet(key).decrypt(path.read_bytes()))
        score_json = (
            {k: record[k] for k in ("scores", "metrics")} if "metrics" in record else record["scores"]
        )
        actual = digest(encoded(score_json) + bytes.fromhex(record["nonce"]))
        if not secrets.compare_digest(actual, commitment):
            raise ValueError
    except (InvalidToken, ValueError, KeyError, OSError) as exc:
        raise ValueError("Sealed result failed verification") from exc
    return record
