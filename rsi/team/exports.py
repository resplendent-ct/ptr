"""Build archives exclusively from public projections, never from the worker directory."""

import io
import json
import os
import tempfile
import threading
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from rsi.reporting import report
from rsi.storage import atomic, encoded

from .store import identifier, one

PLOT_LOCK = threading.Lock()


def snapshot(service, db, e):
    from rsi.storage import digest

    from .store import require

    initial = one(db, "SELECT meta FROM nodes WHERE exp=? AND k=1", (e,))
    config = (service.path(e) / "config.snapshot.yaml").read_bytes()
    require(digest(config) == json.loads(initial[0])["config_sha256"], "Configuration hash mismatch")
    return {
        "name": identifier(e),
        "config": config,
        "nodes": [
            (n["k"], json.loads(n["meta"]), n["ref"])
            for n in db.execute("SELECT * FROM nodes WHERE exp=? ORDER BY k", (e,))
        ],
        "events": service.events(db, e),
    }


def render_bundle(data):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / data["name"]
        for k, node, ref in data["nodes"]:
            atomic(root / f"nodes/N{k}/node.json", encoded(node))
            atomic(root / f"nodes/N{k}/checkpoint-ref.json", encoded({"ref": ref, "files": node["files"]}))
        atomic(root / "config.snapshot.yaml", data["config"])
        atomic(root / "events.jsonl", b"".join(encoded(r) + b"\n" for r in data["events"]))
        with PLOT_LOCK:
            report(root)
        result = io.BytesIO()
        with ZipFile(result, "w", ZIP_DEFLATED) as archive:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    archive.write(p, p.relative_to(root))
        return result.getvalue(), (root / "report.html").read_bytes()


def publish_events(service):
    # Flush the file before committing its SQLite cursor. A crashed append is
    # truncated to the last committed byte offset and replayed on restart.
    with service.tx() as db:
        for (e,) in db.execute("SELECT id FROM experiments"):
            root = service.path(e) / "collab"
            root.mkdir(exist_ok=True)
            path = root / "events.jsonl"
            cursor = db.execute("SELECT seq,bytes FROM exports WHERE exp=?", (e,)).fetchone()
            seq, size = tuple(cursor) if cursor else (0, 0)
            if not path.exists() or path.stat().st_size < size:
                seq, size = 0, 0
            rows = db.execute("SELECT * FROM audit_log WHERE exp=? AND id>? ORDER BY id", (e, seq)).fetchall()
            if not rows and path.exists() and path.stat().st_size == size:
                continue
            with path.open("a+b") as f:
                f.truncate(size)
                f.seek(0, 2)
                for row in rows:
                    f.write(encoded(service.event(row)) + b"\n")
                    seq = row["id"]
                f.flush()
                os.fsync(f.fileno())
                size = f.tell()
            db.execute(
                "INSERT INTO exports(exp,seq,bytes) VALUES(?,?,?) ON CONFLICT(exp) DO UPDATE SET seq=excluded.seq,bytes=excluded.bytes",
                (e, seq, size),
            )


def publish_finished(service):
    with service.tx() as db:
        pending = [
            tuple(r)
            for r in db.execute(
                "SELECT exp,seq FROM exports WHERE rendered<seq AND EXISTS(SELECT 1 FROM audit_log a WHERE a.exp=exports.exp AND a.event IN ('experiment_ended','legacy_imported'))"
            )
        ]
    for e, seq in pending:
        with service.tx() as db:
            data = snapshot(service, db, e)
        bundle, _ = render_bundle(data)
        root = service.path(e) / "collab"
        with ZipFile(io.BytesIO(bundle)) as archive:
            for name in archive.namelist():
                if name.startswith("charts/") or name in ("report.md", "report.html", "decisions.html"):
                    atomic(root / name, archive.read(name))
        atomic(root / "export.zip", bundle)
        with service.tx() as db:
            db.execute("UPDATE exports SET rendered=? WHERE exp=?", (seq, e))
