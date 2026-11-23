import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import yaml
from cryptography.fernet import Fernet

from rsi.storage import digest, encoded, read, tree


class Conflict(ValueError):
    pass


def require(test, reason):
    if not test:
        raise Conflict(reason)


def identifier(name):
    require(
        isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}", name),
        "Invalid identifier",
    )
    return name


def dump(value):
    return encoded(value).decode()


def one(db, query, args=()):
    row = db.execute(query, args).fetchone()
    require(row is not None, "Unknown record")
    return row


class Store:
    def __init__(self, database, artifacts, key, clock=time.time):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts = Path(artifacts).resolve()
        self.box = Fernet(key)
        self.audit_key = hmac.digest(
            key.encode() if isinstance(key, str) else key, b"team audit v1", "sha256"
        )
        self.clock = clock
        with self.tx() as db:
            db.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf8"))

    @contextmanager
    def tx(self):
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def add_user(self, name):
        identifier(name)
        require(name not in ("system", "timeout", "llm"), "Reserved account name")
        token = secrets.token_urlsafe(32)
        with self.tx() as db:
            db.execute("INSERT INTO users VALUES(?,?)", (name, digest(token.encode())))
            self.log(db, "", 0, name, "member_created")
        return token

    def log(self, db, exp, k, actor, event, branch=None, **payload):
        tail = db.execute("SELECT hash FROM audit_tail").fetchone()
        prev = tail[0] if tail else "0" * 64
        ts = datetime.fromtimestamp(self.clock(), UTC).isoformat()
        parts = [exp, k, actor, ts, event, branch, dump(payload), prev]
        signature = hmac.new(self.audit_key, encoded(parts), hashlib.sha256).hexdigest()
        seq = db.execute(
            "INSERT INTO audit_log(exp,k,actor,ts,event,branch,payload,previous,hash) VALUES(?,?,?,?,?,?,?,?,?)",
            (*parts, signature),
        ).lastrowid
        db.execute("INSERT OR REPLACE INTO audit_tail VALUES(1,?)", (signature,))
        return seq

    def verify(self, db):
        prev = "0" * 64
        for row in db.execute("SELECT * FROM audit_log ORDER BY id"):
            parts = list(row)[1:-1]
            require(
                parts[-1] == prev
                and hmac.compare_digest(
                    row["hash"], hmac.new(self.audit_key, encoded(parts), hashlib.sha256).hexdigest()
                ),
                "Broken audit chain",
            )
            prev = row["hash"]
        tail = db.execute("SELECT hash FROM audit_tail").fetchone()
        require(prev == (tail[0] if tail else "0" * 64), "Audit tail mismatch")
        return prev

    def path(self, exp):
        path = (self.artifacts / identifier(exp)).resolve()
        require(path.parent == self.artifacts, "Invalid artifact root")
        return path

    def register(self, db, exp, actor, settings, archive=False):
        root = self.path(exp)
        require(
            not db.execute("SELECT 1 FROM experiments WHERE id=?", (exp,)).fetchone(),
            "Experiment already registered",
        )
        c = yaml.safe_load((root / "config.snapshot.yaml").read_bytes())
        node = read(root / "nodes/N1/node.json")
        require(
            node["node_id"] == "N1"
            and node["config_sha256"] == digest((root / "config.snapshot.yaml").read_bytes()),
            "Initial configuration hash mismatch",
        )
        if not archive:
            require(tree(root / "nodes/N1/state") == node["files"], "Initial checkpoint hash mismatch")
            require(not (root / ".team").exists(), "Existing worker artifacts require the original database")
            from rsi.storage import Journal

            require(
                all(r["event"] == "node_saved" and r["round"] == 1 for r in Journal(root).events),
                "Use import for an existing experiment",
            )
        users = [r[0] for r in db.execute("SELECT name FROM users ORDER BY name")]
        options = {
            "members": users,
            "quorum": 1,
            "window_seconds": 86400,
            "max_human_branches": 2,
            "on_timeout": "pause",
            "tie_break": "earliest",
            "vote_seconds": 3600,
        }
        require(not settings.keys() - options.keys(), "Unknown team option")
        s = options | settings
        members = s["members"]
        require(
            isinstance(members, list)
            and members
            and len(set(members)) == len(members)
            and set(members) <= set(users),
            "Unknown or empty decision panel",
        )
        require(
            all(
                type(s[f]) is int and s[f] > 0
                for f in ("quorum", "max_human_branches", "window_seconds", "vote_seconds")
            )
            and s["quorum"] <= len(members),
            "Invalid window or quorum",
        )
        require(
            s["on_timeout"] in ("pause", "adopt_llm", "skip") and s["tie_break"] in ("earliest", "name"),
            "Invalid team policy",
        )
        db.execute("INSERT INTO experiments VALUES(?,?,?,?)", (exp, dump(c), dump(s), archive))
        db.execute("INSERT INTO nodes VALUES(?,?,?,?)", (exp, 1, dump(node), "nodes/N1/state"))
        self.log(db, exp, 1, actor, "node_saved", files=node["files"], sha256=digest(encoded(node)))
        if not archive:
            self.new_round(db, exp, 1)

    def new_round(self, db, exp, k):
        db.execute("INSERT INTO rounds(exp,k,state) VALUES(?,?,'LLM_PENDING')", (exp, k))
        db.execute("INSERT INTO worker_leases(exp,k,label) VALUES(?,?,'llm')", (exp, k))
        self.log(db, exp, k, "system", "state_changed", state="LLM_PENDING")

    def state(self, db, e, k, state):
        db.execute("UPDATE rounds SET state=? WHERE exp=? AND k=?", (state, e, k))
        self.log(db, e, k, "system", "state_changed", state=state)

    def claim(self, db, worker):
        identifier(worker)
        now = self.clock()
        db.execute(
            "INSERT INTO workers(name,seen) VALUES(?,?) ON CONFLICT(name) DO UPDATE SET seen=excluded.seen",
            (worker, now),
        )
        if not one(db, "SELECT enabled FROM workers WHERE name=?", (worker,))[0]:
            return None
        row = db.execute(
            "SELECT * FROM worker_leases WHERE status='ready' OR (status='leased' AND until<=?) ORDER BY id LIMIT 1",
            (now,),
        ).fetchone()
        if not row:
            return None
        e, k, label = row["exp"], row["k"], row["label"]
        cfg = json.loads(one(db, "SELECT config FROM experiments WHERE id=?", (e,))[0])
        budget = cfg["budget"]
        steps = 0 if label == "llm" else len(cfg["seeds"]) * budget["steps"]
        seconds = budget["seconds"] * (cfg["retries"] + 1 if label == "llm" else 1)
        used = db.execute(
            "SELECT coalesce(sum(reserved_steps),0),coalesce(sum(CASE WHEN k=? THEN reserved_steps END),0),coalesce(sum(CASE WHEN k=? THEN reserved_seconds END),0) FROM worker_leases WHERE exp=?",
            (k, k, e),
        ).fetchone()
        if (
            used[0] + steps > budget["total_steps"]
            or used[1] + steps > budget["round_steps"]
            or used[2] + seconds > budget["round_seconds"]
        ):
            db.execute(
                "UPDATE worker_leases SET status='cancelled' WHERE exp=? AND status IN ('ready','leased','failed')",
                (e,),
            )
            self.log(db, e, k, "system", "budget_exhausted", label)
            self.log(db, e, k, "system", "experiment_ended", reason="budget_exhausted")
            return None
        db.execute(
            "UPDATE worker_leases SET reserved_steps=reserved_steps+?,reserved_seconds=reserved_seconds+? WHERE id=?",
            (steps, seconds, row["id"]),
        )
        lease = secrets.token_urlsafe(24)
        db.execute(
            "UPDATE worker_leases SET status='leased',worker=?,lease=?,until=?,attempt=attempt+1,receipt=NULL WHERE id=?",
            (worker, lease, now + 60, row["id"]),
        )
        self.log(
            db,
            e,
            k,
            worker,
            "lease_reclaimed" if row["attempt"] else "lease_claimed",
            label,
            job=row["id"],
            attempt=row["attempt"] + 1,
        )
        ref, meta = one(db, "SELECT ref,meta FROM nodes WHERE exp=? AND k=?", (e, k))
        plan = None
        if label != "llm":
            plan = json.loads(
                one(
                    db,
                    "SELECT p.body FROM plans p JOIN branches b ON b.exp=p.exp AND b.k=p.k AND b.author=p.author WHERE b.exp=? AND b.k=? AND b.label=?",
                    (e, k, label),
                )[0]
            )
            state = one(db, "SELECT state FROM rounds WHERE exp=? AND k=?", (e, k))[0]
            if label == "A" and state == "LLM_DONE":
                self.state(db, e, k, "BRANCH_A_RUNNING")
            self.log(
                db,
                e,
                k,
                worker,
                "train_started",
                label,
                budget=cfg["budget"],
                seeds=cfg["seeds"],
                attempt=row["attempt"] + 1,
            )
        return {
            "id": row["id"],
            "generation": row["generation"],
            "lease": lease,
            "exp": e,
            "k": k,
            "label": label,
            "config": cfg,
            "node": json.loads(meta),
            "ref": ref,
            "plan": plan,
        }

    def lease(self, db, job, token):
        r = one(db, "SELECT * FROM worker_leases WHERE id=?", (job,))
        require(isinstance(token, str) and secrets.compare_digest(r["lease"] or "", token), "Stale lease")
        return r

    def heartbeat(self, db, job, token):
        r = self.lease(db, job, token)
        require(r["status"] == "leased" and r["until"] > self.clock(), "Expired lease")
        db.execute("UPDATE worker_leases SET until=? WHERE id=?", (self.clock() + 60, job))
        db.execute("UPDATE workers SET seen=? WHERE name=?", (self.clock(), r["worker"]))

    @staticmethod
    def event(r):
        return {
            "ts": r["ts"],
            "round": r["k"],
            "node_id": f"N{r['k']}",
            "event": r["event"],
            "branch": r["branch"],
            "payload": json.loads(r["payload"]),
            "actor": r["actor"],
            "hash": r["hash"],
            "previous": r["previous"],
        }

    def events(self, db, e):
        return [self.event(r) for r in db.execute("SELECT * FROM audit_log WHERE exp=? ORDER BY id", (e,))]
