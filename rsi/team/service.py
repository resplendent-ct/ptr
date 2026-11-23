import json
import math

from rsi import planning
from rsi.storage import digest, encoded

from .store import Store, dump, one, require
from .workflow import Workflow


class Service(Workflow, Store):
    def report(self, db, job, lease, result=None, error=None):
        r = self.lease(db, job, lease)
        fingerprint = digest(encoded([result, error]))
        if r["receipt"] == fingerprint:
            return
        require(r["status"] == "leased" and r["until"] > self.clock(), "Expired or completed lease")
        e, k, label, actor = r["exp"], r["k"], r["label"], r["worker"]
        if error:
            db.execute(
                "UPDATE worker_leases SET status=?,receipt=? WHERE id=?",
                ("failed" if r["attempt"] >= 3 else "ready", fingerprint, job),
            )
            self.log(
                db,
                e,
                k,
                actor,
                "worker_failure",
                label,
                job=job,
                attempt=r["attempt"],
                reason=error
                if error in ("ValueError", "TimeoutExpired", "OSError", "RuntimeError", "Conflict")
                else "worker_error",
            )
            return
        require(isinstance(result, dict), "Invalid worker receipt")
        node = json.loads(one(db, "SELECT meta FROM nodes WHERE exp=? AND k=?", (e, k))[0])
        c = json.loads(one(db, "SELECT config FROM experiments WHERE id=?", (e,))[0])
        if label == "llm":
            for kind, payload in result["trace"]:
                require(
                    kind in ("prompt_sent", "llm_response_raw", "plan_rejected"), "Invalid proposal trace"
                )
                self.log(db, e, k, actor, kind, **payload)
            if result.get("exhausted"):
                db.execute(
                    "UPDATE worker_leases SET status='failed',receipt=? WHERE id=?", (fingerprint, job)
                )
                self.log(db, e, k, actor, "model_retries_exhausted")
                return
            proposal = planning.parse(dump(result["proposal"]), node["parameters"], c["mutable_space"])
            db.execute("INSERT INTO plans VALUES(?,?,?,?)", (e, k, "llm", dump(proposal["plan"])))
            self.log(db, e, k, actor, "plan_parsed", proposal=proposal)
            self.state(db, e, k, "LLM_DONE")
            self.queue(db, e, k, "A", "llm", "train")
        else:
            require(
                result.keys() == {"cipher", "commitment", "files", "steps", "seconds"},
                "Unexpected training receipt",
            )
            require(
                isinstance(result["seconds"], (int, float))
                and math.isfinite(result["seconds"])
                and result["seconds"] >= 0,
                "Invalid elapsed time",
            )
            require(
                len(result["steps"]) == len(c["seeds"])
                and all(type(n) is int and 0 < n <= c["budget"]["steps"] for n in result["steps"]),
                "Invalid step count",
            )
            require(
                result["files"].keys() == node["files"].keys()
                and all(
                    isinstance(v, str) and len(v) == 64 and not set(v) - set("0123456789abcdef")
                    for v in result["files"].values()
                ),
                "Invalid file manifest",
            )
            db.execute(
                "INSERT INTO sealed_scores VALUES(?,?,?,?,?)",
                (e, k, label, result["cipher"].encode("ascii"), result["commitment"]),
            )
            ref = f".team/{job}/published/state"
            db.execute(
                "UPDATE branches SET ref=?,files=? WHERE exp=? AND k=? AND label=?",
                (ref, dump(result["files"]), e, k, label),
            )
            self.log(
                db,
                e,
                k,
                actor,
                "train_finished",
                label,
                files=result["files"],
                steps=result["steps"],
                seconds=result["seconds"],
                receipt=f".team/{job}/published/receipt.json",
            )
            self.log(
                db,
                e,
                k,
                actor,
                "score_sealed",
                label,
                commitment=result["commitment"],
                path=f".team/{job}/published/score.bin",
            )
            if label == "A":
                self.state(db, e, k, "A_SEALED")
                self.log(db, e, k, actor, "rollback_done", files=node["files"])
                self.open_window(db, e, k)
            else:
                self.ready(db, e, k)
        db.execute("UPDATE worker_leases SET status='done',receipt=? WHERE id=?", (fingerprint, job))

    def queue(self, db, e, k, label, author, action):
        db.execute(
            "INSERT INTO branches(exp,k,label,author,action) VALUES(?,?,?,?,?)", (e, k, label, author, action)
        )
        if action != "skip":
            db.execute("INSERT INTO worker_leases(exp,k,label) VALUES(?,?,?)", (e, k, label))

    def open_window(self, db, e, k):
        s = json.loads(one(db, "SELECT settings FROM experiments WHERE id=?", (e,))[0])
        self.state(db, e, k, "AWAITING_DECISIONS")
        db.execute(
            "UPDATE rounds SET deadline=?,paused=0 WHERE exp=? AND k=?",
            (self.clock() + s["window_seconds"], e, k),
        )
        self.notify(db, e, k, "decision_window")

    def notify(self, db, e, k, kind):
        db.execute(
            "INSERT INTO notifications(exp,k,kind,body) VALUES(?,?,?,?)",
            (e, k, kind, dump({"experiment": e, "round": k, "event": kind})),
        )

    def ready(self, db, e, k):
        missing = db.execute(
            "SELECT 1 FROM branches WHERE exp=? AND k=? AND action!='skip' AND ref IS NULL", (e, k)
        ).fetchone()
        if not missing:
            self.state(db, e, k, "REVEALABLE")
