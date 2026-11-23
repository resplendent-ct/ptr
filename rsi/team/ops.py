import json
import os

import httpx

from .store import one, require
from .workflow import context


def comment(service, db, e, k, actor, target, parameter, body):
    ctx = context(db, e, k)
    require(
        ctx["state"]
        in ("DECISIONS_LOCKED", "BRANCH_B_RUNNING", "REVEALABLE", "REVEALED", "NEXT_NODE_CHOSEN"),
        "Discussion opens after lock",
    )
    one(db, "SELECT author FROM plans WHERE exp=? AND k=? AND author=?", (e, k, target))
    require(parameter == "" or parameter in ctx["config"]["mutable_space"], "Unknown parameter")
    require(isinstance(body, str) and 0 < len(body.strip()) <= 4000, "Empty or oversized comment")
    db.execute(
        "INSERT INTO comments(exp,k,author,target,parameter,body,ts) VALUES(?,?,?,?,?,?,?)",
        (e, k, actor, target, parameter, body.strip(), service.clock()),
    )
    service.log(db, e, k, actor, "comment_added", target=target, parameter=parameter, body=body.strip())


def monitor(service, db):
    return {
        "workers": [
            dict(r) | {"online": r["seen"] + 60 > service.clock()}
            for r in db.execute("SELECT * FROM workers ORDER BY name")
        ],
        "jobs": [
            dict(r)
            for r in db.execute(
                "SELECT id,exp,k,label,status,worker,until,attempt FROM worker_leases ORDER BY id DESC LIMIT 200"
            )
        ],
        "failures": [
            dict(r)
            for r in db.execute(
                "SELECT exp,k,ts,event,actor,branch,payload FROM audit_log WHERE event IN ('worker_failure','lease_reclaimed','worker_retry','model_retries_exhausted','budget_exhausted') ORDER BY id DESC LIMIT 100"
            )
        ],
    }


def deliver(service, post=httpx.post):
    url = os.environ.get("RSI_TEAM_WEBHOOK")
    if not url:
        return
    with service.tx() as db:
        row = db.execute(
            "SELECT * FROM notifications WHERE delivered=0 AND next_try<=? ORDER BY id LIMIT 1",
            (service.clock(),),
        ).fetchone()
        if not row:
            return
        db.execute(
            "UPDATE notifications SET attempts=attempts+1,next_try=? WHERE id=?",
            (service.clock() + max(30, min(3600, 2 ** min(12, row["attempts"]))), row["id"]),
        )
    try:
        post(
            url,
            json=json.loads(row["body"]) | {"notification_id": row["id"]},
            timeout=5,
            follow_redirects=False,
        ).raise_for_status()
    except httpx.HTTPError:
        return
    with service.tx() as db:
        db.execute("UPDATE notifications SET delivered=1 WHERE id=?", (row["id"],))
