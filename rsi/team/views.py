"""Member projections. Worker receipts, leases and draft bodies stay out of shared views."""

import json

from .store import one
from .workflow import context, decisions, detail


def experiment(service, db, e):
    record = one(db, "SELECT archived FROM experiments WHERE id=?", (e,))
    nodes = [
        {"node_id": f"N{r['k']}", "round": r["k"], "ref": r["ref"]}
        for r in db.execute("SELECT k,ref FROM nodes WHERE exp=? ORDER BY k", (e,))
    ]
    rounds = [
        dict(r)
        for r in db.execute(
            "SELECT k,state,deadline,affected,paused,chosen FROM rounds WHERE exp=? ORDER BY k", (e,)
        )
    ]
    branches = [
        dict(r)
        for r in db.execute("SELECT k,label,author,action FROM branches WHERE exp=? ORDER BY k,rowid", (e,))
    ]
    if record["archived"]:
        events = service.events(db, e)
        selected = {r["round"]: r["payload"]["selected"] for r in events if r["event"] == "next_node_chosen"}
        for r in events:
            if r["event"] == "plan_parsed":
                branches.append({"k": r["round"], "label": "A", "author": "llm", "action": "train"})
            if r["event"] in ("human_decision", "additional_human_decision"):
                p = r["payload"]
                branches.append(
                    {
                        "k": r["round"],
                        "label": p.get("label", "B"),
                        "author": p.get("author", "human"),
                        "action": p["action"],
                    }
                )
        rounds = [
            {
                "k": k,
                "state": "ARCHIVED",
                "chosen": selected.get(k),
                "affected": any(r["event"] == "peek" and r["round"] == k for r in events),
            }
            for k in sorted({r["round"] for r in events if r["event"] == "prompt_sent"})
        ]
    end = db.execute(
        "SELECT payload FROM audit_log WHERE exp=? AND event='experiment_ended' ORDER BY id DESC LIMIT 1",
        (e,),
    ).fetchone()
    return {
        "id": e,
        "archived": bool(record["archived"]),
        "ended": json.loads(end[0])["reason"] if end else None,
        "nodes": nodes,
        "rounds": rounds,
        "branches": branches,
    }


def round_view(service, db, e, k, actor):
    public = [r for r in service.events(db, e) if r["round"] == k]
    if one(db, "SELECT archived FROM experiments WHERE id=?", (e,))[0]:
        return {
            "state": "ARCHIVED",
            "affected": any(r["event"] == "peek" for r in public),
            "node": json.loads(one(db, "SELECT meta FROM nodes WHERE exp=? AND k=?", (e, k))[0]),
            "events": public,
        }
    ctx = context(db, e, k)
    model = next((r["payload"]["proposal"] for r in public if r["event"] == "plan_parsed"), None)
    rows = decisions(db, e, k)
    visible = [detail(r, model["plan"]) for r in rows if r["locked"] or r["author"] == actor]
    branches = [
        dict(r)
        for r in db.execute(
            "SELECT b.label,b.author,b.action,s.commitment FROM branches b LEFT JOIN sealed_scores s USING(exp,k,label) WHERE b.exp=? AND b.k=? ORDER BY b.rowid",
            (e, k),
        )
    ]
    return {
        "round": k,
        "state": ctx["state"],
        "node": ctx["meta"],
        "policy": ctx["config"]["next_node_policy"],
        "settings": ctx["settings"],
        "paused": bool(ctx["paused"]),
        "affected": bool(ctx["affected"]),
        "deadline": ctx["deadline"],
        "model": model,
        "plans": visible,
        "submitted": [r["author"] for r in rows],
        "branches": branches,
        "result": json.loads(ctx["result"]) if ctx["result"] else None,
        "chosen": ctx["chosen"],
        "votes": [
            dict(r) for r in db.execute("SELECT voter,choice,kind FROM votes WHERE exp=? AND k=?", (e, k))
        ],
        "comments": [
            dict(r)
            for r in db.execute(
                "SELECT author,target,parameter,body,ts FROM comments WHERE exp=? AND k=? ORDER BY id", (e, k)
            )
        ],
        "events": public,
    }


def home(db, actor):
    todo = []
    for r in db.execute(
        "SELECT r.exp,r.k,r.deadline,r.paused,x.settings FROM rounds r JOIN experiments x ON x.id=r.exp WHERE r.state='AWAITING_DECISIONS' ORDER BY r.deadline"
    ):
        if actor in json.loads(r["settings"])["members"]:
            mine = db.execute(
                "SELECT 1 FROM decisions WHERE exp=? AND k=? AND author=?", (r["exp"], r["k"], actor)
            ).fetchone()
            todo.append(
                {
                    "exp": r["exp"],
                    "round": r["k"],
                    "deadline": r["deadline"],
                    "paused": bool(r["paused"]),
                    "submitted": bool(mine),
                }
            )
    return {
        "user": actor,
        "experiments": [r[0] for r in db.execute("SELECT id FROM experiments ORDER BY id")],
        "todo": todo,
        "notifications": [
            dict(r) for r in db.execute("SELECT id,exp,k,kind FROM notifications ORDER BY id DESC LIMIT 50")
        ],
    }
