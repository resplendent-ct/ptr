from rsi.storage import Journal, read

from .store import dump


def import_run(service, db, e, actor):
    root = service.path(e)
    events = Journal(root).events
    service.register(db, e, actor, {}, archive=True)
    revealed = set()
    locked = set()
    legacy = not any(v["event"] == "state_changed" for v in events)
    safe = {
        "prompt_sent",
        "llm_response_raw",
        "plan_parsed",
        "plan_rejected",
        "node_saved",
        "score_sealed",
        "rollback_done",
    }
    published = {"comparison", "next_node_chosen", "round_complete"}
    after_lock = {
        "decision_locked",
        "human_decision",
        "additional_human_decision",
        "comment_added",
        "vote_cast",
        "ballot_result",
    }
    for r in events:
        kind, k = r["event"], r["round"]
        if kind == "node_saved":
            n = int(r["node_id"][1:])
            if n > 1 and n - 1 in revealed:
                node = read(root / f"nodes/N{n}/node.json")
                ref = r["payload"].get("ref", f"nodes/N{n}/state")
                db.execute("INSERT INTO nodes VALUES(?,?,?,?)", (e, n, dump(node), ref))
                service.log(db, e, k, actor, kind, r.get("branch"), **(r["payload"] | {"source_ts": r["ts"]}))
            continue
        if kind == "score_revealed":
            revealed.add(k)
        elif kind == "state_changed" and r["payload"].get("state") == "DECISIONS_LOCKED":
            locked.add(k)
        elif kind == "human_decision" and legacy:
            # A submitted single-user CLI decision was final immediately.
            locked.add(k)
        elif (
            kind not in safe
            and kind
            not in (
                "peek",
                "train_started",
                "train_finished",
                "experiment_ended",
                "state_changed",
                "decision_submitted",
                "window_expired",
                "lease_claimed",
                "lease_reclaimed",
                "window_reopened",
                "model_dispatched",
                "model_redelivery",
                "worker_failure",
                "score_sealed",
                "budget_exhausted",
            )
            and not (k in revealed and kind in published)
            and not (k in locked and kind in after_lock)
        ):
            continue
        if k not in revealed and kind == "plan_rejected" and r.get("branch"):
            continue
        service.log(
            db,
            e,
            k,
            actor,
            kind,
            r.get("branch"),
            **(r["payload"] | {"source_ts": r["ts"], "source_actor": r.get("actor")}),
        )
    service.log(db, e, 0, actor, "legacy_imported", revealed_rounds=sorted(revealed))
