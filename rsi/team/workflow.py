"""All decisions, disclosures and transitions run inside a single store transaction."""

import difflib
import json
import math
import secrets

from cryptography.fernet import InvalidToken

from rsi import planning
from rsi.experiment import comparison
from rsi.metrics import guarded_choice, paired_bearing_effects, paired_diagnostics
from rsi.storage import digest, encoded

from .store import Conflict, dump, one, require


def context(db, e, k):
    row = one(
        db,
        "SELECT r.*,n.meta,n.ref,x.config,x.settings FROM rounds r JOIN nodes n USING(exp,k) JOIN experiments x ON x.id=r.exp WHERE r.exp=? AND r.k=?",
        (e, k),
    )
    return dict(row) | {f: json.loads(row[f]) for f in ("meta", "config", "settings")}


def plan_for(db, e, k, author):
    return json.loads(one(db, "SELECT body FROM plans WHERE exp=? AND k=? AND author=?", (e, k, author))[0])


def decisions(db, e, k):
    return [
        dict(r)
        for r in db.execute(
            "SELECT author,action,submitted,locked,body FROM decisions JOIN plans USING(exp,k,author) WHERE exp=? AND k=? ORDER BY submitted,decisions.rowid",
            (e, k),
        )
    ]


def detail(row, model):
    plan = json.loads(row["body"])

    def lines(x):
        return json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2).splitlines()

    return {
        "author": row["author"],
        "action": row["action"],
        "submitted": row["submitted"],
        "plan": plan,
        "diff": list(difflib.unified_diff(lines(model), lines(plan), "model", "human", lineterm="")),
    }


class Workflow:
    def submit(self, db, e, k, actor, action, plan=None):
        ctx = context(db, e, k)
        model = plan_for(db, e, k, "llm")
        require(action in ("adopt", "edit", "rewrite", "skip"), "Invalid decision action")
        if action == "adopt":
            plan = model
        elif action == "skip":
            plan = {"changes": []}
        elif action == "edit":
            require(isinstance(plan, dict), "Expected JSON merge patch")
            plan = model | plan
        existing = db.execute(
            "SELECT action,body FROM decisions JOIN plans USING(exp,k,author) WHERE exp=? AND k=? AND author=?",
            (e, k, actor),
        ).fetchone()
        if existing and tuple(existing) == (action, dump(plan)):
            return
        require(
            ctx["state"] == "AWAITING_DECISIONS" and not ctx["paused"] and self.clock() < ctx["deadline"],
            "Decision window is closed",
        )
        planning.apply(plan, ctx["meta"]["parameters"], ctx["config"]["mutable_space"])
        self.save_decision(db, e, k, actor, action, plan)
        submitted = {r["author"] for r in decisions(db, e, k)}
        if set(ctx["settings"]["members"]) <= submitted:
            self.lock(db, e, k, ctx)

    def save_decision(self, db, e, k, author, action, plan):
        db.execute(
            "INSERT INTO plans VALUES(?,?,?,?) ON CONFLICT(exp,k,author) DO UPDATE SET body=excluded.body",
            (e, k, author, dump(plan)),
        )
        db.execute(
            "INSERT INTO decisions VALUES(?,?,?,?,?,0) ON CONFLICT(exp,k,author) DO UPDATE SET action=excluded.action,submitted=excluded.submitted",
            (e, k, author, action, self.clock()),
        )
        revision = self.box.encrypt(encoded({"plan": plan, "action": action, "submitted": self.clock()}))
        db.execute(
            "INSERT INTO decision_revisions(exp,k,author,cipher) VALUES(?,?,?,?)", (e, k, author, revision)
        )
        self.log(db, e, k, author, "decision_submitted", revision_sha256=digest(revision))

    def lock(self, db, e, k, ctx):
        rows = decisions(db, e, k)
        model = plan_for(db, e, k, "llm")
        db.execute("UPDATE decisions SET locked=1 WHERE exp=? AND k=?", (e, k))
        self.state(db, e, k, "DECISIONS_LOCKED")
        for row in rows:
            revisions = [
                json.loads(self.box.decrypt(r[0]))
                for r in db.execute(
                    "SELECT cipher FROM decision_revisions WHERE exp=? AND k=? AND author=? ORDER BY id",
                    (e, k, row["author"]),
                )
            ]
            self.log(db, e, k, "system", "decision_locked", **detail(row, model), revisions=revisions)
        if len(rows) > ctx["settings"]["max_human_branches"]:
            db.execute(
                "UPDATE rounds SET deadline=? WHERE exp=? AND k=?",
                (self.clock() + ctx["settings"]["vote_seconds"], e, k),
            )
            self.notify(db, e, k, "ballot_open")
        else:
            self.shortlist(db, e, k, ctx)

    def shortlist(self, db, e, k, ctx):
        counts = dict(
            db.execute(
                "SELECT choice,count(*) FROM votes WHERE exp=? AND k=? AND kind='branch' GROUP BY choice",
                (e, k),
            )
        )
        candidates = decisions(db, e, k)
        # Stable sort preserves first submission order for simultaneous clock readings.
        by_name = ctx["settings"]["tie_break"] == "name"
        candidates.sort(
            key=lambda r: (-counts.get(r["author"], 0), r["author"] if by_name else r["submitted"])
        )
        chosen = candidates[: ctx["settings"]["max_human_branches"]]
        model = plan_for(db, e, k, "llm")
        self.log(db, e, k, "system", "ballot_result", selected=[r["author"] for r in chosen], votes=counts)
        for i, r in enumerate(chosen, 1):
            label = "B" if i == 1 else f"B{i}"
            self.queue(db, e, k, label, r["author"], r["action"])
            self.log(
                db,
                e,
                k,
                "system",
                "human_decision" if i == 1 else "additional_human_decision",
                **detail(r, model),
                label=label,
            )
        self.state(db, e, k, "BRANCH_B_RUNNING")
        self.ready(db, e, k)

    def tick(self, db):
        due = list(
            db.execute(
                "SELECT exp,k,state FROM rounds WHERE paused=0 AND deadline<=? AND state IN ('AWAITING_DECISIONS','DECISIONS_LOCKED')",
                (self.clock(),),
            )
        )
        for e, k, state in due:
            ctx = context(db, e, k)
            if state == "DECISIONS_LOCKED":
                self.shortlist(db, e, k, ctx)
                continue
            settings = ctx["settings"]
            count = sum(r["author"] in settings["members"] for r in decisions(db, e, k))
            strategy = settings["on_timeout"]
            self.log(
                db,
                e,
                k,
                "system",
                "window_expired",
                submissions=count,
                quorum=settings["quorum"],
                policy=strategy,
            )
            if count < settings["quorum"]:
                if strategy == "pause":
                    db.execute("UPDATE rounds SET paused=1 WHERE exp=? AND k=?", (e, k))
                    self.notify(db, e, k, "window_paused")
                    continue
                adopt = strategy == "adopt_llm"
                self.save_decision(
                    db,
                    e,
                    k,
                    "timeout",
                    "adopt" if adopt else "skip",
                    plan_for(db, e, k, "llm") if adopt else {"changes": []},
                )
            self.lock(db, e, k, ctx)

    def maintain(self):
        with self.tx() as db:
            self.tick(db)

    def reopen(self, db, e, k, actor):
        ctx = context(db, e, k)
        require(ctx["paused"] and ctx["state"] == "AWAITING_DECISIONS", "Window is not paused")
        self.log(db, e, k, actor, "window_reopened")
        self.open_window(db, e, k)

    def vote(self, db, e, k, actor, choice, kind="branch"):
        ctx = context(db, e, k)
        if kind == "next":
            require(
                ctx["state"] == "REVEALED" and ctx["config"]["next_node_policy"] == "ask",
                "No next-node ballot",
            )
            require(choice in json.loads(ctx["result"])["branches"], "Unknown branch")
        else:
            require(
                kind == "branch" and ctx["state"] == "DECISIONS_LOCKED" and self.clock() < ctx["deadline"],
                "No open branch ballot",
            )
            require(choice in [r["author"] for r in decisions(db, e, k)], "Unknown proposal")
        prior = db.execute(
            "SELECT choice FROM votes WHERE exp=? AND k=? AND kind=? AND voter=?", (e, k, kind, actor)
        ).fetchone()
        if prior and prior[0] == choice:
            return
        db.execute(
            "INSERT INTO votes VALUES(?,?,?,?,?) ON CONFLICT(exp,k,kind,voter) DO UPDATE SET choice=excluded.choice",
            (e, k, kind, actor, choice),
        )
        self.log(db, e, k, actor, "vote_cast", kind=kind, choice=choice)
        votes = [
            r[0] for r in db.execute("SELECT choice FROM votes WHERE exp=? AND k=? AND kind=?", (e, k, kind))
        ]
        n = db.execute("SELECT count(*) FROM users").fetchone()[0]
        if kind == "next" and votes.count(choice) > n // 2:
            self.advance(db, e, k, ctx, choice)
        elif kind == "branch" and len(votes) == n:
            self.shortlist(db, e, k, ctx)

    def unseal(self, db, e, k, label, seeds):
        row = one(
            db, "SELECT cipher,commitment FROM sealed_scores WHERE exp=? AND k=? AND label=?", (e, k, label)
        )
        try:
            record = json.loads(self.box.decrypt(row["cipher"]))
            raw = encoded({f: record[f] for f in ("scores", "metrics")})
            require(
                secrets.compare_digest(digest(raw + bytes.fromhex(record["nonce"])), row["commitment"]),
                "Commitment mismatch",
            )
            require(
                len(record["scores"]) == len(record["metrics"]) == len(seeds)
                and all(type(x) in (float, int) and math.isfinite(x) for x in record["scores"]),
                "Invalid score vector",
            )
        except (InvalidToken, ValueError, KeyError, TypeError):
            raise Conflict("Sealed score failed verification") from None
        return record

    def peek(self, db, e, k, actor, kind, target, confirm=False):
        require(confirm is True, "Explicit confirmation required")
        ctx = context(db, e, k)
        require(not ctx["result"], "Already revealed")
        if kind == "plan":
            require(
                actor != target
                and one(db, "SELECT locked FROM decisions WHERE exp=? AND k=? AND author=?", (e, k, target))[
                    0
                ]
                == 0,
                "No hidden plan",
            )
            value = plan_for(db, e, k, target)
        else:
            require(kind == "score", "Unknown peek target")
            value = self.unseal(db, e, k, target, ctx["meta"]["seeds"])["scores"]
        seq = self.log(db, e, k, actor, "peek", kind=kind, target=target)
        db.execute("INSERT INTO peek_events VALUES(?,?,?,?,?)", (seq, e, k, actor, target))
        return {"value": value, "audit_id": seq, "affected": True}

    def reveal(self, db, e, k, actor):
        ctx = context(db, e, k)
        if ctx["result"]:
            return json.loads(ctx["result"])
        require(ctx["state"] == "REVEALABLE", "Branches are incomplete")
        base = ctx["meta"]
        records = {}
        authors = {}
        for b in db.execute("SELECT * FROM branches WHERE exp=? AND k=? ORDER BY rowid", (e, k)):
            label = b["label"]
            records[label] = (
                {"scores": base["baseline"], "metrics": base["metrics"]}
                if b["action"] == "skip"
                else self.unseal(db, e, k, label, base["seeds"])
            )
            authors[label] = b["author"]
        comparisons = {}
        for label, r in records.items():
            if label == "A":
                continue
            pair = comparison([records["A"]["scores"], r["scores"]], base["baseline"])
            if base["metrics"]:
                pair["diagnostics"] = {
                    name: paired_diagnostics(base["metrics"], item["metrics"])
                    for name, item in (("A", records["A"]), ("B", r))
                }
                if ctx["config"]["backend"] == "ptr" and ctx["config"]["task"] == "B":
                    pair["bearing_comparison"] = paired_bearing_effects(records["A"]["metrics"], r["metrics"])
            comparisons[label] = pair
        stats = dict(comparisons["B"])
        stats.update({label: value["B"] for label, value in comparisons.items()})
        result = {
            "branches": records,
            "authors": authors,
            "comparison": stats,
            "pairs": comparisons,
            "verified": True,
            "affected": bool(ctx["affected"]),
        }
        db.execute("UPDATE rounds SET result=? WHERE exp=? AND k=?", (dump(result), e, k))
        self.state(db, e, k, "REVEALED")
        self.log(db, e, k, actor, "score_revealed", **records)
        self.log(
            db,
            e,
            k,
            actor,
            "comparison",
            **stats,
            pairs=comparisons,
            authors=authors,
            affected=result["affected"],
        )
        config = ctx["config"]
        policy = config["next_node_policy"]
        if policy != "ask":
            eligible = list(records)
            if policy == "llm":
                eligible = ["A"]
            elif policy == "human":
                eligible.remove("A")
            elif policy == "best_guarded":
                eligible = [
                    name
                    for name in eligible
                    if guarded_choice(config, base["metrics"], {"A": records[name], "B": records[name]})[
                        "selected"
                    ]
                    != "baseline"
                ]
            direction = 1 if config["backend"] == "mock" or config["task"] == "A" else -1
            choice = (
                max(eligible, key=lambda name: direction * stats[name]["mean"]) if eligible else "baseline"
            )
            self.advance(db, e, k, context(db, e, k), choice)
        return result

    def advance(self, db, e, k, ctx, chosen):
        c, node = ctx["config"], ctx["meta"]
        result = json.loads(ctx["result"])
        selected = db.execute(
            "SELECT * FROM branches WHERE exp=? AND k=? AND label=?", (e, k, chosen)
        ).fetchone()
        trained = selected and selected["action"] != "skip"
        next_meta = node.copy()
        ref = ctx["ref"]
        if trained:
            ref = selected["ref"]
            plan = plan_for(db, e, k, selected["author"])
            record = result["branches"][chosen]
            finished = json.loads(
                one(
                    db,
                    "SELECT payload FROM audit_log WHERE exp=? AND k=? AND event='train_finished' AND branch=?",
                    (e, k, chosen),
                )[0]
            )
            next_meta.update(
                files=json.loads(selected["files"]),
                parameters=planning.apply(plan, node["parameters"], c["mutable_space"]),
                baseline=record["scores"],
                metrics=record["metrics"],
                training_summary={"steps": finished["steps"], "loss": record.get("training_curve", [])},
            )
        legacy_choice = chosen if trained or chosen in ("B", "baseline") else "baseline"
        model = plan_for(db, e, k, "llm")
        history = {
            "round": k,
            "model": model,
            "human": [detail(r, model) for r in decisions(db, e, k)],
            "comparison": result["comparison"],
            "selected": chosen,
        }
        next_meta.update(node_id=f"N{k + 1}", history=node["history"] + [history])
        db.execute("INSERT INTO nodes VALUES(?,?,?,?)", (e, k + 1, dump(next_meta), ref))
        db.execute("UPDATE rounds SET chosen=? WHERE exp=? AND k=?", (chosen, e, k))
        self.log(
            db,
            e,
            k,
            "system",
            "next_node_chosen",
            selected=legacy_choice,
            team_branch=chosen,
            policy=c["next_node_policy"],
        )
        self.state(db, e, k, "NEXT_NODE_CHOSEN")
        self.log(
            db,
            e,
            k + 1,
            "system",
            "node_saved",
            files=next_meta["files"],
            sha256=digest(encoded(next_meta)),
            ref=ref,
        )
        self.log(db, e, k, "system", "round_complete", next_node=next_meta["node_id"])
        if k < c["rounds"]:
            self.new_round(db, e, k + 1)
        else:
            self.log(db, e, k, "system", "experiment_ended", reason="max_rounds")
