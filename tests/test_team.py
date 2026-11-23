import concurrent.futures
import io
import json
import logging
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from rsi.config import configuration
from rsi.experiment import initialize
from rsi.team import exports, ops
from rsi.team.api import create_app
from rsi.team.jobs import calculate
from rsi.team.service import Service


class TeamTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.key = Fernet.generate_key()
        self.now = 10000
        self.s = Service(self.root / "db", self.root / "runs", self.key, lambda: self.now)
        self.http = TestClient(create_app(self.s, "machine", False))
        self.addCleanup(self.http.close)
        self.tokens = {n: self.s.add_user(n) for n in ("alice", "bob", "chen")}
        self.tokens["worker"] = "machine"
        self.base = "/api/experiments/demo"
        self.cfg = configuration(None, True)
        self.cfg["seeds"] = [11, 29]
        self.cfg["budget"]["steps"] = 8
        initialize(self.s.path("demo"), self.cfg)

    def req(self, method, path, actor="alice", **kwargs):
        return self.http.request(
            method, path, headers={"Authorization": "Bearer " + self.tokens[actor]}, **kwargs
        )

    def register(self, **settings):
        r = self.req("POST", self.base, json={"settings": settings})
        self.assertEqual(r.status_code, 200, r.text)

    def job(self):
        return self.req("POST", "/api/worker/claim", "worker", json={"worker": "cpu"}).json()["job"]

    def complete(self, job):
        data = {"job": job["id"], "lease": job["lease"], "result": calculate(job, self.s.artifacts, self.key)}
        for _ in range(2):
            r = self.req("POST", "/api/worker/report", "worker", json=data)
            self.assertEqual(r.status_code, 200, r.text)
        return data

    def test_claim_recovery(self):
        self.register()
        old = self.job()
        self.assertIsNone(self.job())
        self.now += 61
        new = self.job()
        self.assertEqual(old["id"], new["id"])
        self.assertNotEqual(old["lease"], new["lease"])
        r = self.req(
            "POST", "/api/worker/heartbeat", "worker", json={"job": old["id"], "lease": old["lease"]}
        )
        self.assertEqual(r.status_code, 409)
        self.complete(new)
        self.complete(self.job())
        self.assertIsNone(self.job())
        data = self.req("GET", self.base + "/events.jsonl").text
        self.assertEqual(data.count('"event": "score_sealed"'), 1)
        self.assertEqual(self.req("GET", "/api/audit/verify").status_code, 200)

    def test_metadata_import(self):
        self.assertIn("RSI", self.http.get("/").text)
        self.assertEqual(self.http.get("/api/home").status_code, 401)
        self.assertEqual(self.http.get("/api/stream").status_code, 401)
        self.assertEqual(self.http.get("/assets/schema.sql").status_code, 404)
        self.assertEqual(self.http.get("/assets/team.js").status_code, 200)
        self.assertEqual(self.req("POST", self.base, json={"import": True}).status_code, 200)
        self.assertIsNone(self.job())
        self.assertIn("legacy_imported", self.req("GET", self.base + "/events.jsonl").text)

    def window(self, **settings):
        self.register(**settings)
        self.complete(self.job())
        return self.complete(self.job())

    def act(self, action, actor="alice", k=1, **body):
        return self.req("POST", f"{self.base}/rounds/{k}/{action}", actor, json=body)

    def test_isolation_peek_and_concurrency(self):
        receipt = self.window()
        score = json.loads(Fernet(self.key).decrypt(receipt["result"]["cipher"]))["scores"][0]
        plan = {"changes": [{"path": "learning_rate", "from": 0.001, "to": 0.0087654321}]}
        self.assertEqual(self.act("decision", action_ignored=True).status_code, 400)

        def submit(actor, action, **extra):
            return self.req("POST", self.base + "/rounds/1/decision", actor, json={"action": action, **extra})

        self.assertEqual(submit("bob", "rewrite", plan=plan).status_code, 200)
        for endpoint in (
            "/api/home",
            self.base,
            self.base + "/events.jsonl",
            self.base + "/rounds/1",
            "/api/audit/verify",
        ):
            body = self.req("GET", endpoint).text
            self.assertNotIn(str(score), body)
            self.assertNotIn("0.0087654321", body)
        self.assertEqual(self.act("reveal").status_code, 409)
        self.assertEqual(self.act("peek", kind="plan", target="bob").status_code, 409)
        self.assertEqual(self.act("peek", kind="plan", target="bob", confirm=True).json()["value"], plan)
        self.assertEqual(self.act("peek", kind="score", target="A", confirm=True).json()["value"][0], score)
        self.assertNotIn(str(score), self.req("GET", self.base + "/events.jsonl").text)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            outcomes = list(pool.map(lambda n: submit(n, "skip").status_code, ("alice", "chen")))
        self.assertEqual(outcomes, [200, 200])
        view = self.req("GET", self.base + "/rounds/1").json()
        self.assertTrue(view["affected"])
        self.assertEqual(view["state"], "DECISIONS_LOCKED")
        self.assertEqual(len(view["plans"]), 3)
        for who in self.tokens.keys() - {"worker"}:
            self.assertEqual(self.act("vote", who, choice="bob").status_code, 200)
        self.complete(self.job())
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a, b = pool.map(lambda n: self.act("reveal", n).json(), ("bob", "chen"))
        self.assertEqual(a, b)
        self.assertTrue(a["verified"])
        events = self.req("GET", self.base + "/events.jsonl").text
        self.assertEqual(events.count('"event": "score_revealed"'), 1)
        self.assertEqual(events.count('"event": "peek"'), 2)

    def test_timeout_pause_and_audit_tamper(self):
        self.window(window_seconds=3)
        self.now += 4
        self.s.maintain()
        self.assertTrue(self.req("GET", self.base + "/rounds/1").json()["paused"])
        self.assertEqual(self.act("reopen", "chen").status_code, 200)
        with self.assertRaises(sqlite3.IntegrityError), self.s.tx() as db:
            db.execute("UPDATE audit_log SET actor='tampered' WHERE id=1")
        with self.s.tx() as db:
            db.execute("DROP TRIGGER audit_no_update")
            db.execute("UPDATE audit_log SET actor='tampered' WHERE id=1")
        self.assertEqual(self.req("GET", "/api/audit/verify").status_code, 409)

    def test_timeout_skip_and_commitment_tamper(self):
        self.window(on_timeout="skip", window_seconds=3)
        self.now += 4
        self.s.maintain()
        self.assertEqual(self.req("GET", self.base + "/rounds/1").json()["state"], "REVEALABLE")
        with self.s.tx() as db:
            db.execute("DROP TRIGGER seal_no_update")
            db.execute("UPDATE sealed_scores SET commitment=?", ("0" * 64,))
        self.assertEqual(self.act("reveal").status_code, 409)
        self.assertNotIn("score_revealed", self.req("GET", self.base + "/events.jsonl").text)

    def test_public_surfaces_and_export(self):
        with self.assertLogs(level=logging.INFO) as logs:
            receipt = self.window()
            secret = str(json.loads(Fernet(self.key).decrypt(receipt["result"]["cipher"]))["scores"][0])
            private = "0.0087654321"
            plan = {"changes": [{"path": "learning_rate", "from": 0.001, "to": float(private)}]}
            self.req(
                "POST", self.base + "/rounds/1/decision", "bob", json={"action": "edit", "plan": plan}
            ).raise_for_status()
            self.assertEqual(
                self.act("comment", target="bob", parameter="", body="premature").status_code, 409
            )
            for actor in ("alice", "chen", "bob"):
                for endpoint in (
                    "/",
                    "/assets/team.js",
                    "/assets/team.css",
                    "/api/home",
                    "/api/ops",
                    self.base,
                    self.base + "/events.jsonl",
                    "/api/audit/verify",
                    self.base + "/rounds/1",
                ):
                    body = self.req("GET", endpoint, actor).text
                    self.assertNotIn(secret, body)
                    if actor != "bob" or not endpoint.endswith("/rounds/1"):
                        self.assertNotIn(private, body)
                for endpoint in ("claim", "report", "heartbeat"):
                    self.assertEqual(
                        self.req("POST", "/api/worker/" + endpoint, actor, json={}).status_code, 401
                    )
            zipdata = self.req("GET", self.base + "/export.zip").content
            exported = [
                json.loads(line) for line in self.req("GET", self.base + "/events.jsonl").text.splitlines()
            ]
            self.assertEqual((exported[-1]["event"], exported[-1]["actor"]), ("archive_exported", "alice"))
            with ZipFile(io.BytesIO(zipdata)) as archive:
                for name in archive.namelist():
                    if not name.endswith(".png"):
                        body = archive.read(name).decode()
                        self.assertNotIn(private, body)
                        self.assertNotIn(secret, body)
            html = self.req("GET", self.base + "/report.html").text
            self.assertNotIn(secret, html)
            self.assertNotIn(private, html)
            exports.publish_events(self.s)
            with (self.s.path("demo") / "collab/events.jsonl").open("ab") as f:
                f.write(b"partial")
            exports.publish_events(self.s)
            journal = (self.s.path("demo") / "collab/events.jsonl").read_text(encoding="utf8")
            self.assertNotIn(secret, journal)
            self.assertNotIn(private, journal)
            self.assertNotIn("partial", journal)
        self.assertNotIn(secret, str(logs.output))
        self.assertNotIn(private, str(logs.output))

    def test_three_member_three_rounds(self):
        import yaml

        cfgfile = self.s.path("demo") / "config.snapshot.yaml"
        cfg = yaml.safe_load(cfgfile.read_bytes())
        cfg["next_node_policy"] = "ask"
        cfgfile.write_text(yaml.safe_dump(cfg), encoding="utf8")
        # Keep the baseline snapshot coupled to the exact registered configuration.
        from rsi.storage import digest, encoded, read

        meta = self.s.path("demo") / "nodes/N1/node.json"
        meta.write_bytes(encoded(read(meta) | {"config_sha256": digest(cfgfile.read_bytes())}))
        self.register(window_seconds=30, on_timeout="adopt_llm")
        evidence = []
        for k in range(1, 4):
            self.complete(self.job())
            job = self.job()
            if k == 1:
                # Crash after durable publication and before report. Another worker resumes the same receipt.
                before = calculate(job, self.s.artifacts, self.key)
                self.now += 61
                job = self.job()
                self.assertEqual(calculate(job, self.s.artifacts, self.key), before)
            self.complete(job)
            round_url = f"{self.base}/rounds/{k}"
            configuration = self.req("GET", round_url).json()
            start = configuration["node"]["parameters"]["learning_rate"]
            if k == 2:
                self.now += 31
                self.s.maintain()
            else:
                if k == 3:
                    self.act("peek", "chen", k, kind="score", target="A", confirm=True).raise_for_status()
                for who, action in (("alice", "edit"), ("bob", "adopt"), ("chen", "skip")):
                    plan = {"changes": [{"path": "learning_rate", "from": start, "to": 0.008}]}
                    self.req(
                        "POST", round_url + "/decision", who, json={"action": action, "plan": plan}
                    ).raise_for_status()
                self.act(
                    "comment",
                    "bob",
                    k,
                    target="alice",
                    parameter="learning_rate",
                    body="Compare the learning rate across matched seeds",
                ).raise_for_status()
                for who, choice in (("alice", "alice"), ("bob", "alice"), ("chen", "chen")):
                    self.act("vote", who, k, choice=choice).raise_for_status()
            while job := self.job():
                self.complete(job)
            result = self.act("reveal", "bob", k)
            self.assertEqual(result.status_code, 200, result.text)
            result = result.json()
            self.assertTrue(result["verified"])
            self.assertEqual(result["affected"], k == 3)
            for who in ("chen", "bob"):
                self.act("vote", who, k, kind="next", choice="B").raise_for_status()
                if who == "chen":
                    self.assertEqual(self.req("GET", round_url).json()["state"], "REVEALED")
            evidence.append(
                {
                    "round": k,
                    "authors": result["authors"],
                    "scores": {b: result["comparison"][b]["mean"] for b in ["baseline", *result["branches"]]},
                    "affected": result["affected"],
                    "chosen": "B",
                }
            )
        self.assertIsNone(self.job())
        exports.publish_events(self.s)
        exports.publish_finished(self.s)
        target = self.s.path("demo") / "collab"
        md = (target / "report.md").read_text(encoding="utf8")
        self.assertIn("纳入 2/3", md)
        self.assertIn("盲评受影响的轮次：3", md)
        self.assertEqual(len(list((target / "charts").glob("*.png"))), 6)
        self.assertEqual(
            (target / "report.html").read_text(encoding="utf8").count("data:image/png;base64,"), 6
        )
        journal = [json.loads(line) for line in (target / "events.jsonl").read_bytes().splitlines()]
        self.assertEqual(sum(e["event"] == "score_revealed" for e in journal), 3)
        self.assertTrue(any(e["event"] == "window_expired" for e in journal))
        self.assertTrue(any(e["event"] == "ballot_result" for e in journal))
        self.req("GET", "/api/audit/verify").raise_for_status()
        if os.environ.get("RSI_DEMO_OUTPUT"):
            destination = Path(os.environ["RSI_DEMO_OUTPUT"])
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "summary.json").write_bytes(encoded(evidence))
            (destination / "export.zip").write_bytes((target / "export.zip").read_bytes())
        archive_root = self.s.path("archived-demo")
        with ZipFile(target / "export.zip") as archive:
            archive.extractall(archive_root)
        self.req("POST", "/api/experiments/archived-demo", json={"import": True}).raise_for_status()
        archived = self.req("GET", "/api/experiments/archived-demo").json()
        self.assertEqual(len(archived["nodes"]), 4)
        self.assertTrue(archived["rounds"][2]["affected"])
        self.assertIn("纳入 2/3", self.req("GET", "/api/experiments/archived-demo/report.html").text)

    def test_optional_member_can_submit_without_closing_panel(self):
        self.window(members=["bob"], on_timeout="skip")
        self.req("POST", self.base + "/rounds/1/decision", "chen", json={"action": "skip"}).raise_for_status()
        self.assertEqual(self.req("GET", self.base + "/rounds/1").json()["state"], "AWAITING_DECISIONS")
        self.req("POST", self.base + "/rounds/1/decision", "bob", json={"action": "skip"}).raise_for_status()
        self.assertEqual(self.req("GET", self.base + "/rounds/1").json()["state"], "REVEALABLE")

    def test_worker_ops_delivery_and_budget(self):
        self.register()
        job = self.job()
        self.req("POST", "/api/ops/workers/cpu", "chen", json={"enabled": False}).raise_for_status()
        self.complete(job)
        self.assertIsNone(self.job())
        self.req("POST", "/api/ops/workers/cpu", "bob", json={"enabled": True}).raise_for_status()
        self.complete(self.job())
        send = Mock()
        with patch.dict(os.environ, RSI_TEAM_WEBHOOK="http://local.example/hook"):
            ops.deliver(self.s, send)
            ops.deliver(self.s, send)
        self.assertEqual(send.call_count, 1)
        self.assertEqual(
            set(send.call_args.kwargs["json"]), {"experiment", "round", "event", "notification_id"}
        )
        with self.s.tx() as db:
            db.execute("UPDATE worker_leases SET reserved_steps=100000")
        for n in ("alice", "bob", "chen"):
            self.req("POST", self.base + "/rounds/1/decision", n, json={"action": "adopt"}).raise_for_status()
        self.now += 3601
        self.s.maintain()
        self.assertIsNone(self.job())
        self.assertIn("budget_exhausted", self.req("GET", self.base + "/events.jsonl").text)
