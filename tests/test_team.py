import concurrent.futures
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from rsi.config import configuration
from rsi.experiment import initialize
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
        self.s = Service(self.root/"db", self.root/"runs", self.key, lambda:self.now)
        self.http = TestClient(create_app(self.s,"machine",False))
        self.addCleanup(self.http.close)
        self.tokens = {n:self.s.add_user(n) for n in ("alice","bob","chen")}
        self.tokens["worker"] = "machine"
        self.base = "/api/experiments/demo"
        self.cfg = configuration(None,True)
        self.cfg["seeds"] = [11,29]
        self.cfg["budget"]["steps"] = 8
        initialize(self.s.path("demo"),self.cfg)

    def req(self,method,path,actor="alice",**kwargs):
        return self.http.request(method,path,headers={"Authorization":"Bearer "+self.tokens[actor]},**kwargs)

    def register(self,**settings):
        r = self.req("POST",self.base,json={"settings":settings})
        self.assertEqual(r.status_code,200,r.text)

    def job(self):
        return self.req("POST","/api/worker/claim","worker",json={"worker":"cpu"}).json()["job"]

    def complete(self,job):
        data = dict(job=job["id"],lease=job["lease"],result=calculate(job,self.s.artifacts,self.key))
        for _ in range(2):
            r=self.req("POST","/api/worker/report","worker",json=data)
            self.assertEqual(r.status_code,200,r.text)
        return data

    def test_claim_recovery(self):
        self.register()
        old=self.job()
        self.assertIsNone(self.job())
        self.now += 61
        new=self.job()
        self.assertEqual(old["id"],new["id"])
        self.assertNotEqual(old["lease"],new["lease"])
        r=self.req("POST","/api/worker/heartbeat","worker",json={"job":old["id"],"lease":old["lease"]})
        self.assertEqual(r.status_code,409)
        self.complete(new)
        self.complete(self.job())
        self.assertIsNone(self.job())
        data=self.req("GET",self.base+"/events.jsonl").text
        self.assertEqual(data.count('"event": "score_sealed"'),1)
        self.assertEqual(self.req("GET","/api/audit/verify").status_code,200)

    def test_metadata_import(self):
        self.assertIn("RSI",self.http.get("/").text)
        self.assertEqual(self.http.get("/api/home").status_code,401)
        self.assertEqual(self.http.get("/api/stream").status_code,401)
        self.assertEqual(self.http.get("/assets/schema.sql").status_code,404)
        self.assertEqual(self.http.get("/assets/team.js").status_code,200)
        self.assertEqual(self.req("POST",self.base,json={"import":True}).status_code,200)
        self.assertIsNone(self.job())
        self.assertIn("legacy_imported", self.req("GET",self.base+"/events.jsonl").text)

    def window(self,**settings):
        self.register(**settings)
        self.complete(self.job())
        return self.complete(self.job())

    def act(self,action,actor="alice",k=1,**body):
        return self.req("POST",f"{self.base}/rounds/{k}/{action}",actor,json=body)

    def test_isolation_peek_and_concurrency(self):
        receipt=self.window()
        score=json.loads(Fernet(self.key).decrypt(receipt["result"]["cipher"]))["scores"][0]
        plan={"changes":[{"path":"learning_rate","from":0.001,"to":0.0087654321}]}
        self.assertEqual(self.act("decision",action_ignored=True).status_code,400)
        def submit(actor,action,**extra):
            return self.req("POST",self.base+"/rounds/1/decision",actor,json={"action":action,**extra})
        self.assertEqual(submit("bob","rewrite",plan=plan).status_code,200)
        for endpoint in ("/api/home",self.base,self.base+"/events.jsonl",self.base+"/rounds/1","/api/audit/verify"):
            body=self.req("GET",endpoint).text
            self.assertNotIn(str(score),body)
            self.assertNotIn("0.0087654321",body)
        self.assertEqual(self.act("reveal").status_code,409)
        self.assertEqual(self.act("peek",kind="plan",target="bob").status_code,409)
        self.assertEqual(self.act("peek",kind="plan",target="bob",confirm=True).json()["value"],plan)
        self.assertEqual(self.act("peek",kind="score",target="A",confirm=True).json()["value"][0],score)
        self.assertNotIn(str(score),self.req("GET",self.base+"/events.jsonl").text)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            outcomes=list(pool.map(lambda n:submit(n,"skip").status_code,("alice","chen")))
        self.assertEqual(outcomes,[200,200])
        view=self.req("GET",self.base+"/rounds/1").json()
        self.assertTrue(view["affected"])
        self.assertEqual(view["state"],"DECISIONS_LOCKED")
        self.assertEqual(len(view["plans"]),3)
        for who in self.tokens.keys()-{"worker"}:
            self.assertEqual(self.act("vote",who,choice="bob").status_code,200)
        self.complete(self.job())
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a,b=pool.map(lambda n:self.act("reveal",n).json(),("bob","chen"))
        self.assertEqual(a,b)
        self.assertTrue(a["verified"])
        events=self.req("GET",self.base+"/events.jsonl").text
        self.assertEqual(events.count('"event": "score_revealed"'),1)
        self.assertEqual(events.count('"event": "peek"'),2)

    def test_timeout_pause_and_audit_tamper(self):
        self.window(window_seconds=3)
        self.now+=4
        self.s.maintain()
        self.assertTrue(self.req("GET",self.base+"/rounds/1").json()["paused"])
        self.assertEqual(self.act("reopen","chen").status_code,200)
        with self.assertRaises(sqlite3.IntegrityError), self.s.tx() as db:
            db.execute("UPDATE audit_log SET actor='tampered' WHERE id=1")
        with self.s.tx() as db:
            db.execute("DROP TRIGGER audit_no_update")
            db.execute("UPDATE audit_log SET actor='tampered' WHERE id=1")
        self.assertEqual(self.req("GET","/api/audit/verify").status_code,409)

    def test_timeout_skip_and_commitment_tamper(self):
        self.window(on_timeout="skip",window_seconds=3)
        self.now+=4
        self.s.maintain()
        self.assertEqual(self.req("GET",self.base+"/rounds/1").json()["state"],"REVEALABLE")
        with self.s.tx() as db:
            db.execute("DROP TRIGGER seal_no_update")
            db.execute("UPDATE sealed_scores SET commitment=?",("0"*64,))
        self.assertEqual(self.act("reveal").status_code,409)
        self.assertNotIn("score_revealed",self.req("GET",self.base+"/events.jsonl").text)
