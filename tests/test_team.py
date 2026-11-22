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
        self.assertEqual(self.req("POST",self.base,json={"import":True}).status_code,200)
        self.assertIsNone(self.job())
        self.assertIn("legacy_imported", self.req("GET",self.base+"/events.jsonl").text)
