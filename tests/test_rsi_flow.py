import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsi import planning
from rsi.audit import audit
from rsi.cli import main
from rsi.config import ROOT, V9, configuration
from rsi.experiment import Experiment, initialize, inspect_node, key_for
from rsi.storage import Journal, read, tree, unseal


class Flow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.root = self.folder / "trial"
        self.c = configuration(None, True)
        self.c["rounds"] = 1
        self.output = io.StringIO()
        capture = contextlib.redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def events(self, kind):
        return [e for e in Journal(self.root).events if e["event"] == kind]

    def test_blind_rollback_tamper_and_audit(self):
        initialize(self.root, self.c)

        def interrupt(_):
            raise EOFError

        with self.assertRaises(EOFError):
            Experiment(self.root, ask=interrupt).run()
        node = inspect_node(self.root, 1, Journal(self.root))
        rolled = self.events("rollback_done")[0]["payload"]
        self.assertEqual(tree(self.root / "work" / rolled["workspace"]), node["files"])
        sealed = self.events("score_sealed")[0]["payload"]
        path = self.root / "sealed" / sealed["path"]
        scores = unseal(path, key_for(self.root), sealed["commitment"])["scores"]
        before = self.output.getvalue()
        self.assertFalse(self.events("score_revealed"))
        (self.root / "terminal.log").write_text(before, encoding="utf-8")
        for score in scores:
            self.assertNotIn(str(score), before)
        audit(self.root, Journal(self.root).events, 1, scores, node)
        (self.root / "rogue.log").write_text(str(scores[1]))
        with self.assertRaisesRegex(ValueError, "leak"):
            Experiment(self.root, automatic="skip").run()
        self.assertFalse(self.events("score_revealed"))
        (self.root / "rogue.log").unlink()
        path.write_bytes(path.read_bytes()[5:])
        with self.assertRaisesRegex(ValueError, "verification"):
            Experiment(self.root, automatic="skip").run()
        self.assertFalse(self.events("score_revealed"))

    def test_retry_diff_and_budget(self):
        initialize(self.root, self.c)
        real = planning.call
        attempts = []

        def driver(*args):
            receipt = real(*args)
            attempts.append(args[1])
            if len(attempts) == 1:
                value = json.loads(receipt["content"])
                value["plan"]["changes"][0]["path"] = "validation.jsonl"
                receipt["content"] = json.dumps(value)
            return receipt

        answers = iter(["edit", '{"changes":[]}'])
        with patch.object(planning, "call", driver):
            Experiment(self.root, ask=lambda _: next(answers)).run()
        self.assertEqual(len(attempts), 2)
        self.assertIn("Forbidden", attempts[-1][-1]["content"])
        self.assertEqual(len(self.events("plan_rejected")), 1)
        self.assertTrue(self.events("human_decision")[0]["payload"]["diff"])
        a, b = (e["payload"] for e in self.events("train_started"))
        for attr in ("parent_sha256", "seeds", "budget"):
            self.assertEqual(a[attr], b[attr])
        self.assertEqual([e["payload"]["steps"] for e in self.events("train_finished")], [[128] * 3] * 2)

    def test_timeout_rolls_back(self):
        initialize(self.root, self.c)
        with patch("rsi.experiment.compute", side_effect=subprocess.TimeoutExpired("private worker", 1)):
            Experiment(self.root, automatic="adopt").run()
        rolled = self.events("rollback_done")[0]["payload"]
        self.assertEqual(
            tree(self.root / "work" / rolled["workspace"]), read(self.root / "nodes/N1/node.json")["files"]
        )
        self.assertEqual(self.events("experiment_ended")[0]["payload"]["reason"], "training_failure")
        self.assertFalse(self.events("score_revealed"))

    def test_three_round_cli_and_reports(self):
        self.assertEqual(
            main(["run", "trial", "--runs", str(self.folder), "--dry-run", "--auto-human", "adopt"]), 0
        )
        self.assertEqual(main(["status", "trial", "--runs", str(self.folder)]), 0)
        reveals = self.events("score_revealed")
        self.assertEqual(len(reveals), 3)
        for event in reveals:
            self.assertEqual(event["payload"]["A"]["scores"], event["payload"]["B"]["scores"])
        self.assertEqual(len(list((self.root / "charts").glob("*.png"))), 5)
        html = (self.root / "report.html").read_text(encoding="utf-8")
        self.assertEqual(html.count("data:image/png;base64,"), 5)
        self.assertIn("human_decision", (self.root / "report.md").read_text(encoding="utf-8"))
        original = (self.root / "events.jsonl").read_bytes()
        self.assertEqual(main(["resume", "trial", "--runs", str(self.folder)]), 0)
        self.assertEqual(original, (self.root / "events.jsonl").read_bytes())

    def test_hard_exit_then_cli_resume_at_each_event(self):
        initialize(self.root, self.c)
        # One process death per distinct event and branch, including after a durable reveal.
        program = """
import os, sys
from pathlib import Path
from rsi.cli import main
from rsi.storage import Journal
original=Journal.append
def interrupt(self,k,kind,node,branch=None,**data):
    result=original(self,k,kind,node,branch,**data)
    marker=Path(sys.argv[1])/(kind+str(branch)+node)
    if not marker.exists():
        marker.touch()
        os._exit(71)
    return result
Journal.append=interrupt
raise SystemExit(main(['resume','trial','--auto-human','adopt','--runs',sys.argv[1]]))
"""
        for _ in range(35):
            result = subprocess.run(
                [sys.executable, "-c", program, str(self.folder)],
                cwd=ROOT,
                capture_output=True,
                timeout=90,
                check=False,
            )
            if result.returncode == 0:
                break
            self.assertEqual(result.returncode, 71, result.stderr)
        else:
            self.fail("Resume did not finish")
        for kind in (
            "prompt_sent",
            "llm_response_raw",
            "plan_parsed",
            "rollback_done",
            "human_decision",
            "score_revealed",
            "comparison",
            "next_node_chosen",
            "round_complete",
            "experiment_ended",
        ):
            self.assertEqual(len(self.events(kind)), 1, kind)
        for kind in ("train_finished", "score_sealed", "node_saved"):
            self.assertEqual(len(self.events(kind)), 2, kind)
        self.assertEqual(len(list((self.root / "charts").glob("*.png"))), 5)

    def test_parent_killed_mid_worker(self):
        import time

        initialize(self.root, self.c)
        ready, release, done = (self.folder / name for name in ("ready", "release", "done"))
        # Delay the trusted mock after it has actually modified one seed's working checkpoint.
        worker = """
import os, time
from pathlib import Path
from rsi import worker
original = worker.mock
def paused(*args):
    result = original(*args)
    Path(os.environ["RSI_TEST_READY"]).touch()
    for _ in range(300):
        if Path(os.environ["RSI_TEST_RELEASE"]).exists():
            break
        time.sleep(.05)
    return result
worker.mock = paused
try:
    worker.main()
finally:
    Path(os.environ["RSI_TEST_DONE"]).touch()
"""
        coordinator = """
import os, sys
from rsi.cli import main
from rsi import experiment
original = experiment.subprocess.run
def substitute(argv, **kwargs):
    if argv[1:] == ["-m", "rsi.worker"]:
        argv = [sys.executable, "-c", os.environ["RSI_TEST_WORKER"]]
    return original(argv, **kwargs)
experiment.subprocess.run = substitute
raise SystemExit(main(["resume","trial","--runs",sys.argv[1],"--auto-human","skip"]))
"""
        env = os.environ | {
            "RSI_TEST_WORKER": worker,
            "RSI_TEST_READY": str(ready),
            "RSI_TEST_RELEASE": str(release),
            "RSI_TEST_DONE": str(done),
        }

        def wait_for(path):
            deadline = time.monotonic() + 20
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(path.exists(), path.name)

        with subprocess.Popen(
            [sys.executable, "-c", coordinator, str(self.folder)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            try:
                wait_for(ready)
                process.kill()
                process.wait(timeout=10)
            finally:
                release.touch()
        wait_for(done)
        baseline = read(self.root / "nodes/N1/node.json")
        self.assertEqual(tree(self.root / "nodes/N1/state"), baseline["files"])
        self.assertEqual(main(["resume", "trial", "--runs", str(self.folder), "--auto-human", "skip"]), 0)
        self.assertEqual(len(self.events("score_revealed")), 1)
        self.assertEqual(len(self.events("train_started")), 2)

    def test_real_v9_cpu_on_synthetic_rows(self):
        import numpy as np
        from cryptography.fernet import Fernet

        sys.path.insert(0, str(V9))
        try:
            from input_schema import flatten
            from trial_a.model import Model
        finally:
            sys.path.pop(0)
        src = self.folder / "dataset"
        (src / "public").mkdir(parents=True)
        x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = np.array([0, 0, 1, 1])
        m = Model("classification", flatten({"x": 0})[0], ["low", "high"], x, y, batch_size=2)
        m.save(src / "checkpoint.npz")
        for split in ("train", "validation"):
            rows = [
                {"id": f"{split}{i}", "inputs": {"x": float(v[0])}, "answer": m.meta["classes"][y[i]]}
                for i, v in enumerate(x)
            ]
            (src / "public" / (split + ".jsonl")).write_text("\n".join(map(json.dumps, rows)))
        self.c.update(backend="ptr", dataset=str(src), seeds=[11, 29])
        with patch.dict(os.environ, RSI_SEAL_KEY=Fernet.generate_key().decode()):
            initialize(self.root, self.c)
            Experiment(self.root, ask=lambda _: "adopt").run()
        a, b = (e["payload"] for e in self.events("train_finished"))
        self.assertEqual(a["files"], b["files"])
        self.assertEqual(a["steps"], [2, 2])
        self.assertEqual(len(self.events("score_revealed")), 1)
