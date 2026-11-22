import contextlib
import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from cryptography.fernet import Fernet

from rsi import experiment
from rsi.cli import main
from rsi.config import V9, configuration
from rsi.planning import gateway
from rsi.storage import Journal, read


class Boundaries(unittest.TestCase):
    def test_gateway_receipt(self):
        body = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "thinking", "text": "public provider block"},
                            {"type": "text", "text": "final"},
                        ]
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 21},
            "id": "receipt",
        }
        prompt = [{"role": "user", "content": "exact request"}]
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as transport:
            reply = gateway(
                "http://localhost/mock", "fixture", prompt, {"seconds": 5, "output_tokens": 30}, "id-1"
            )
        self.assertEqual(json.loads(transport.call_args.args[0].data)["messages"], prompt)
        self.assertEqual(reply["thinking"], [body["choices"][0]["message"]["content"][0]])
        self.assertEqual(reply["usage"], body["usage"])
        self.assertEqual(reply["content"], "final")

    def test_resume_unpublished_initial_baseline(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "init"
            c = configuration(None, True)
            c["rounds"] = 1
            with (
                patch.object(experiment, "_build", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                experiment.initialize(root, c)
            self.assertEqual(main(["status", "init", "--runs", tmp]), 0)
            self.assertEqual(main(["resume", "init", "--runs", tmp, "--auto-human", "skip"]), 0)
            self.assertEqual(sum(e["event"] == "score_revealed" for e in Journal(root).events), 1)

    def test_explicit_round_budget(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "budget"
            c = configuration(None, True)
            c["budget"]["round_steps"] = 1
            experiment.initialize(root, c)
            experiment.Experiment(root, automatic="adopt").run()
            events = Journal(root).events
            self.assertEqual(events[-1]["payload"]["reason"], "round_budget")
            self.assertFalse(any(e["event"] == "train_started" for e in events))

    def test_atomic_branch_published_before_event(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "publish"
            c = configuration(None, True)
            c["rounds"] = 1
            experiment.initialize(root, c)
            append = Journal.append

            def interrupted(j, k, kind, node, branch=None, **payload):
                if kind == "train_finished":
                    raise KeyboardInterrupt
                return append(j, k, kind, node, branch, **payload)

            with patch.object(Journal, "append", interrupted), self.assertRaises(KeyboardInterrupt):
                experiment.Experiment(root, automatic="skip").run()
            self.assertTrue((root / "branches/1-A/receipt.json").is_file())
            with patch.object(experiment, "compute", side_effect=AssertionError("duplicate training")):
                experiment.Experiment(root, automatic="skip").run()
            self.assertEqual(sum(e["event"] == "score_revealed" for e in Journal(root).events), 1)

    def test_real_regression_backends(self):
        import sys

        sys.path.insert(0, str(V9))
        try:
            from harness_b_router_v17.model import Model as B
            from harness_c_v6.model import Model as C
            from input_schema import flatten
        finally:
            sys.path.pop(0)
        with (
            TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, RSI_SEAL_KEY=Fernet.generate_key().decode()),
        ):
            for task, model in (("B", B), ("C", C)):
                with self.subTest(task=task):
                    src = Path(tmp) / task
                    (src / "public").mkdir(parents=True)
                    rows = []
                    for i in range(8):
                        inputs = {
                            "settings": [i * j / 7 for j in range(3)],
                            "sensors": [i + j for j in range(21)],
                        }
                        rows.append({"id": str(i), "inputs": inputs, "answer": 10 + i})
                    paths = flatten(rows[0]["inputs"])[0]
                    x = np.array([flatten(row["inputs"])[1] for row in rows])
                    model("regression", paths, [], x, np.arange(8.0) + 10, batch_size=4).save(
                        src / "checkpoint.npz"
                    )
                    for split in ("train", "validation"):
                        (src / "public" / (split + ".jsonl")).write_text(
                            "\n".join(json.dumps(row | {"id": split + row["id"]}) for row in rows)
                        )
                    c = configuration(None, True)
                    c.update(backend="ptr", task=task, dataset=str(src), rounds=1, seeds=[29])
                    root = Path(tmp) / ("trial" + task)
                    experiment.initialize(root, c)
                    experiment.Experiment(root, ask=lambda _: "adopt").run()
                    self.assertEqual(Journal(root).events[-1]["payload"]["reason"], "max_rounds")
                    a, b = [read(root / "branches" / f"1-{branch}" / "receipt.json") for branch in ("A", "B")]
                    self.assertEqual(a["files"], b["files"])
                    self.assertEqual(a["steps"], [2])
