import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi.config import configuration
from rsi.worker import mock


class Worker(unittest.TestCase):
    def test_paired_repeat(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "state"

            def run(seed):
                p.write_text('{"w":0.2,"updates":0}')
                return mock(seed, p, {"learning_rate": 0.001}, True, {"steps": 32})

            self.assertEqual(run(11), run(11))
            self.assertNotEqual(run(11), run(12))

    def test_config_cannot_enable_eval_path(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "config"
            p.write_text(json.dumps({"mutable_space": {"eval": [0, 1]}, "parameters": {"eval": 0}}))
            with self.assertRaisesRegex(ValueError, "training parameters"):
                configuration(p, True)
