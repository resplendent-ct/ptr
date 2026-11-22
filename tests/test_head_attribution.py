import contextlib
import copy
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml
from cryptography.fernet import Fernet

from rsi import experiment
from rsi.config import ROOT, configuration
from rsi.decision_view import local_view
from rsi.metrics import (
    brief,
    paired_bearing_effects,
    paired_diagnostics,
    validation_metrics,
)
from rsi.storage import Journal, file_hash, read


class HeadAttribution(unittest.TestCase):
    @unittest.skipUnless((ROOT / "cpu-b-rul-20261110-v1/checkpoint.npz").exists(), "official B pack required")
    def test_inherited_head_switch_and_blind_bearing_comparison(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, RSI_SEAL_KEY=Fernet.generate_key().decode()),
        ):
            root = Path(tmp) / "study"
            c = configuration(ROOT / "rsi.b-head.yaml", False)
            c.update(seeds=[42], rounds=2, next_node_policy="llm")
            c["budget"].update(epochs=1, steps=55)
            experiment.initialize(root, c)
            experiment.Experiment(root, ask=lambda _: "skip").run()
            for k, weight in enumerate((0.25, 0.10), start=1):
                state = root / "nodes" / f"N{k + 1}" / "state/42.npz"
                with np.load(state, allow_pickle=False) as arrays:
                    head = json.loads(str(arrays["metadata"]))["source_polynomial"]
                self.assertEqual(
                    (head["steps"], head["max_strength"], head["strength"]), (k, weight, k * weight / 8)
                )
            events = Journal(root).events
            first = next(i for i, e in enumerate(events) if e["event"] == "score_revealed")
            self.assertNotIn("按单根轴承", local_view(root, c, events[:first]))
            self.assertIn("按单根轴承", local_view(root, c, events))

    @unittest.skipUnless((ROOT / "cpu-b-rul-20261110-v1/checkpoint.npz").exists(), "official B pack required")
    def test_shared_bearing_is_rejected_before_optimizer_update(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, RSI_SEAL_KEY=Fernet.generate_key().decode()),
        ):
            c = configuration(ROOT / "rsi.b-head.yaml", False)
            src = Path(c["dataset"])
            data = Path(tmp) / "pack"
            (data / "public").mkdir(parents=True)
            shutil.copyfile(src / "checkpoint.npz", data / "checkpoint.npz")
            with (src / "public/train.jsonl").open(encoding="utf-8") as f:
                row = json.loads(next(f))
            for split in ("train", "validation"):
                (data / "public" / (split + ".jsonl")).write_text(json.dumps(row | {"id": split}))
            c.update(dataset=str(data), seeds=[42])
            root = Path(tmp) / "study"
            experiment.initialize(root, c)
            experiment.Experiment(root, ask=lambda _: "skip").run()
            events = Journal(root).events
            self.assertEqual(events[-1]["payload"]["reason"], "training_failure")
            self.assertFalse(any(e["event"] == "score_sealed" for e in events))
            self.assertEqual(
                read(root / "nodes/N1/node.json")["files"]["42.npz"], file_hash(data / "checkpoint.npz")
            )

    def test_intervention_preserves_state_and_pairs_by_device(self):
        class Predictor(SimpleNamespace):
            def predict(self, x):
                return x[:, 0] + self.meta["source_polynomial"]["strength"] * x[:, 1]

        model = Predictor(meta={"source_polynomial": {"strength": 0.25}})
        initial = copy.deepcopy(model.meta)
        data = {"x": np.array([[0, 4], [0, 4], [0, 8]]), "y": np.array([1, 1, 3])}
        metadata = [{"bearing": b} for b in ["small", "large", "large"]]
        result = validation_metrics("B", model, data, metadata)
        self.assertEqual(model.meta, initial)
        self.assertEqual(result["devices"]["large"]["rows"], 2)
        self.assertAlmostEqual(result["equal_device_rmse"], 0.5)
        self.assertAlmostEqual(result["rmse"], (1 / 3) ** 0.5)
        off = result["polynomial_ablation"]["off"]
        self.assertAlmostEqual(off["rmse"], (11 / 3) ** 0.5)
        self.assertEqual(brief(result)["polynomial_head"]["off"], off)
        delta = paired_diagnostics([result], [result])["polynomial_off_minus_on"]
        self.assertEqual(delta["rmse"], off["rmse"] - result["rmse"])
        self.assertEqual(result["polynomial_ablation"]["off_devices"]["small"]["mae"], 1)

    def test_only_registered_pairs_are_accepted(self):
        cfg = yaml.safe_load((ROOT / "rsi.b-head.yaml").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            self.assertEqual(configuration(path, False)["parameters"]["route"], "v15_anchor")
            for pair in (["v15_poly25"] * 2, ["v15_poly25", "clean_polish"], ["v15_anchor", "../other"]):
                cfg["mutable_space"]["route"] = pair
                path.write_text(yaml.safe_dump(cfg))
                with self.assertRaises(ValueError):
                    configuration(path, False)

    def test_device_imbalance_reconstructs_pooled_mse_and_preserves_ties(self):
        def endpoint(values):
            return {
                "devices": {
                    k: {"rmse": v, "rows": n} for k, n, v in zip("xyz", [8, 1, 1], values, strict=True)
                }
            }

        a, b = endpoint([2, 4, 1]), endpoint([3, 2, 1])
        result = paired_bearing_effects([b, a], [b, b])
        self.assertEqual((result["devices_favoring_A"], result["devices_favoring_B"]), (1, 1))
        self.assertEqual(result["devices"]["x"]["row_share"], 0.8)
        total = sum(d["pooled_mse_A_minus_B_contribution"] for d in result["devices"].values())
        self.assertAlmostEqual(total, ((8 * 4 + 16 + 1) - (8 * 9 + 4 + 1)) / 10 / 2)
        del b["devices"]["x"]["rows"]
        self.assertEqual(paired_bearing_effects([a], [b]), {})
