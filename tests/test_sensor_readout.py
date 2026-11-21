import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from cryptography.fernet import Fernet

from rsi import experiment
from rsi.config import ROOT, V15, configuration
from rsi.metrics import validation_metrics
from rsi.sensor_readout import SensorReadoutMixin, fit_sensor_readout, gas_signal


def gas_model():
    spec = importlib.util.spec_from_file_location("sensor_test_base", V15 / "trial_a/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Gas(SensorReadoutMixin, module.Model):
        pass

    return Gas, module.Model


class SensorReadout(unittest.TestCase):
    def test_kinetic_transform_eliminates_per_sensor_gain(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(0.2, 9, (4, 128))
        gain = np.repeat(rng.uniform(0.1, 10, (4, 16)), 8, axis=1)
        np.testing.assert_allclose(
            gas_signal(x, "gas_kinetics"), gas_signal(x * gain, "gas_kinetics"), atol=1e-14
        )
        self.assertFalse(np.allclose(gas_signal(x, "gas_dynamics"), gas_signal(x * gain, "gas_dynamics")))

    def test_selective_predictor_preserves_other_classes_and_round_trips(self):
        rng = np.random.default_rng(24)
        x = rng.uniform(0.01, 2, (120, 128))
        y = np.arange(len(x)) % 6
        cls, legacy = gas_model()
        labels = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
        m = cls("classification", list(map(str, range(128))), labels, x, y)
        base = m.predict(x)
        fit_sensor_readout(m, x, y, "gas_pair_kinetics", 42)
        fitted = m.predict(x)
        rows = np.isin(base.argmax(1), [0, 3])
        self.assertGreater(rows.sum(), 0)
        self.assertGreater((~rows).sum(), 0)
        np.testing.assert_array_equal(fitted[~rows], base[~rows])
        np.testing.assert_array_equal(fitted[:, [1, 2, 4, 5]], base[:, [1, 2, 4, 5]])
        np.testing.assert_allclose(fitted[:, [0, 3]].sum(1), base[:, [0, 3]].sum(1))
        self.assertTrue(np.any(fitted[rows] != base[rows]))
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.npz"
            m.save(state)
            loaded = cls.load(state)
            ix = [3, 1, 3, 8]
            np.testing.assert_allclose(loaded.predict(x[ix]), fitted[ix], atol=1e-12)
            with self.assertRaises(ValueError):
                legacy.load(state)
            m.fit(x, y, 1)
            loaded.fit(x, y, 1)
            fit_sensor_readout(m, x, y, "gas_kinetics", 42)
            fit_sensor_readout(loaded, x, y, "gas_kinetics", 42)
            for p, model in (("first", m), ("resumed", loaded)):
                model.save(Path(tmp) / p)
            self.assertEqual((Path(tmp) / "first").read_bytes(), (Path(tmp) / "resumed").read_bytes())

    def test_engine_residual_fits_only_remaining_error_and_preserves_row_order(self):
        class Base:
            def predict(self, x):
                return 40 + x[:, 4]

            def validate(self):
                pass

        class Engine(SensorReadoutMixin, Base):
            pass

        rng = np.random.default_rng(8)
        x = rng.normal(size=(120, 24))
        x[:, 0] += np.arange(120) % 6 * 10
        paths = [
            json.dumps([["key", n], ["index", i]])
            for n, count in (("settings", 3), ("sensors", 21))
            for i in range(count)
        ]
        model = Engine()
        model.meta = {
            "task": "regression",
            "paths": paths,
            "target_mean": 40.0,
            "target_scale": 10.0,
            "format": "base",
        }
        y = Base.predict(model, x)
        with patch.object(sys, "path", [str(V15), *sys.path]):
            fit_sensor_readout(model, x, y, "engine_residual", 43)
        np.testing.assert_array_equal(model.predict(x), y)
        ix = [90, 0, 20, 90]
        np.testing.assert_array_equal(model.predict(x[ix]), y[ix])
        groups = [{"source_subset": f"FD{i % 2}", "unit": i // 2} for i in range(len(x))]
        result = validation_metrics("C", model, {"x": x, "y": y}, groups)
        self.assertEqual(result["subsets"]["FD0"], {"rows": 60, "rmse": 0.0, "mae": 0.0})

    def test_alternative_parent_digest_checked_before_training(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, RSI_SEAL_KEY=Fernet.generate_key().decode()),
        ):
            root = Path(tmp)
            data = root / "pack/public"
            data.mkdir(parents=True)
            for name in ("train", "validation"):
                (data / (name + ".jsonl")).write_text("")
            (root / "parent.npz").write_bytes(b"changed")
            cfg = yaml.safe_load((ROOT / "rsi.c-sensors.yaml").read_bytes())
            cfg.update(dataset="pack", initial_checkpoint={"path": "parent.npz", "sha256": "0" * 64})
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "Initial checkpoint"):
                experiment.initialize(root / "bad", configuration(path, False))
            self.assertFalse((root / "bad/events.jsonl").exists())
