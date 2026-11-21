import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from rsi.config import ROOT, configuration
from rsi.metrics import brief, paired_diagnostics, validation_metrics


class HeadAttribution(unittest.TestCase):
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
