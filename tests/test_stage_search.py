import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi import experiment
from rsi.config import ROOT, configuration
from rsi.metrics import guarded_choice
from rsi.planning import apply
from rsi.reporting import report
from rsi.stages import replay_stages, stage_evidence
from rsi.storage import Journal, read, tree


class StageSearch(unittest.TestCase):
    @unittest.skipUnless((ROOT / "cpu-b-rul-20261110-v1/checkpoint.npz").exists(), "official B pack required")
    def test_v15_checkpoint_continues_through_control_route(self):
        from cryptography.fernet import Fernet

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, RSI_SEAL_KEY=Fernet.generate_key().decode()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp) / "b"
            cfg = configuration(ROOT / "rsi.b-paired.yaml", False)
            cfg.update(rounds=2, seeds=[42], next_node_policy="llm")
            cfg["budget"].update(epochs=1, steps=55)
            experiment.initialize(root, cfg)
            experiment.Experiment(root, ask=lambda _: "skip").run()
            choices = [
                e["payload"]["parameters"]["route"]
                for e in Journal(root).events
                if e["event"] == "train_started"
            ]
            self.assertEqual(choices, ["v15_anchor", "clean_polish"])
            self.assertEqual(len(read(root / "nodes/N3/node.json")["metrics"][0]["devices"]), 3)

    def test_contest_hook_matches_artifact_and_validation_projection(self):
        import runpy

        from rsi.stages import completed_stage

        calls = []

        def capture(rnd, context, plans, path):
            calls.append(context)
            return "receipt"

        hooks = runpy.run_path(
            str(ROOT / "artifacts/contest-stage-aware-v2/context.py"),
            init_globals={
                "request_decision": capture,
                "stage_evidence": stage_evidence,
                "completed_stage": completed_stage,
                "json": json,
            },
        )
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            projection = folder / "public.jsonl"
            projection.write_text("old")
            rnd = SimpleNamespace(
                parent=SimpleNamespace(artifact_id="parent"), data=SimpleNamespace(validation_path=projection)
            )
            ctx = {"dataset": "A", "round": 1, "parent_validation": {"macro_f1": 0.9}, "host_history": []}
            ask = hooks["request_decision"]
            ask(rnd, ctx, {"clean": {}}, folder / "attempts")
            projection.write_text("new")
            (folder / "history-A.json").write_text(
                json.dumps(
                    [
                        {
                            "round": 1,
                            "family": "retain_parent",
                            "selected_artifact_id": "parent",
                            "training": None,
                        }
                    ]
                )
            )
            ask(
                rnd,
                ctx | {"round": 2, "parent_validation": {"macro_f1": 0.7}},
                {"clean": {}},
                folder / "attempts",
            )
            observed = calls[-1]["stage_evidence"]
            self.assertIs(observed["same_public_projection"], False)
            self.assertAlmostEqual(observed["loss_from_best_on_same_artifact"], 0.2)
            self.assertEqual(observed["untried_training_routes_on_parent"], ["clean"])
            self.assertEqual(observed["recent_outcomes"][0]["outcome"], "held")

    def test_diagnostic_values_bound_to_public_commitment(self):
        from cryptography.fernet import Fernet

        from rsi.storage import seal, unseal

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sealed"
            key = Fernet.generate_key()
            commitment = seal(path, key, [3.0], [], [{"rmse": 3.0, "mae": 2.0}])
            box = Fernet(key)
            changed = json.loads(box.decrypt(path.read_bytes()))
            changed["metrics"][0]["mae"] = 99
            path.write_bytes(box.encrypt(json.dumps(changed).encode()))
            with self.assertRaises(ValueError):
                unseal(path, key, commitment)

    def test_v18_negative_results_keep_parent(self):
        data = read(ROOT / "output/A_drift_v18_20261121/evaluation.json")
        base = [data["parent"]["clean"]] * 3
        for arm in data["arms"]:
            observations = [
                r["metrics"]["clean"]
                for r in sorted(data["candidates"], key=lambda r: r["seed"])
                if r["arm"] == arm
            ]
            self.assertEqual(len(observations), 3)
            decision = guarded_choice(
                {"task": "A", "backend": "ptr"},
                base,
                {"A": {"metrics": observations}, "B": {"metrics": base}},
            )
            self.assertEqual(decision["selected"], "baseline")

    def test_primary_gain_with_worse_secondary_is_rejected(self):
        base = [{"rmse": 10, "mae": 5}] * 3
        candidate = [{"rmse": 9, "mae": 6}] * 3
        self.assertEqual(
            guarded_choice(
                {"task": "B", "backend": "ptr"}, base, {"A": {"metrics": candidate}, "B": {"metrics": base}}
            )["selected"],
            "baseline",
        )

    def test_parent_promotion_preserves_all_checkpoints_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "trial"
            c = configuration(None, True)
            c.update(next_node_policy="best_guarded", rounds=2)
            experiment.initialize(root, c)
            original = experiment.compute

            def regress(*args):
                result = original(*args)
                result["scores"] = [0.0] * len(c["seeds"])
                result["metrics"] = [{"score": 0.0} for _ in c["seeds"]]
                return result

            with patch.object(experiment, "compute", regress):
                experiment.Experiment(root, automatic="adopt").run()
            report(root)
            for n in ("N2", "N3"):
                self.assertEqual(tree(root / "nodes/N1/state"), tree(root / "nodes" / n / "state"))
            events = Journal(root).events
            self.assertEqual(
                [e["payload"]["selected"] for e in events if e["event"] == "next_node_chosen"],
                ["baseline", "baseline"],
            )

    def test_real_trace_only_uses_prefix(self):
        rows = read(ROOT / "research/rsi-stage-search/platform-public.json")["rounds"]
        trace = replay_stages(rows)
        self.assertEqual(len(trace), 30)
        self.assertEqual(trace[:7], replay_stages(rows[:7]))
        ev = trace[6]["before_decision"]
        self.assertTrue(ev["same_as_last_selection"])
        self.assertIsNone(ev["same_public_projection"])
        self.assertLess(ev["signed_improvement_since_last_selection"], -0.1)
        self.assertGreater(ev["loss_from_best_on_same_artifact"], 0.11)
        self.assertNotIn("review", trace[3]["before_decision"])
        self.assertEqual(ev["recent_outcomes"][-1]["round"], 6)
        unknown = stage_evidence("A", "different", {"macro_f1": 0.2}, rows[:6])
        self.assertIsNone(unknown["loss_from_best_on_same_artifact"])

    def test_route_validation(self):
        space = {"route": ["clean_polish", "v15_anchor"]}
        old = {"route": "clean_polish"}
        for value in ("v15_anchor", "../eval.py", 1, True):
            plan = {"changes": [{"path": "route", "from": "clean_polish", "to": value}]}
            if value == "v15_anchor":
                self.assertEqual(apply(plan, old, space)["route"], value)
            else:
                with self.assertRaises(ValueError):
                    apply(plan, old, space)
