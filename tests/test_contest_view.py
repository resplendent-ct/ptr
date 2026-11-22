import contextlib
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsi.cli import main
from rsi.config import V9
from rsi.contest_view import contest_report


class ContestView(unittest.TestCase):
    def test_legacy_history_with_training_and_retained_parent(self):
        record = {
            "round": 1,
            "profile": "C-Tuning",
            "family": "clean_polish",
            "model_binding": "contest-model",
            "model_reason": "<b>try</b>",
            "decision": "Gate kept the parent",
            "model_call_id": "call-1",
            "selected_artifact_id": "parent-0",
            "parent_sha256": "f" * 64,
            "training": {"parent": {"rmse": 3.5}, "selected": {"rmse": 3.5}, "epochs": 10, "best_epoch": 0},
        }
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            history = Path(tmp) / "history-C.json"
            out = Path(tmp) / "history-C.html"
            history.write_text(
                json.dumps([record, record | {"round": 2, "family": "retain_parent", "training": None}])
            )
            self.assertEqual(main(["contest-view", str(history)]), 0)
            html = out.read_text(encoding="utf-8")
            for label in (
                "完整候选清单",
                "Gate kept the parent",
                "clean_polish",
                "retain_parent",
                "parent-0",
                "3.5",
            ):
                self.assertIn(label, html)
            self.assertNotIn("<b>try</b>", html)
            self.assertNotIn("late_penalty", html)
            self.assertNotIn("人工方案", html)
            with self.assertRaises(ValueError):
                contest_report(history, history)

    def test_new_overlay_captures_exact_retried_request_and_renders_it(self):
        overlay = V9.parent / "contest-decision-trace-v1" / "model_decisions.py"
        spec = importlib.util.spec_from_file_location("capture_decisions", overlay)
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(V9 / "official-sdk"), *sys.path]):
            spec.loader.exec_module(module)
            from contest_harness.round import ModelReceipt

        class Host:
            max_output_tokens = 512

            def __init__(self):
                self.call_ids = []
                self.requests = []

            def model(self, messages, **options):
                self.requests.append(messages)
                call = f"call-{len(self.requests)}"
                self.call_ids.append(call)
                text = (
                    "" if len(self.requests) == 1 else '{"family":"retain_parent","reason":"Keep weights."}'
                )
                return ModelReceipt(
                    call, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
                )

        with TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            folder = Path(tmp)
            host = Host()
            plans = {"clean_polish": {"learning_rate": 0.004}, "late_penalty": {"learning_rate": 0.008}}
            context = {
                "dataset": "B",
                "round": 2,
                "parent_validation": {"rmse": 4.5},
                "plans": plans,
                "host_history": ["earlier"],
            }
            decision, receipt, attempts = module.request_decision(
                host, context, plans, folder / "B-round-2-model-receipts.json"
            )
            captured = folder / "B-round-2-model-inputs.json"
            inputs = json.loads(captured.read_bytes())
            self.assertEqual([item["messages"] for item in inputs], host.requests)
            self.assertNotIn("host_history", json.loads(inputs[1]["messages"][1]["content"]))
            history = folder / "history-B.json"
            history.write_text(
                json.dumps(
                    [
                        {
                            "round": 2,
                            "profile": "B-Tuning",
                            "family": decision["family"],
                            "model_reason": decision["reason"],
                            "model_call_id": receipt.call_id,
                            "model_binding": "contest-model",
                            "selected_artifact_id": "old",
                            "training": None,
                            "parent_sha256": "a" * 64,
                            "decision": "Keep parent",
                            "model_attempts": attempts,
                        }
                    ]
                )
            )
            out = folder / "view.html"
            contest_report(history, out)
            html = out.read_text(encoding="utf-8")
            for label in (
                "未运行",
                "已选择 · 保留父节点",
                "late_penalty",
                "MODEL_REPLY_EMPTY",
                "4.5",
                "第 2 次提问原文",
                "0.008",
                "Keep weights.",
            ):
                self.assertIn(label, html)
            inputs[1]["call_id"] = "from-another-run"
            captured.write_text(json.dumps(inputs))
            with self.assertRaisesRegex(ValueError, "receipts"):
                contest_report(history, out)
