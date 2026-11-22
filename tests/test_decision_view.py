import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsi import planning
from rsi.config import configuration
from rsi.decision_view import local_view
from rsi.experiment import Experiment, initialize, key_for
from rsi.reporting import report
from rsi.storage import Journal, read, unseal


class LocalView(unittest.TestCase):
    def test_blind_page_at_prompt_and_revealed_pair_after_resume(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "paired"
            c = configuration(None, True)
            c["rounds"] = 2
            c["next_node_policy"] = "ask"
            initialize(root, c)
            original_call = planning.call

            def driver(*args):
                reply = original_call(*args)
                content = json.loads(reply["content"])
                content["rationale"] = "<script>unexpected()</script>"
                reply["content"] = json.dumps(content)
                return reply

            def pause(_):
                self.assertTrue((root / "decisions.html").is_file())
                raise EOFError

            with patch.object(planning, "call", driver), self.assertRaises(EOFError):
                Experiment(root, ask=pause).run()
            public_files = [root / "decisions.html", root / "report.html"]
            report(root)
            events = Journal(root).events
            sealed = next(e["payload"] for e in events if e["event"] == "score_sealed")
            scores = unseal(root / "sealed" / sealed["path"], key_for(root), sealed["commitment"])["scores"]
            for path in public_files:
                html = path.read_text(encoding="utf-8")
                self.assertIn("A 已封存", html)
                self.assertNotIn("<script>unexpected()", html)
                self.assertIn("&lt;script&gt;unexpected()", html)
                self.assertNotIn("A − B", html)
                for score in scores:
                    for literal in (str(score), f"{score:.8f}"):
                        self.assertNotIn(literal, html)

            answers = iter(["edit", '{"changes":[]}', "A", "skip", "B"])

            def decide(question):
                if "下一节点" in question:
                    current = (root / "decisions.html").read_text(encoding="utf-8")
                    self.assertIn("已揭晓，待选择", current)
                    self.assertIn("A − B", current)
                return next(answers)

            Experiment(root, ask=decide).run()
            report(root)
            events = Journal(root).events
            for path in public_files:
                html = path.read_text(encoding="utf-8")
                for text in (
                    "模拟驱动",
                    "B · 人工方案 · 未运行",
                    "不训练，沿用基线",
                    "沿用起点参数",
                    "相对模型方案的 diff",
                    "决策时已揭晓的历史",
                    f"{scores[0]:.8f}",
                    "→ N3",
                ):
                    self.assertIn(text, html)
            start = next(i for i, e in enumerate(events) if e["event"] == "score_revealed")
            # Rendering a historical prefix cannot look ahead to already-published branches or N2.
            with patch("rsi.decision_view.read", wraps=read) as read_node:
                before = local_view(root, c, events[:start])
                read_node.assert_called_once_with(root / "nodes/N1/node.json")
            self.assertNotIn(f"{scores[0]:.8f}", before)
            self.assertNotIn("→ N2", before)
            self.assertIn("已揭晓，待选择", local_view(root, c, events[: start + 1]))
