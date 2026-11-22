import difflib
import json
import os
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from cryptography.fernet import Fernet

from . import planning
from .config import ROOT, environment, runtime_for
from .decision_view import write_local_view
from .storage import (
    Journal,
    atomic,
    digest,
    encoded,
    exclusive,
    file_hash,
    read,
    seal,
    tree,
    unseal,
)


def compute(c, work, inputs, parameters, train):
    request = {"config": c, "parameters": parameters, "inputs": str(inputs.resolve()), "train": train}
    env = {k: v for k, v in os.environ.items() if k not in ("RSI_API_KEY", "RSI_SEAL_KEY")}
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        BASELINE_CPU_THREADS="1",
        PYTHONUTF8="1",
    )
    result = subprocess.run(
        [sys.executable, "-m", "rsi.worker"],
        input=encoded(request),
        cwd=work,
        env=env,
        capture_output=True,
        timeout=c["budget"]["seconds"],
        check=False,
    )
    if result.returncode:
        # The worker's exception may include private inputs or metrics.
        reason = f"exit {result.returncode}"
        try:
            diagnostic = json.loads(result.stdout)
            if all(diagnostic[key].isidentifier() for key in ("error_type", "function")):
                reason = f"{diagnostic['error_type']} in {diagnostic['function']}"
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        raise ValueError(f"Compute worker failed ({reason})")
    return json.loads(result.stdout)


def initialize(root, c):
    """Publish the resume intent before materializing a potentially expensive baseline."""
    if root.exists():
        raise ValueError("Experiment directory already exists")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temporary:
        intent = Path(temporary) / "intent"
        intent.mkdir()
        atomic(
            intent / "config.snapshot.yaml", yaml.safe_dump(c, allow_unicode=True, sort_keys=True).encode()
        )
        atomic(intent / ".initializing", b"1")
        intent.rename(root)
    with exclusive(root):
        prepare(root)


def prepare(root):
    marker = root / ".initializing"
    if not marker.exists():
        return
    bundle = root / ".bootstrap"
    if not (root / "events.jsonl").exists():
        if not bundle.exists():
            _build(bundle, yaml.safe_load((root / "config.snapshot.yaml").read_bytes()))
        for name in ("inputs", "nodes", "sealed", "branches", "work", "charts", "events.jsonl"):
            if (bundle / name).exists():
                (bundle / name).rename(root / name)
    if bundle.exists():
        (bundle / "config.snapshot.yaml").unlink(missing_ok=True)
        bundle.rmdir()
    marker.unlink()


def _build(root, c):
    with tempfile.TemporaryDirectory(dir=root.parent.parent) as temporary:
        stage = Path(temporary) / "experiment"
        for name in ("nodes", "sealed", "inputs", "branches", "work", "charts"):
            (stage / name).mkdir(parents=True)
        snapshot = yaml.safe_dump(c, allow_unicode=True, sort_keys=True).encode()
        atomic(stage / "config.snapshot.yaml", snapshot)
        if c["backend"] == "mock" and not os.environ.get("RSI_SEAL_KEY"):
            atomic(stage / "sealed" / "mock.key", Fernet.generate_key())
        key_for(stage)
        state = stage / "nodes" / "N1" / "state"
        state.mkdir(parents=True)
        inputs = stage / "inputs"
        if c["backend"] == "ptr":
            data = Path(c["dataset"])
            runtime = runtime_for(c)
            for path in runtime.rglob("*.py"):
                destination = inputs / "runtime" / path.relative_to(runtime)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            if "route" in c["mutable_space"] and c["task"] in ("A", "C"):
                package = "trial_a" if c["task"] == "A" else "harness_c_v6"
                # package_candidate already declares model.py in its standalone SDK prediction bundle.
                with (inputs / "runtime" / package / "model.py").open("ab") as model_file:
                    model_file.write(b"\n" + (ROOT / "rsi/sensor_readout.py").read_bytes())
                    model_file.write(b"\nclass Model(SensorReadoutMixin, Model):\n    pass\n")
            if "route" in c["mutable_space"] and c["task"] == "B":
                protocol = read(ROOT / "output/continuation_averaging_v15_20261120/protocol.json")
                atomic(inputs / "v15-plan.json", encoded(protocol["plans"]["B"]))
            for name in ("train", "validation"):
                dst = inputs / (name + ".jsonl")
                shutil.copyfile(data / "public" / dst.name, dst)
            initial = c.get("initial_checkpoint")
            parent_path = Path(initial["path"]) if initial else data / "checkpoint.npz"
            for seed in c["seeds"]:
                checkpoint = state / f"{seed}.npz"
                shutil.copyfile(parent_path, checkpoint)
                if initial and file_hash(checkpoint) != initial["sha256"]:
                    raise ValueError("Initial checkpoint differs from the declared SHA-256")
        else:
            for seed in c["seeds"]:
                atomic(state / f"{seed}.npz", encoded({"updates": 0, "w": 0.1}))
        for path in inputs.rglob("*"):
            if path.is_file():
                path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        atomic(state / "parameters.json", encoded(c["parameters"]))
        base = compute(c, state, inputs, c["parameters"], False)
        meta = {
            "node_id": "N1",
            "parameters": c["parameters"],
            "baseline": base["scores"],
            "metrics": base["metrics"],
            "history": [],
            "environment": environment(),
            "seeds": c["seeds"],
            "data": tree(inputs),
            "files": tree(state),
            "config_sha256": digest(snapshot),
            "training_summary": [],
        }
        atomic(state.parent / "node.json", encoded(meta))
        journal = Journal(stage)
        journal.append(1, "node_saved", "N1", sha256=digest(encoded(meta)), files=meta["files"])
        stage.rename(root)


def key_for(root):
    private = root / "sealed" / "mock.key"
    key = private.read_bytes() if private.exists() else os.environ.get("RSI_SEAL_KEY")
    if not key:
        raise ValueError("Set RSI_SEAL_KEY to a Fernet key held by the experiment operator")
    Fernet(key)
    return key


def rollback(root, k, node):
    src = root / "nodes" / f"N{k}" / "state"
    fresh = Path(tempfile.mkdtemp(dir=root / "work"))
    shutil.copytree(src, fresh, dirs_exist_ok=True)
    if tree(fresh) != node["files"]:
        raise ValueError("Rollback hash mismatch")
    return fresh


def inspect_node(root, k, journal):
    path = root / "nodes" / f"N{k}"
    node = read(path / "node.json")
    saved = next(
        e for e in reversed(journal.events) if e["event"] == "node_saved" and e["node_id"] == f"N{k}"
    )
    if (
        digest(encoded(node)) != saved["payload"]["sha256"]
        or tree(path / "state") != node["files"]
        or tree(root / "inputs") != node["data"]
        or file_hash(root / "config.snapshot.yaml") != node["config_sha256"]
    ):
        raise ValueError("Snapshot integrity check failed")
    return node


def human_choice(model, node, c, ask=input, automatic=None, reject=None):
    print(json.dumps({"node": node, "model_plan": model}, ensure_ascii=False, indent=2))
    while True:
        action = (
            automatic or ask("采纳 adopt / 修改 edit / 改写 rewrite / 不训练 skip / 终止 stop > ").strip()
        )
        action = {"采纳": "adopt", "修改": "edit", "改写": "rewrite", "不训练": "skip", "终止": "stop"}.get(
            action, action
        )
        try:
            plan = model
            if action == "edit":
                patch = json.loads(
                    ask('JSON Merge Patch，例如 {"changes":[...]} > '), object_pairs_hook=planning.unique
                )
                if not isinstance(patch, dict):
                    raise ValueError("Expected object")
                plan = model | patch
            elif action == "rewrite":
                plan = json.loads(ask("完整方案 JSON > "), object_pairs_hook=planning.unique)
            elif action in ("skip", "stop"):
                plan = {"changes": []}
            elif action != "adopt":
                raise ValueError("Unknown decision")
            planning.apply(plan, node["parameters"], c["mutable_space"])

            def lines(value):
                return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True).splitlines()

            diff = list(difflib.unified_diff(lines(model), lines(plan), "model", "human", lineterm=""))
            return {"action": action, "plan": plan, "diff": diff}
        except (ValueError, TypeError) as exc:
            if reject:
                reject(str(exc))
            if automatic:
                raise
            print(str(exc))


def interval(values):
    # Descriptive spread across the actual seeds; meaningful even for two observations.
    return {"mean": statistics.mean(values), "low": min(values), "high": max(values), "n": len(values)}


def comparison(scores, baseline):
    a, b = scores

    def delta(x, y):
        return interval([i - j for i, j in zip(x, y, strict=True)])

    return {
        "A": interval(a),
        "B": interval(b),
        "baseline": interval(baseline),
        "A_B": delta(a, b),
        "A_baseline": delta(a, baseline),
        "B_baseline": delta(b, baseline),
    }


class Experiment:
    def __init__(self, root, ask=input, automatic=None):
        self.root = root
        self.j = Journal(root, repair=True)
        self.c = yaml.safe_load((root / "config.snapshot.yaml").read_bytes())
        self.key = key_for(root)
        self.ask, self.automatic = ask, automatic
        self.k = 1

    def rows(self, kind, branch=None):
        return [
            e["payload"]
            for e in self.j.events
            if e["round"] == self.k and e["event"] == kind and e["branch"] == branch
        ]

    def emit(self, kind, branch=None, **data):
        return self.j.append(self.k, kind, f"N{self.k}", branch, **data)

    def once(self, kind, fn, branch=None):
        values = self.rows(kind, branch)
        if values:
            return values[-1]
        payload = self.emit(kind, branch, **fn())
        if kind in (
            "prompt_sent",
            "llm_response_raw",
            "plan_parsed",
            "score_revealed",
            "comparison",
            "next_node_chosen",
        ):
            print(kind, json.dumps(payload, ensure_ascii=False), flush=True)
        return payload

    def proposal(self, node):
        c = self.c
        if self.rows("plan_parsed"):
            return self.rows("plan_parsed")[0]["proposal"]
        for i in range(c["retries"] + 1):
            errors = self.rows("plan_rejected")
            if len(errors) > i:
                continue
            prompts = self.rows("prompt_sent")
            if len(prompts) == i:
                prompts.append(
                    self.emit(
                        "prompt_sent",
                        attempt=i,
                        messages=planning.messages(c, node, errors[-1]["error"] if errors else None),
                    )
                )
            prompt = prompts[i]["messages"]
            print("prompt_sent", json.dumps(prompt, ensure_ascii=False), flush=True)
            replies = self.rows("llm_response_raw")
            if len(replies) == i:
                request_id = digest(encoded([self.root.name, self.k, i, prompt]))
                if c["driver"] != "mock" and len(self.rows("model_dispatched")) > i:
                    if (
                        self.ask("上次网关请求的回执未知。输入 retry 重发相同请求 ID，或 stop 结束 > ")
                        != "retry"
                    ):
                        self.emit("experiment_ended", reason="uncertain_model_request")
                        return None
                    if not self.has_round_budget(node):
                        return None
                    self.emit("model_redelivery", attempt=i, request_id=request_id)
                if len(self.rows("model_dispatched")) == i:
                    if not self.has_round_budget(node):
                        return None
                    self.emit("model_dispatched", attempt=i, request_id=request_id)
                reply = planning.call(c, prompt, node["parameters"], request_id)
                replies.append(self.emit("llm_response_raw", attempt=i, **reply))
            reply = replies[i]
            print("llm_response_raw", json.dumps(reply, ensure_ascii=False), flush=True)
            try:
                if reply["finish_reason"] not in ("stop", None) or not isinstance(reply["content"], str):
                    raise ValueError("Incomplete text reply")
                proposal = planning.parse(reply["content"], node["parameters"], c["mutable_space"])
            except (ValueError, TypeError, RecursionError) as exc:
                self.emit("plan_rejected", attempt=i, error=str(exc))
                continue
            return self.once("plan_parsed", lambda proposal=proposal: {"proposal": proposal})["proposal"]
        self.emit("experiment_ended", reason="plan_retries_exhausted")
        return None

    def has_round_budget(self, node, steps=0):
        budget = self.c["budget"]
        reservations = [
            e
            for e in self.j.events
            if e["round"] == self.k
            and e["event"] in ("model_dispatched", "model_redelivery", "train_started")
        ]
        used = sum(e["payload"].get("reserved_steps", 0) for e in reservations)
        if (
            used + steps <= budget["round_steps"]
            and (len(reservations) + 1) * budget["seconds"] <= budget["round_seconds"]
        ):
            return True
        restored = rollback(self.root, self.k, node)
        self.emit("rollback_done", reason="round_budget", workspace=restored.name, files=tree(restored))
        self.emit("experiment_ended", reason="round_budget")
        return False

    def branch(self, label, node, plan):
        c, root, k = self.c, self.root, self.k
        target = root / "branches" / f"{k}-{label}"
        sealed = root / "sealed" / f"{k}-{label}.bin"
        inspect_node(root, k, self.j)
        if not target.exists():
            reserved = sum(
                e["payload"]["reserved_steps"] for e in self.j.events if e["event"] == "train_started"
            )
            cost = c["budget"]["steps"] * len(c["seeds"])
            if not self.has_round_budget(node, cost):
                return False
            if reserved + cost > c["budget"]["total_steps"]:
                self.emit("experiment_ended", reason="total_step_budget")
                return False
            params = planning.apply(plan, node["parameters"], c["mutable_space"])
            work = rollback(root, k, node)
            self.emit(
                "train_started",
                label,
                plan=plan,
                parameters=params,
                seeds=c["seeds"],
                budget=c["budget"],
                reserved_steps=cost,
                parent_sha256=digest(encoded(node["files"])),
            )
            try:
                result = compute(c, work, root / "inputs", params, True)
                inspect_node(root, k, self.j)
                commitment = seal(
                    sealed,
                    self.key,
                    result.pop("scores"),
                    result.pop("training_curve"),
                    result.pop("metrics"),
                )
                atomic(work / "parameters.json", encoded(params))
                receipt = dict(commitment=commitment, files=tree(work), **result)
                atomic(work / "receipt.json", encoded(receipt))
                work.rename(target)
            except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                restored = rollback(root, k, node)
                self.emit(
                    "rollback_done",
                    label,
                    reason=type(exc).__name__,
                    detail=str(exc) if isinstance(exc, ValueError) else "",
                    workspace=restored.name,
                    files=tree(restored),
                )
                self.emit("experiment_ended", reason="training_failure")
                return False
        receipt = read(target / "receipt.json")
        unseal(sealed, self.key, receipt["commitment"])
        expected = receipt["files"] | {"receipt.json": file_hash(target / "receipt.json")}
        if tree(target) != expected:
            raise ValueError("Branch checkpoint integrity check failed")
        finished = self.rows("train_finished", label)
        if finished and finished[0]["files"] != receipt["files"]:
            raise ValueError("Branch differs from the completed training event")
        self.once(
            "train_finished", lambda: {key: receipt[key] for key in ("seconds", "steps", "files")}, label
        )
        self.once("score_sealed", lambda: {"commitment": receipt["commitment"], "path": sealed.name}, label)
        return True

    def run(self):
        root, c = self.root, self.c
        saved_env = inspect_node(root, 1, self.j)["environment"]
        current = environment()
        if any(saved_env[key] != current[key] for key in current if key != "commit"):
            raise ValueError("Code or runtime differs from the saved node")
        while not any(e["event"] == "experiment_ended" for e in self.j.events):
            self.k = 1 + sum(e["event"] == "round_complete" for e in self.j.events)
            k = self.k
            if k > c["rounds"]:
                self.emit("experiment_ended", reason="max_rounds")
                break
            self.run_round()

    def run_round(self):
        root, c, k = self.root, self.c, self.k
        node = inspect_node(root, k, self.j)
        if not self.rows("prompt_sent"):
            reserved = sum(
                e["payload"]["reserved_steps"] for e in self.j.events if e["event"] == "train_started"
            )
            if reserved + 2 * c["budget"]["steps"] * len(c["seeds"]) > c["budget"]["total_steps"]:
                self.emit("experiment_ended", reason="total_step_budget")
                return
        proposal = self.proposal(node)
        if proposal is None or not self.branch("A", node, proposal["plan"]):
            return

        def restore():
            work = rollback(root, k, node)
            return {"workspace": work.name, "files": tree(work)}

        self.once("rollback_done", restore)
        if not self.automatic and not self.rows("human_decision"):
            write_local_view(root, c, self.j.events)
            print(f"本轮盲评决策页  {root / 'decisions.html'}", flush=True)
        decision = self.once(
            "human_decision",
            lambda: human_choice(
                proposal["plan"],
                node,
                c,
                self.ask,
                self.automatic,
                lambda reason: self.emit("plan_rejected", "B", error=reason),
            ),
        )
        if decision["action"] == "stop":
            self.emit("experiment_ended", reason="human_stop")
            return
        skip = decision["action"] == "skip"
        if not skip and not self.branch("B", node, decision["plan"]):
            return

        def reveal():
            from .audit import audit

            result = {}
            for label in ("A", "B"):
                if skip and label == "B":
                    result[label] = {"scores": node["baseline"], "metrics": node.get("metrics", [])}
                else:
                    seal_info = self.rows("score_sealed", label)[0]
                    result[label] = unseal(
                        root / "sealed" / seal_info["path"], self.key, seal_info["commitment"]
                    )
            audit(root, self.j.events, k, result["A"]["scores"], node)
            return result

        revealed = self.once("score_revealed", reveal)
        pair = [revealed[b]["scores"] for b in ("A", "B")]

        def compare():
            from .metrics import paired_bearing_effects, paired_diagnostics

            stats = comparison(pair, node["baseline"])
            if node.get("metrics"):
                stats["diagnostics"] = {
                    b: paired_diagnostics(node["metrics"], revealed[b]["metrics"]) for b in ("A", "B")
                }
                if c["backend"] == "ptr" and c["task"] == "B":
                    effects = paired_bearing_effects(revealed["A"]["metrics"], revealed["B"]["metrics"])
                    if effects:
                        stats["bearing_comparison"] = effects
            return stats

        comp = self.once("comparison", compare)
        up = c["backend"] == "mock" or c["task"] == "A"

        def choose():
            policy = c["next_node_policy"]
            if policy == "ask":
                write_local_view(root, c, self.j.events)
                print(f"已揭晓 · 配对成绩  {root / 'decisions.html'}", flush=True)
                label = ""
                while label not in ("A", "B"):
                    label = self.ask("下一节点 A / B > ").strip().upper()
            elif policy == "best_guarded":
                from .metrics import guarded_choice

                return guarded_choice(c, node["metrics"], revealed) | {"policy": policy}
            elif policy == "best":
                label = "A" if comp["A_B"]["mean"] * (1 if up else -1) >= 0 else "B"
            else:
                label = {"llm": "A", "human": "B"}[policy]
            return {"selected": label, "policy": policy}

        chosen = self.once("next_node_chosen", choose)["selected"]
        selected = root / "branches" / f"{k}-{chosen}"
        src = (
            root / "nodes" / f"N{k}" / "state"
            if chosen == "baseline" or (skip and chosen == "B")
            else selected
        )
        dest = root / "nodes" / f"N{k + 1}"
        history = {
            "round": k,
            "model": proposal["plan"],
            "human": decision,
            "comparison": comp,
            "selected": chosen,
        }
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=root / "work") as temp:
                staging = Path(temp) / "node"
                shutil.copytree(src, staging / "state", ignore=shutil.ignore_patterns("receipt.json"))
                state = staging / "state"
                metrics = (
                    node["training_summary"]
                    if src != selected
                    else {
                        "steps": read(selected / "receipt.json")["steps"],
                        "loss": revealed[chosen].get("training_curve", []),
                    }
                )
                meta = node | {
                    "node_id": dest.name,
                    "parameters": read(state / "parameters.json"),
                    "baseline": node["baseline"] if chosen == "baseline" else revealed[chosen]["scores"],
                    "metrics": node["metrics"] if chosen == "baseline" else revealed[chosen]["metrics"],
                    "files": tree(state),
                    "training_summary": metrics,
                    "history": node["history"] + [history],
                }
                atomic(staging / "node.json", encoded(meta))
                staging.rename(dest)
        if not any(e["event"] == "node_saved" and e["node_id"] == dest.name for e in self.j.events):
            self.j.append(
                k + 1,
                "node_saved",
                dest.name,
                sha256=file_hash(dest / "node.json"),
                files=tree(dest / "state"),
            )
        inspect_node(root, k + 1, self.j)
        self.emit("round_complete", next_node=dest.name)
