import platform
import subprocess
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .planning import number
from .sensor_readout import ENGINE_ROUTES, GAS_ROUTES
from .storage import digest, encoded, file_hash

ROOT = Path(__file__).resolve().parents[1]
V9 = ROOT / "artifacts/contest-abc-parentfix-v9"
V15 = ROOT / "artifacts/contest-abc-averaging-v15"
POLYNOMIAL_STRENGTH = {"v15_anchor": 0.10, "v15_poly25": 0.25}
B_ROUTES = {"clean_polish", *POLYNOMIAL_STRENGTH}
ROUTES = {"A": GAS_ROUTES, "B": B_ROUTES, "C": ENGINE_ROUTES}


def runtime_for(c):
    return V15 if "route" in c["mutable_space"] and c["backend"] == "ptr" else V9


DEFAULT = {
    "goal": "提高公开验证集表现",
    "backend": "ptr",
    "driver": "http",
    "task": "A",
    "dataset": None,
    "initial_checkpoint": None,
    "endpoint": None,
    "model": None,
    "rounds": 3,
    "seeds": [11, 29, 47],
    "retries": 2,
    "next_node_policy": "best",
    "mutable_space": {"learning_rate": [0.00001, 0.01]},
    "parameters": {"learning_rate": 0.001},
    "budget": {
        "steps": 128,
        "epochs": 1,
        "seconds": 120,
        "output_tokens": 512,
        "total_steps": 100000,
        "round_steps": None,
        "round_seconds": None,
    },
}


def configuration(path, dry):
    user = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    if not isinstance(user, dict) or set(user) - DEFAULT.keys():
        raise ValueError("Unknown configuration fields")
    c = DEFAULT | user
    c["budget"] = DEFAULT["budget"] | user.get("budget", {})
    if dry:
        c.update(backend="mock", driver="mock")
    if c["backend"] not in ("mock", "ptr") or c["driver"] not in ("mock", "http"):
        raise ValueError("Unknown backend or driver")
    if c["driver"] == "http" and not (c["endpoint"] and c["model"]):
        raise ValueError("HTTP driver needs endpoint and model")
    if c["driver"] == "http":
        url = urlsplit(c["endpoint"])
        if (
            url.scheme not in ("https", "http")
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected an HTTP(S) endpoint without URL credentials or query parameters")
    if c["backend"] == "ptr":
        if not c["dataset"]:
            raise ValueError("PTR backend needs an official dataset directory")
        c["dataset"] = str(((path.parent if path else Path.cwd()) / c["dataset"]).resolve())
        initial = c["initial_checkpoint"]
        if initial is not None:
            if (
                not isinstance(initial, dict)
                or set(initial) != {"path", "sha256"}
                or not isinstance(initial["path"], str)
                or not initial["path"]
                or not isinstance(initial["sha256"], str)
                or len(initial["sha256"]) != 64
                or any(ch not in "0123456789abcdef" for ch in initial["sha256"])
            ):
                raise ValueError("Expected an initial checkpoint path and lowercase SHA-256")
            c["initial_checkpoint"] = initial | {
                "path": str(((path.parent if path else Path.cwd()) / initial["path"]).resolve())
            }
    if (
        c["next_node_policy"] not in ("llm", "human", "best", "best_guarded", "ask")
        or c["task"] not in "ABC"
        or len(c["task"]) != 1
    ):
        raise ValueError("Unknown policy or task")
    if set(c["budget"]) != set(DEFAULT["budget"]):
        raise ValueError("Unknown budget field")
    if type(c["retries"]) is not int or c["retries"] < 0:
        raise ValueError("Invalid retry limit")
    seeds = c["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected distinct unsigned integer seeds")
    budget = c["budget"]
    for field, value in budget.items():
        if field in ("round_steps", "round_seconds") and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError("Budgets require positive integers")
    if type(c["rounds"]) is not int or c["rounds"] < 1:
        raise ValueError("rounds requires a positive integer")
    if budget["round_steps"] is None:
        budget["round_steps"] = 4 * len(seeds) * budget["steps"]
    if budget["round_seconds"] is None:
        budget["round_seconds"] = (5 + c["retries"]) * budget["seconds"]
    space = c["mutable_space"]
    allowed = {"learning_rate": (1e-8, 0.1)}
    if c["task"] == "A":
        allowed["input_dropout"] = (0.0, 0.8)
    if (
        not isinstance(space, dict)
        or not space
        or ("route" in space and "learning_rate" not in space)
        or set(space) - allowed.keys() - {"route"}
        or space.keys() != c["parameters"].keys()
    ):
        raise ValueError("Only supported training parameters may be declared mutable")
    for name, bounds in space.items():
        if name == "route":
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or not all(isinstance(v, str) and v in ROUTES[c["task"]] for v in bounds)
                or bounds[0] == bounds[1]
                or c["parameters"][name] not in bounds
            ):
                raise ValueError(
                    "Expected two distinct routes registered for the task, including the initial route"
                )
            continue
        if not isinstance(bounds, list) or len(bounds) != 2 or not all(number(v) for v in bounds):
            raise ValueError("Invalid range for " + name)
        low, high = bounds
        value = c["parameters"][name]
        if not number(value) or not allowed[name][0] <= low <= value <= high <= allowed[name][1]:
            raise ValueError("Out of range: " + name)
    return c


def environment():
    paths = list(Path(__file__).parent.glob("*.py")) + list(V9.rglob("*.py"))
    hashes = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    return {
        "commit": commit,
        "code_sha256": digest(encoded(hashes)),
        "python": platform.python_version(),
        "system": platform.platform(),
        "machine": platform.machine(),
        "threads": 1,
        "packages": {p: metadata.version(p) for p in ("numpy", "matplotlib", "cryptography", "PyYAML")},
    }
