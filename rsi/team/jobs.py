import shutil
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

from rsi import planning
from rsi.experiment import compute
from rsi.storage import atomic, digest, encoded, exclusive, read, seal, tree

from .store import identifier, require


class Client:
    def __init__(self, url, token):
        self.http = httpx.Client(
            base_url=url.rstrip("/"), headers={"Authorization": "Bearer " + token}, timeout=45
        )

    def post(self, path, **body):
        response = self.http.post(path, json=body)
        response.raise_for_status()
        return response.json()


@contextmanager
def publication_lock(task):
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(exclusive(task))
                break
            except ValueError as exc:
                if str(exc) != "Experiment is busy":
                    raise
                time.sleep(0.5)
        yield


def calculate(job, artifacts, key):
    root = Path(artifacts) / identifier(job["exp"])
    node = job["node"]
    c = job["config"]
    task = root / ".team" / str(int(job["id"]))
    if job["label"] == "llm":
        task = task / str(int(job["generation"]))
    task.mkdir(parents=True, exist_ok=True)
    with publication_lock(task):
        receipt = task / "complete.json"
        if receipt.exists():
            return read(receipt)
        source = (root / job["ref"]).resolve()
        require(
            source.is_relative_to(root.resolve())
            and tree(source) == node["files"]
            and tree(root / "inputs") == node["data"],
            "Worker snapshot mismatch",
        )
        if job["label"] == "llm":
            history = []
            error = None
            for attempt in range(c["retries"] + 1):
                prompt = planning.messages(c, node, error)
                request_id = digest(encoded([job["exp"], job["k"], job["generation"], attempt, prompt]))
                saved = task / f"reply-{attempt}.json"
                if not saved.exists():
                    atomic(saved, encoded(planning.call(c, prompt, node["parameters"], request_id)))
                reply = read(saved)
                history.append(
                    ["prompt_sent", {"attempt": attempt, "messages": prompt, "request_id": request_id}]
                )
                history.append(["llm_response_raw", dict(attempt=attempt, **reply)])
                try:
                    require(reply.get("finish_reason") in ("stop", None), "Incomplete response")
                    proposal = planning.parse(reply["content"], node["parameters"], c["mutable_space"])
                    break
                except (ValueError, TypeError, KeyError) as exc:
                    error = str(exc)
                    history.append(["plan_rejected", {"attempt": attempt, "error": error}])
            else:
                result = {"trace": history, "exhausted": True}
                atomic(receipt, encoded(result))
                return result
            result = {"trace": history, "proposal": proposal}
        else:
            params = planning.apply(job["plan"], node["parameters"], c["mutable_space"])
            # Publish checkpoint and receipt together; an abandoned partial attempt is never reused.
            published = task / "published"
            if not published.exists():
                with tempfile.TemporaryDirectory(dir=task) as temp:
                    stage = Path(temp) / "out"
                    state = stage / "state"
                    shutil.copytree(source, state)
                    require(tree(state) == node["files"], "Rollback mismatch")
                    values = compute(c, state, root / "inputs", params, True)
                    require(
                        tree(source) == node["files"] and tree(root / "inputs") == node["data"],
                        "Frozen input changed",
                    )
                    commitment = seal(
                        stage / "score.bin",
                        key,
                        values["scores"],
                        values["training_curve"],
                        values["metrics"],
                    )
                    atomic(state / "parameters.json", encoded(params))
                    result = {
                        "cipher": (stage / "score.bin").read_text(),
                        "commitment": commitment,
                        "files": tree(state),
                        "steps": values["steps"],
                        "seconds": values["seconds"],
                    }
                    atomic(stage / "receipt.json", encoded(result))
                    stage.rename(published)
            result = read(published / "receipt.json")
        atomic(receipt, encoded(result))
        return result


def work_once(client, name, artifacts, key):
    job = client.post("/api/worker/claim", worker=name)["job"]
    if not job:
        return False
    stop = threading.Event()
    auth = {"job": job["id"], "lease": job["lease"]}

    def pulse():
        while not stop.wait(15):
            try:
                client.post("/api/worker/heartbeat", **auth)
            except httpx.HTTPError:
                return

    thread = threading.Thread(target=pulse, daemon=True)
    thread.start()
    try:
        try:
            result = calculate(job, artifacts, key)
        except Exception as exc:  # noqa: BLE001 -- return only a failure class across the worker boundary
            receipt = {"error": type(exc).__name__}
        else:
            receipt = {"result": result}
        try:
            client.post("/api/worker/report", **auth, **receipt)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 409:
                raise
    finally:
        stop.set()
        thread.join(timeout=1)
    return True
