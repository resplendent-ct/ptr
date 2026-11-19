"""One trusted compute process. JSON via pipes; no evaluation files or logs."""

import importlib
import json
import math
import random
import sys
import time
from pathlib import Path


def mock(seed, state, params, train, budget):
    weight = json.loads(state.read_bytes())
    steps = 0
    if train:
        rng = random.Random((seed << 32) + weight["updates"])
        steps = budget["steps"]
        rate = params["learning_rate"] * (1 - params.get("input_dropout", 0))
        weight["w"] += (1 - weight["w"]) * (1 - math.exp(-rate * steps)) * rng.uniform(0.92, 1.08)
        weight["updates"] += steps
        state.write_text(json.dumps(weight), encoding="utf-8")
    loss = (1 - weight["w"]) ** 2
    return 1 - loss, steps, [loss] if train else []


def ptr(seed, state, params, train, budget, c, inputs):
    source = inputs / "v9"
    sys.path[:0] = [str(source), str(source / "official-sdk")]
    import contest_submission as app

    key = c["task"]
    model = app.backend(key).load(state)

    def data(name):
        with (inputs / name).open(encoding="utf-8") as stream:
            return app.rows_data((json.loads(line) for line in stream if line.strip()), model)

    valid = data("validation.jsonl")
    used = 0
    losses = []
    if train:
        training = data("train.jsonl")
        if set(training["ids"]) & set(valid["ids"]):
            raise ValueError("Training and validation IDs overlap")
        per_epoch = math.ceil(len(training["y"]) / model.meta["batch_size"])
        epochs = min(budget["epochs"], budget["steps"] // per_epoch)
        if epochs < 1:
            raise ValueError("Step budget cannot fit one complete epoch")
        model.meta["seed"] = seed
        plan = app.plans_for(key, model)["clean_polish"] | params
        if key == "A":
            model.meta["learning_rate"] = plan["learning_rate"]
        else:
            worker = importlib.import_module(app.PACKAGES[key] + ".worker")
            worker.migrate(model, training["x"], plan)
        start = model.meta["steps"]
        for _ in range(epochs):
            previous = app.epoch_snapshot(model, model)
            if key == "A":
                loss = model.fit(
                    training["x"],
                    training["y"],
                    1,
                    class_weights=plan["class_weights"],
                    input_dropout=plan["input_dropout"],
                )[0]
            else:
                loss, _ = worker.fit_epoch(model, training, plan)
            losses.append(float(loss))
            app.require_epoch_update(model, previous)
        used = model.meta["steps"] - start
        if used != per_epoch * epochs:
            raise ValueError("Unexpected optimizer step count")
        pending = state.with_suffix(".pending.npz")
        model.save(pending)
        pending.replace(state)
        model = app.backend(key).load(state)
    metrics = app.measure(key, model, valid)
    return metrics["macro_f1" if key == "A" else "rmse"], used, losses


def main():
    request = json.load(sys.stdin)
    work, inputs = Path.cwd(), Path(request["inputs"])
    c, training = request["config"], request["train"]
    scores, steps, curves = [], [], []
    started = time.monotonic()
    for seed in c["seeds"]:
        state = work / f"{seed}.npz"
        args = (seed, state, request["parameters"], training, c["budget"])
        value, used, losses = mock(*args) if c["backend"] == "mock" else ptr(*args, c, inputs)
        if not math.isfinite(value):
            raise ValueError("Non-finite evaluation")
        scores.append(value)
        steps.append(used)
        curves.append(losses)
    print(
        json.dumps(
            {
                "scores": scores,
                "steps": steps,
                "training_curve": curves,
                "seconds": time.monotonic() - started,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - sanitize exceptions at the private process boundary
        trace = exc.__traceback__
        while trace.tb_next is not None:
            trace = trace.tb_next
        print(json.dumps({"error_type": type(exc).__name__, "function": trace.tb_frame.f_code.co_name}))
        raise SystemExit(1)
