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
    source = inputs / "runtime" if (inputs / "runtime").exists() else inputs / "v9"
    sys.path[:0] = [str(source), str(source / "official-sdk")]
    import contest_submission as app

    key = c["task"]
    model = app.backend(key).load(state)

    metadata = []

    def data(name):
        with (inputs / name).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if name == "validation.jsonl":
            metadata.extend(row.get("meta") or {} for row in rows)
        return app.rows_data(rows, model)

    valid = data("validation.jsonl")
    used = 0
    losses = []
    if train:
        training = data("train.jsonl")
        if set(training["ids"]) & set(valid["ids"]):
            raise ValueError("Training and validation IDs overlap")
        if (
            key in ("B", "C")
            and training.get("group_membership_known")
            and valid.get("group_membership_known")
            and set(training["groups"]) & set(valid["groups"])
        ):
            raise ValueError("Training and validation physical devices overlap")
        per_epoch = math.ceil(len(training["y"]) / model.meta["batch_size"])
        epochs = min(budget["epochs"], budget["steps"] // per_epoch)
        if epochs < 1:
            raise ValueError("Step budget cannot fit one complete epoch")
        model.meta["seed"] = seed
        from .config import POLYNOMIAL_STRENGTH

        strength = POLYNOMIAL_STRENGTH.get(params.get("route"))
        anchored = strength is not None
        teacher = None
        if anchored:
            from source_polynomial import initialize

            plan = json.loads((inputs / "v15-plan.json").read_bytes())
            plan.update(training_seed=seed, distill_weight=10.0, learning_rate=params["learning_rate"])
            # Keep the inherited width. Migration appends zero-influence features without resetting Adam.
            plan["hidden"] = model.meta["hidden"]
        else:
            plan = app.plans_for(key, model)["clean_polish"] | {
                k: v for k, v in params.items() if k != "route"
            }
        if key == "A":
            model.meta["learning_rate"] = plan["learning_rate"]
        else:
            worker = importlib.import_module(app.PACKAGES[key] + ".worker")
            if anchored:
                import numpy as np

                parent_prediction = model.predict(training["x"])
            worker.migrate(model, training["x"], plan)
            if anchored:
                teacher = model.forward(model.normalized(training["x"]))[1][:, 0].copy()
                initialize(
                    model, training["x"], training["y"], {"count": 20, "alpha": 1000.0, "strength": strength}
                )
                np.testing.assert_allclose(
                    model.predict(training["x"]), parent_prediction, rtol=1e-10, atol=1e-9
                )
        start = model.meta["steps"]
        for epoch in range(epochs):
            previous = app.epoch_snapshot(model, model)
            if key == "A":
                loss = model.fit(
                    training["x"],
                    training["y"],
                    1,
                    class_weights=plan["class_weights"],
                    input_dropout=plan["input_dropout"],
                )[0]
            elif anchored:
                rate = params["learning_rate"] * (
                    0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * epoch / max(1, epochs - 1)))
                )
                plan["learning_rate"] = model.meta["learning_rate"] = rate
                loss, _ = worker.fit_epoch(model, training, plan, teacher)
                # Changing routes must preserve the inherited predictor until its first real update.
                head = model.meta["source_polynomial"]
                if head["max_strength"] != strength:
                    head["max_strength"] = strength
                    head["strength"] = strength * min(1.0, head["steps"] / head["ramp_epochs"])
                    model.validate()
            else:
                loss, _ = worker.fit_epoch(model, training, plan)
            losses.append(float(loss))
            app.require_epoch_update(model, previous)
        used = model.meta["steps"] - start
        if used != per_epoch * epochs:
            raise ValueError("Unexpected optimizer step count")
        if key in ("A", "C") and "route" in params:
            # Refit the source readout only after the matched inherited backbone has actually updated.
            module = importlib.import_module(app.PACKAGES[key] + ".model")
            module.fit_sensor_readout(model, training["x"], training["y"], params["route"], seed)
        pending = state.with_suffix(".pending.npz")
        model.save(pending)
        pending.replace(state)
        model = app.backend(key).load(state)
    from .metrics import validation_metrics

    metrics = validation_metrics(key, model, valid, metadata)
    return metrics["macro_f1" if key == "A" else "rmse"], used, losses, metrics


def main():
    request = json.load(sys.stdin)
    work, inputs = Path.cwd(), Path(request["inputs"])
    c, training = request["config"], request["train"]
    scores, steps, curves, metrics = [], [], [], []
    started = time.monotonic()
    for seed in c["seeds"]:
        state = work / f"{seed}.npz"
        args = (seed, state, request["parameters"], training, c["budget"])
        if c["backend"] == "mock":
            value, used, losses = mock(*args)
            metrics.append({"score": value})
        else:
            value, used, losses, diagnostic = ptr(*args, c, inputs)
            metrics.append(diagnostic)
        if not math.isfinite(value):
            raise ValueError("Non-finite evaluation")
        scores.append(value)
        steps.append(used)
        curves.append(losses)
    print(
        json.dumps(
            {
                "scores": scores,
                "metrics": metrics,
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
