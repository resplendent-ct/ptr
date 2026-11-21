"""Verify the local final image with network disabled and read-only mounts."""
import argparse
import json
import math
from pathlib import Path
import selectors
import subprocess
from types import SimpleNamespace

import contest_submission as app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--image", default="ptr-harness:parentfix-abc-v9-sdk104")
    args = parser.parse_args()
    image = json.loads(subprocess.check_output(
        [args.docker, "image", "inspect", args.image], text=True))[0]
    assert image["Os"] == "linux" and image["Architecture"] == "amd64"
    base = [args.docker, "run", "--rm", "--platform", "linux/amd64", "--network", "none",
            "--read-only", "--cpus", "2", "--memory", "4g", "--tmpfs", "/tmp"]
    described = json.loads(subprocess.check_output(base + [args.image, "describe"], text=True))
    assert described["sdk_version"] == "1.0.4"
    assert described["protocol"] == "contest.harness.workspace.v2"
    packages = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1",
                "C": "cpu-c-guide-20261110-v1"}
    verified = {}
    for key, package in packages.items():
        folder = args.data_root.resolve() / package
        rows = []
        with (folder / "public/validation.jsonl").open() as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
                if len(rows) == 3:
                    break
        task = "classification" if key == "A" else "regression"
        command = base + ["-i", "--mount",
            f"type=bind,source={folder / 'checkpoint.npz'},target=/model/checkpoint.npz,readonly",
            "-e", "CONTEST_ARTIFACT_PATH=/model/checkpoint.npz",
            "-e", "CONTEST_DATASET_KEY=" + key, "-e", "CONTEST_TASK=" + task,
            args.image, "predict"]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, bufsize=1)
        difference = 0.0
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout, selectors.EVENT_READ)
                for row in rows:
                    inputs = row["inputs"]
                    process.stdin.write(json.dumps(dict(task=task, inputs=inputs)) + "\n")
                    process.stdin.flush()
                    assert ready.select(60), "Image did not flush a prediction before EOF: " + key
                    line = process.stdout.readline()
                    assert line, "Image closed prediction stream: " + key
                    actual = json.loads(line)["outputs"]
                    expected = app.predict(SimpleNamespace(dataset_key=key, task=task, inputs=inputs), folder)
                    if key == "A":
                        assert [x["label"] for x in actual] == [x["label"] for x in expected]
                        pairs = [(a["score"], b["score"]) for a, b in zip(actual, expected)]
                    else:
                        pairs = [(actual["value"], expected["value"])]
                    assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10) for a, b in pairs)
                    difference = max(difference, *(abs(a - b) for a, b in pairs))
            process.stdin.close()
            assert process.wait(timeout=30) == 0, process.stderr.read()
            assert process.stdout.read() == ""
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for stream in (process.stdin, process.stdout, process.stderr):
                stream.close()
        verified[key] = dict(predictions=3, flushed_before_next_input=True,
                             maximum_difference_from_local=difference, passed=True)
        print(json.dumps({key: verified[key]}), flush=True)
    report = dict(image=args.image, image_id=image["Id"], platform="linux/amd64",
                  description=described, network="none", root_read_only=True,
                  cpu_limit=2, memory_limit_gib=4, datasets=verified,
                  scope="Offline image version and streaming prediction checks; not platform scores")
    (Path(__file__).resolve().parent / "verification-linux.json").write_text(
        json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
