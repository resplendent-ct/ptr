"""Supplement the private worker pipe with a pre-reveal public-output leak check."""

import re
from statistics import mean


def audit(root, events, k, scores, node):
    known = set(node["baseline"])
    for e in events:
        if e["event"] == "score_revealed":
            for branch in ("A", "B"):
                earlier = e["payload"][branch]["scores"]
                known.update([*earlier, mean(earlier), min(earlier), max(earlier)])
    # A number already disclosed (or a small integer in a budget) has no unique provenance.
    # Structured metric labels in newly generated logs are still checked below.
    probes = set()
    for value in [*scores, mean(scores)]:
        if value in known:
            continue
        for literal in (repr(value), format(value, ".8f"), format(value, ".6f")):
            if len(literal.strip("-").replace(".", "").rstrip("0")) >= 5:
                probes.add(literal)
    metric = re.compile(r'(?i)(?:\b(?:sealed_score|branch_a_score|a_score|score_A)\b)["\s:=]+-?\d')
    exact = {str(value) for value in [*scores, mean(scores)]}
    plain_line = re.compile(r"(?i)^\s*(?:(?:A|score|result|成绩|分数)\s*[:=]\s*)?(-?[\d.]+)\s*$")
    for event in events:
        if (
            event["round"] == k
            and event["event"] == "train_finished"
            and event["payload"].keys() != {"seconds", "steps", "files"}
        ):
            raise ValueError("Unexpected public training result fields before reveal")
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if not path.is_file() or rel.parts[0] in ("sealed", "inputs", "charts") or path.suffix == ".npz":
            continue
        if path.name == ".lock":
            continue
        auxiliary_log = path.suffix in (".log", ".txt", ".out", ".err") and path.name != "terminal.log"
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if path.name == "terminal.log":
                    match = plain_line.fullmatch(line)
                    if match and match[1] in exact and float(match[1]) not in known:
                        raise ValueError("Pre-reveal score leak detected in terminal.log")
                literals = probes | exact if auxiliary_log else probes
                if any(
                    re.search(r"(?<![0-9.])" + re.escape(v) + r"(?![0-9.])", line) for v in literals
                ) or metric.search(line):
                    raise ValueError("Pre-reveal score leak detected in " + str(rel))
