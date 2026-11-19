"""Supplement the private worker pipe with a pre-reveal public-output leak check."""
import re
from statistics import mean


def audit(root, events, k, scores, node):
    known = set(node["baseline"])
    for e in events:
        if e["event"] == "score_revealed":
            for branch in ("A","B"):
                earlier = e["payload"][branch]["scores"]
                known.update([*earlier,mean(earlier),min(earlier),max(earlier)])
    # A number already disclosed (or a small integer in a budget) has no unique provenance.
    # Structured metric labels in newly generated logs are still checked below.
    probes = set()
    for value in [*scores, mean(scores)]:
        if value in known:
            continue
        for literal in (repr(value), format(value, ".8f"), format(value, ".6f")):
            if len(literal.strip("-").replace(".","").rstrip("0")) >= 5:
                probes.add(literal)
    metric = re.compile(r'(?i)(?:\b(?:sealed_score|branch_a_score|a_score|score_A)\b)["\s:=]+-?\d')
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if not path.is_file() or rel.parts[0] in ("sealed","inputs","charts") or path.suffix == ".npz":
            continue
        if path.name == ".lock":
            continue
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if any(re.search(r"(?<![0-9.])"+re.escape(v)+r"(?![0-9.])",line) for v in probes) or metric.search(line):
                    raise ValueError("Pre-reveal score leak detected in " + str(rel))
