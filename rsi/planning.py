import json
import math
import os
import subprocess
import sys
import urllib.request

from .storage import digest, encoded

SYSTEM = (
    "你是一个训练方案设计者。你会收到当前实验的目标、当前节点的状态、已经揭晓的历史轮次结果，"
    "以及你被允许修改的参数范围。请基于这些信息提出下一轮训练方案。你只能修改“可修改项”里列出的内容，"
    "不得触碰评测相关的任何内容。你看不到尚未揭晓的成绩，也不要去猜测它。请严格按给定的 JSON 格式输出。"
)
SCHEMA = {
    "analysis": "当前状况摘要",
    "plan": {"changes": [{"path": "...", "from": 0, "to": 0}]},
    "expected_effect": "预期效果与依据",
    "risks": "风险",
    "confidence": 0.0,
    "rationale": "简明决策理由",
}


def messages(c, node, error=None):
    summary = {k: node[k] for k in ("node_id", "parameters", "baseline", "seeds", "training_summary")}
    if node.get("metrics"):
        from .metrics import brief

        summary["public_diagnostics"] = [brief(m) for m in node["metrics"]]
    summary.update(
        data_sha256=digest(encoded(node["data"])),
        code_commit=node["environment"]["commit"],
        checkpoints=node["files"],
        backend=c["backend"],
        task=c["task"],
    )
    sections = [
        ("实验目标", c["goal"]),
        ("当前节点摘要", summary),
        ("历史轮次（仅含已揭晓结果）", node["history"]),
        ("可修改项与范围", c["mutable_space"]),
        ("本轮预算", c["budget"]),
        ("输出格式（JSON）", SCHEMA),
    ]
    descriptions = {
        "gas_absolute": "六类，绝对传感器响应",
        "gas_relative": "六类，每次测量去除传感器共同幅度",
        "gas_dynamics": "六类，按瞬态响应匹配训练样本",
        "gas_kinetics": "六类，按同传感器瞬态与稳态的比值匹配",
        "gas_pair_kinetics": "同一响应比值预测头，仅在骨干首选乙醇或乙醛时重分配两类概率",
        "engine_global": "所有工况共享传感器均值和尺度，拟合完整剩余寿命",
        "engine_regime": "按源训练工况中心标准化传感器，拟合完整剩余寿命",
        "engine_residual": "按源训练工况标准化，拟合续训后骨干的剩余误差",
    }
    routes = {r: descriptions[r] for r in c["mutable_space"].get("route", []) if r in descriptions}
    if routes:
        sections.insert(-2, ("候选训练方法", routes))
    if error:
        sections.append(("上次校验错误，请修正", error))
    body = "\n\n".join(
        "# " + title + "\n" + (v if isinstance(v, str) else encoded(v).decode()) for title, v in sections
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def apply(plan, current, space):
    if not isinstance(plan, dict) or plan.keys() != {"changes"} or not isinstance(plan["changes"], list):
        raise ValueError("Expected plan.changes array")
    new = current.copy()
    seen = set()
    for change in plan["changes"]:
        if not isinstance(change, dict) or change.keys() != {"path", "from", "to"}:
            raise ValueError("Expected path/from/to")
        path = change["path"]
        if not isinstance(path, str) or path not in space or path in seen:
            raise ValueError("Forbidden or duplicate path: " + str(path))
        value = change["to"]
        if type(change["from"]) is bool or change["from"] != current[path]:
            raise ValueError("Stale starting value: " + path)
        low, high = space[path]
        allowed = value in space[path] if path == "route" else number(value) and low <= value <= high
        if not allowed:
            raise ValueError("Value outside allowed range: " + path)
        seen.add(path)
        new[path] = value
    return new


def parse(raw, current, space):
    result = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(result, dict) or result.keys() != SCHEMA.keys():
        raise ValueError("Reply must match the output schema")
    for field in ("analysis", "rationale", "risks", "expected_effect"):
        if not isinstance(result[field], str) or not result[field].strip():
            raise ValueError("Missing text: " + field)
    if not number(result["confidence"]) or not 0 <= result["confidence"] <= 1:
        raise ValueError("confidence outside [0,1]")
    apply(result["plan"], current, space)
    return result


def call(c, prompt, current, request_id):
    if c["driver"] == "mock":
        path = "route" if "route" in c["mutable_space"] else next(iter(c["mutable_space"]))
        low, high = c["mutable_space"][path]
        value = (
            (high if current[path] == low else low)
            if path == "route"
            else max(low, min(high, current[path] * 1.2))
        )
        result = dict(
            SCHEMA,
            analysis="Inspect the current baseline.",
            rationale="Compare the other registered route at the same budget."
            if path == "route"
            else "Test a bounded parameter increase.",
            expected_effect="Measure paired validation change.",
            risks="May overshoot.",
            confidence=0.55,
            plan={"changes": [{"path": path, "from": current[path], "to": value}]},
        )
        return {
            "content": encoded(result).decode(),
            "usage": {"completion_tokens": 0, "prompt_tokens": 0},
            "call_id": request_id,
            "thinking": [],
            "finish_reason": "stop",
        }
    request = {
        "endpoint": c["endpoint"],
        "model": c["model"],
        "prompt": prompt,
        "budget": c["budget"],
        "request_id": request_id,
    }
    # Bound the complete HTTP exchange even if the server continuously trickles bytes.
    try:
        result = subprocess.run(
            [sys.executable, "-m", "rsi.planning"],
            input=encoded(request),
            capture_output=True,
            timeout=c["budget"]["seconds"],
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError("Driver receipt unavailable. Resume to resolve this request.") from exc
    return json.loads(result.stdout)


def gateway(endpoint, model, prompt, budget, request_id):
    body = {"model": model, "messages": prompt, "temperature": 0, "max_tokens": budget["output_tokens"]}
    headers = {"Content-Type": "application/json", "Idempotency-Key": request_id}
    if os.environ.get("RSI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["RSI_API_KEY"]
    req = urllib.request.Request(endpoint, data=encoded(body), headers=headers)
    with urllib.request.urlopen(req, timeout=budget["seconds"]) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        return {"content": None, "thinking": [], "usage": {}, "finish_reason": "receipt_too_large"}
    try:
        data = json.loads(raw)
        choice = data["choices"][0]
        message = choice["message"]
        if not isinstance(message, dict):
            raise TypeError
    except (KeyError, ValueError, IndexError, TypeError):
        return {
            "content": raw.decode(errors="replace"),
            "thinking": [],
            "usage": {},
            "finish_reason": "invalid_receipt",
        }
    # Provider-supplied public content and explanation/summary blocks retain their wire structure.
    content = message.get("content")
    blocks = (
        [v for v in content if isinstance(v, dict) and v.get("type") in ("thinking", "reasoning_summary")]
        if isinstance(content, list)
        else []
    )
    for field in ("thinking", "reasoning_content", "reasoning_summary"):
        if field in message:
            blocks.append({field: message[field]})
    if isinstance(content, list):
        content = "".join(
            v["text"]
            for v in content
            if isinstance(v, dict)
            and isinstance(v.get("text"), str)
            and v.get("type") in ("text", "output_text")
        )
    return {
        "content": content,
        "thinking": blocks,
        "usage": data.get("usage", {}),
        "call_id": data.get("id"),
        "finish_reason": choice.get("finish_reason"),
        "message": message,
    }


if __name__ == "__main__":
    sys.stdout.buffer.write(encoded(gateway(**json.load(sys.stdin.buffer))))
