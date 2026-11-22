"""Render a saved contest history, joining exported model inputs by call ID."""

import json

from .decision_view import detail, esc, navigation, page, pretty, round_card, table
from .storage import atomic, read


def contest_round(directory, task, record, opened):
    k = record["round"]
    family = record["family"]
    inputs_file = directory / f"{task}-round-{k}-model-inputs.json"
    model = f'<p id="round-{k}">模型绑定 · <code>{esc(record["model_binding"])}</code></p>'
    attempts = record.get("model_attempts", [])
    training = record["training"]
    before = (training or {}).get("parent")
    if inputs_file.exists():
        inputs = read(inputs_file)
        if not isinstance(inputs, list) or [v["call_id"] for v in inputs] != [v["call_id"] for v in attempts]:
            raise ValueError(f"Round {k}: model inputs differ from recorded receipts")
        accepted = next((v for v in inputs if v["call_id"] == record["model_call_id"]), None)
        if accepted is None:
            raise ValueError(f"Round {k}: missing input for selected call")
        context = json.loads(next(m["content"] for m in accepted["messages"] if m["role"] == "user"))
        plans = context["plans"]
        if (
            context["dataset"] != task
            or context["round"] != k
            or not isinstance(plans, dict)
            or family not in {*plans, "retain_parent"}
        ):
            raise ValueError(f"Round {k}: model input disagrees with history")
        before = context["parent_validation"]
        routes = []
        for name in [*plans, "retain_parent"]:
            status = "未运行"
            if name == family:
                status = "已选择 · 保留父节点" if name == "retain_parent" else "已选择"
            routes.append((name, status))
        model += table(["当时可选策略", "本轮执行"], routes)
        model += detail("候选策略的训练参数", f"<pre>{pretty(plans)}</pre>")
        for i, item in enumerate(inputs, 1):
            model += detail(
                f"第 {i} 次提问原文 · 输出上限 {item['max_tokens']} tokens",
                f"<pre>{pretty(item['messages'])}</pre>",
            )
    else:
        model += "<p>这份历史未保存提问原文与完整候选清单。</p>"

    model += (
        f'<div class="branches"><section class="branch"><h4>模型选择 · {esc(family)}</h4>'
        f'<p>{esc(record["model_reason"])}</p></section><section class="branch human">'
        f"<h4>harness 最终选择</h4><p>{esc(record['decision'])}</p>"
        f"<p>所选产物 · <code>{esc(record['selected_artifact_id'])}</code></p></section></div>"
    )
    if before:
        selected = (training or {}).get("selected", {})
        model += table(
            ["公开验证指标", "父节点", "训练记录中的所选状态"],
            [(name, value, selected.get(name, "未训练")) for name, value in before.items()],
        )
    if training:
        model += f"<p>训练 {esc(training['epochs'])} 个 epoch · 最优 epoch {esc(training['best_epoch'])}</p>"
    if attempts:
        model += detail(
            "模型调用与重试",
            table(
                ["尝试", "调用 ID", "校验", "输入 tokens", "输出 tokens", "总 tokens"],
                [
                    (
                        v["attempt"],
                        v["call_id"],
                        v.get("error") or v["status"],
                        v.get("usage", {}).get("prompt_tokens", "未记录"),
                        v.get("usage", {}).get("completion_tokens", "未记录"),
                        v.get("usage", {}).get("total_tokens", "未记录"),
                    )
                    for v in attempts
                ],
            ),
        )
    model += detail("父 checkpoint SHA-256", f"<code>{esc(record['parent_sha256'])}</code>")
    return round_card(f"第 {k} 轮 · {family} → {record['selected_artifact_id']}", model, opened)


def contest_report(history, output):
    if output.suffix.lower() != ".html" or output.resolve() == history.resolve():
        raise ValueError("Choose a separate .html output file")
    data = read(history)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty saved-state history array")
    try:
        profile = data[0]["profile"]
        if profile not in ("A-Tuning", "B-Tuning", "C-Tuning"):
            raise ValueError("Unknown contest profile")
        task = profile[0]
        body = f"<p>任务 {task} · 来源 {esc(history.name)} · 比赛 harness 决策记录</p>"
        # Round order does not certify that the host supplied the previously selected checkpoint.
        body += navigation([(v["round"], f"第 {v['round']} 轮", None) for v in data], None)
        last = 0
        for i, record in enumerate(data):
            k = record["round"]
            if record["profile"] != profile or type(k) is not int or k <= last:
                raise ValueError("Expected increasing rounds from one task")
            body += contest_round(history.parent, task, record, i == len(data) - 1)
            last = k
    except (KeyError, TypeError, StopIteration, AttributeError) as exc:
        raise ValueError("Malformed contest history or model input") from exc
    atomic(output, page("比赛决策路径", body).encode())
