"""Offline HTML projection of public decision records."""

import html
import json
from collections import defaultdict
from statistics import mean

from .storage import atomic, read

STYLE = """
:root{color-scheme:light;font-family:"Source Sans 3","Microsoft YaHei",system-ui,sans-serif;color:#202f36;background:#f7f8f5}
*{box-sizing:border-box}body{max-width:1020px;margin:2.5rem auto;padding:0 1.25rem 3rem;line-height:1.6}
h1,h2,h3,h4,p{margin:0 0 .6rem}h1{font-size:clamp(1.6rem,4vw,2.5rem)}h2{margin-top:1.5rem}
.round{border:1px solid #bccac7;border-radius:9px;margin:.8rem 0;background:white;overflow:hidden}
summary{cursor:pointer}summary:focus-visible{outline:3px solid #236b61;outline-offset:-3px}
.round>summary{padding:.8rem 1rem;font-weight:700;background:#eaf1ee}.inside{padding:1rem}
.branches{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin:.9rem 0}
.branch{padding:.75rem 1rem;border-left:4px solid #3a6c86;background:#f0f5f8}.branch.human{border-color:#92734a;background:#f8f5ee}
details.extra{margin:.65rem 0}pre,code{overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#f3f5f4;padding:.8rem}
code,td{font-variant-numeric:tabular-nums}p,summary,td,th{overflow-wrap:anywhere}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:.3rem 0 .85rem}
th,td{text-align:left;padding:.35rem .55rem;border-bottom:1px solid #dce3df}th{color:#344e49}
.route{color:#21594c;font-weight:700}.meta{color:#485d60}img{max-width:100%;height:auto}
.path{display:flex;align-items:center;flex-wrap:wrap;gap:.35rem;margin:.5rem 0 1rem}
.path a,.path-end{padding:.2rem .6rem;background:white;border:1px solid #bacdc7;border-radius:.3rem}
.path a{color:#21594c}.path span{color:#465d58}.path a:focus-visible{outline:2px solid #236b61}
@media(max-width:600px){body{margin:1rem auto;padding:0 .6rem}.branches{grid-template-columns:1fr}.inside{padding:.7rem}}
"""


def esc(value):
    return html.escape(str(value))


def pretty(value):
    return esc(json.dumps(value, ensure_ascii=False, indent=2))


def detail(title, body):
    return f'<details class="extra"><summary>{esc(title)}</summary>{body}</details>'


def table(headings, rows):
    # Cells are always text, including any model-supplied content.
    head = "".join(f'<th scope="col">{esc(v)}</th>' for v in headings)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def page(title, body):
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(title)}</title><style>{STYLE}</style><main><h1>{esc(title)}</h1>{body}</main></html>"
    )


def round_card(title, content, opened):
    return (
        f'<details class="round"{" open" if opened else ""}><summary>{esc(title)}</summary>'
        f'<div class="inside">{content}</div></details>'
    )


def navigation(stops, end):
    if len(stops) < 2:
        return ""
    links = []
    for k, label, outcome in stops:
        links.append(f'<a href="#round-{k}">{esc(label)}</a>')
        if outcome:
            links.append(f"<span>经 {esc(outcome)} →</span>")
    if end:
        links.append(f'<strong class="path-end">{esc(end)}</strong>')
    return '<nav class="path" aria-label="逐轮搜索路径">' + "".join(links) + "</nav>"


def plan_text(plan):
    if not plan["changes"]:
        return "沿用起点参数"
    return "，".join(f"{v['path']} {v['from']} → {v['to']}" for v in plan["changes"])


ACTIONS = {"adopt": "采纳", "edit": "修改", "rewrite": "改写", "skip": "不训练，沿用基线", "stop": "终止"}


def local_round(root, c, k, events, opened):
    records = {(e["event"], e["branch"]): e["payload"] for e in events}
    node = read(root / "nodes" / f"N{k}" / "node.json")
    proposal = records.get(("plan_parsed", None), {}).get("proposal")
    human = records.get(("human_decision", None), {})
    action = human.get("action")
    revealed = records.get(("score_revealed", None))
    choice = records.get(("next_node_chosen", None)) if revealed else None
    done = records.get(("round_complete", None))
    ended = records.get(("experiment_ended", None))
    space = c["mutable_space"]
    evidence = table(
        ["可修改项", "起点值", "允许范围"],
        [
            (
                name,
                node["parameters"][name],
                f"{low} / {high}" if name == "route" else f"{low:.12g} 至 {high:.12g}",
            )
            for name, (low, high) in space.items()
        ],
    )
    budget = c["budget"]
    seeds = node["seeds"]
    meta = (
        f"起点基线均值 {mean(node['baseline']):.8g} · 每种子上限 {budget['steps']} 步"
        f" · 每分支 {budget['seconds']} 秒 · 种子 {', '.join(map(str, seeds))}"
    )
    context = f'<p class="meta" id="round-{k}">{esc(meta)}</p>{evidence}'
    if node["history"]:
        context += detail(
            "决策时已揭晓的历史",
            table(
                ["轮次", "模型均值", "人工均值", "所选分支"],
                [
                    (h["round"], h["comparison"]["A"]["mean"], h["comparison"]["B"]["mean"], h["selected"])
                    for h in node["history"]
                ],
            ),
        )
    for e in events:
        p = e["payload"]
        if e["event"] == "prompt_sent":
            context += detail(f"第 {p['attempt'] + 1} 次提问原文", "<pre>" + pretty(p["messages"]) + "</pre>")
        elif e["event"] == "llm_response_raw":
            receipt = {key: p[key] for key in ("call_id", "usage", "finish_reason") if key in p}
            context += detail(f"第 {p['attempt'] + 1} 次模型调用回执", "<pre>" + pretty(receipt) + "</pre>")
        elif e["event"] == "plan_rejected":
            who = "人工" if e["branch"] == "B" else "模型"
            context += f"<p>{who}方案校验未通过 · {esc(p['error'])}</p>"

    def status(branch):
        if branch == "B" and action in ("skip", "stop"):
            return "未运行"
        if revealed:
            return "已揭晓"
        if ("score_sealed", branch) in records:
            return "已封存"
        if ("rollback_done", branch) in records and ended:
            return "已回滚"
        if ("train_finished", branch) in records:
            return "训练完成"
        return "训练已启动" if ("train_started", branch) in records else "未运行"

    a = f"<h4>A · 模型方案 · {status('A')}</h4>"
    if proposal:
        a += f"<p><strong>{esc(plan_text(proposal['plan']))}</strong></p>"
        for title, field in (("决策理由", "rationale"), ("预期效果", "expected_effect"), ("风险", "risks")):
            a += f"<p>{title} · {esc(proposal[field])}</p>"
    else:
        a += "<p>尚无通过校验的方案。</p>"
    b = f"<h4>B · 人工方案 · {status('B')}</h4>"
    if action:
        b += f"<p><strong>{esc(ACTIONS[action])}</strong></p>"
        if action not in ("skip", "stop"):
            b += f"<p>{esc(plan_text(human['plan']))}</p>"
        if human["diff"]:
            b += detail("相对模型方案的 diff", "<pre>" + esc("\n".join(human["diff"])) + "</pre>")
    elif not ended:
        b += "<p>等待人工决策</p>"
    branches = f'<div class="branches"><section class="branch">{a}</section><section class="branch human">{b}</section></div>'
    result = ""
    if revealed:
        rows = list(
            zip(seeds, node["baseline"], revealed["A"]["scores"], revealed["B"]["scores"], strict=True)
        )
        values = [(s, f"{base:.8f}", f"{av:.8f}", f"{bv:.8f}", f"{av - bv:+.8f}") for s, base, av, bv in rows]
        av, bv = revealed["A"]["scores"], revealed["B"]["scores"]
        values.append(
            (
                "均值",
                f"{mean(node['baseline']):.8f}",
                f"{mean(av):.8f}",
                f"{mean(bv):.8f}",
                f"{mean(a - b for a, b in zip(av, bv, strict=True)):+.8f}",
            )
        )
        result = table(["种子", "基线", "模型 A", "人工 B", "A − B"], values)
        comp = records.get(("comparison", None), {})
        if effects := comp.get("bearing_comparison"):
            devices = effects["devices"]
            result += (
                f"<p>按单根轴承的配对 RMSE，模型方案领先 {effects['devices_favoring_A']} 根，"
                f"人工方案领先 {effects['devices_favoring_B']} 根，共 {len(devices)} 根。</p>"
            )
            result += table(
                ["轴承", "验证行数", "样本占比", "RMSE 差（A − B，分钟）"],
                [
                    (name, d["rows"], f"{d['row_share']:.1%}", f"{d['rmse_A_minus_B']:+.3f}")
                    for name, d in devices.items()
                ],
            )
        if any(comp.get("diagnostics", {}).values()):
            result += detail(
                "相对父节点的诊断指标变化（分支减基线）", "<pre>" + pretty(comp["diagnostics"]) + "</pre>"
            )
    if choice:
        if choice.get("checks"):
            result += detail("父节点晋级门槛与各分支判定", "<pre>" + pretty(choice["checks"]) + "</pre>")
        path = (
            f"{choice['selected']} → {done['next_node']}"
            if done
            else f"已选 {choice['selected']}，等待保存节点"
        )
        result += f'<p class="route">{esc(path)} · 选择策略 {esc(choice["policy"])}</p>'
        selected = choice["selected"]
        if done:
            files = (
                node["files"]
                if selected == "baseline" or (selected == "B" and action == "skip")
                else records[("train_finished", selected)]["files"]
            )
            result += detail(
                "所选 checkpoint 摘要",
                table(
                    ["文件", "SHA-256"],
                    [(name, sha) for name, sha in files.items() if name.endswith(".npz")],
                ),
            )
    elif ended:
        path = f"已结束 · {ended['reason']}"
    elif revealed:
        path = "已揭晓，待选择"
    elif ("score_sealed", "A") in records:
        path = "A 已封存"
    else:
        path = "进行中"
    return round_card(f"第 {k} 轮 · N{k} · {path}", context + branches + result, opened)


def local_view(root, c, events):
    rounds = defaultdict(list)
    started = {e["round"] for e in events if e["event"] == "prompt_sent"}
    for e in events:
        if e["round"] in started:
            rounds[e["round"]].append(e)
    driver = "模拟驱动（mock）" if c["driver"] == "mock" else c["model"]
    metric = "模拟分数 ↑" if c["backend"] == "mock" else ("Macro-F1 ↑" if c["task"] == "A" else "RMSE ↓")
    body = f"<p>{esc(root.name)} · 任务 {esc(c['task'])} · {esc(driver)} · {metric}</p>"
    chosen = {e["round"]: e["payload"]["selected"] for e in events if e["event"] == "next_node_chosen"}
    completed = {e["round"]: e["payload"]["next_node"] for e in events if e["event"] == "round_complete"}
    if started:
        body += navigation(
            [(k, f"N{k}", chosen.get(k)) for k in sorted(started)], completed.get(max(started))
        )
    for k, items in sorted(rounds.items()):
        body += local_round(root, c, k, items, k == max(started))
    return body if rounds else body + "<p>尚未发送本次实验的第一轮提问。</p>"


def write_local_view(root, c, events):
    body = local_view(root, c, events)
    atomic(root / "decisions.html", page("逐轮决策路径", body).encode())
    return body
