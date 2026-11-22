import base64
import html
import io
import json
import os
import tempfile

import yaml

from .decision_view import page, write_local_view
from .storage import Journal, atomic


def report(root):
    with tempfile.TemporaryDirectory() as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            return render(root)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous


def render(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = Journal(root).events
    c = yaml.safe_load((root / "config.snapshot.yaml").read_bytes())
    rounds = sorted({e["round"] for e in events if e["event"] == "prompt_sent"})
    comps = {e["round"]: e["payload"] for e in events if e["event"] == "comparison"}
    selected = {e["round"]: e["payload"]["selected"] for e in events if e["event"] == "next_node_chosen"}
    x = sorted(comps)
    affected = {e["round"] for e in events if e["event"] == "peek"}
    team = any(e["event"] in ("state_changed", "legacy_imported") for e in events)
    direction = -1 if c["backend"] == "ptr" and c["task"] in ("B", "C") else 1
    measure = "mock score" if c["backend"] == "mock" else "macro-F1" if direction == 1 else "RMSE"

    def series(label, field):
        return [comps[k][label][field] for k in x]

    sections = []

    def section(title, text, code=False):
        sections.append((title, text, code))

    reason = next((e["payload"]["reason"] for e in events if e["event"] == "experiment_ended"), "in progress")
    if team:
        valid = [k for k in x if k not in affected]
        excluded = ", ".join(map(str, sorted(affected))) or "无"
        section(
            "软盲评审计",
            f"盲评受影响的轮次：{excluded}。盲评有效统计纳入 {len(valid)}/{len(x)} 个已揭晓轮次。",
        )
        pairs = [v["A_B"]["mean"] for k in valid for v in comps[k].get("pairs", {"B": comps[k]}).values()]
        if pairs:
            section(
                "盲评有效的配对比较",
                f"模型相对人工方案的平均原始差值 {sum(pairs) / len(pairs):+.8g}，共 {len(pairs)} 对分支。每对分支等权。",
            )
    section(
        "实验", f"{root.name} | 后端 {c['backend']} | 驱动 {c['driver']} | 指标 {measure} | 状态 {reason}"
    )
    if selected:
        ks = sorted(selected)
        gain = direction * (comps[ks[-1]][selected[ks[-1]]]["mean"] - comps[ks[0]]["baseline"]["mean"])
        diffs = [comps[k]["A_B"]["mean"] * direction for k in ks]
        wins = sum(v > 0 for v in diffs)
        ties = sum(v == 0 for v in diffs)
        section(
            "沿所选路径的结论",
            f"已选择 {len(ks)} 轮，最终相对初始基线的改善为 {gain:+.8g}。"
            f"按主指标的均值，模型方案领先 {wins} 轮，人工方案领先 {len(ks) - wins - ties} 轮，平分 {ties} 轮。"
            "区间为种子间最小值至最大值。"
            + (" 单种子仅作描述。" if len(c["seeds"]) == 1 else " A−B 按相同种子配对。"),
        )
    else:
        section("沿所选路径的结论", "尚无已选择的完整轮次。")
    for k in rounds:
        public = [
            e
            for e in events
            if e["round"] == k
            and e["event"]
            in (
                "prompt_sent",
                "plan_rejected",
                "llm_response_raw",
                "plan_parsed",
                "human_decision",
                "rollback_done",
                "train_started",
                "train_finished",
                "score_sealed",
                "score_revealed",
                "comparison",
                "next_node_chosen",
                "peek",
                "decision_locked",
                "additional_human_decision",
                "vote_cast",
                "comment_added",
            )
        ]
        for e in public:
            section(
                f"第 {k} 轮 · {e['event']}" + (" · " + e["branch"] if e["branch"] else ""),
                json.dumps(e["payload"], ensure_ascii=False, indent=2),
                True,
            )
    figures = []

    def figure(name, title, ylabel):
        fig, ax = plt.subplots(figsize=(7.8, 3.2), layout="constrained")
        ax.set(title=title, xlabel="Round", ylabel=ylabel)
        ax.grid(axis="y", alpha=0.2)
        if x:
            ax.set_xticks(x)
        figures.append((name, title, fig))
        return ax

    ax = figure("scores", "Paired scores by round", measure)
    for label in ("baseline", "A", "B"):
        ax.plot(x, series(label, "mean"), marker="o", label=label)
        ax.fill_between(x, series(label, "low"), series(label, "high"), alpha=0.12)
    ax.legend()
    ax = figure("paired-difference", "Paired mean difference", "A minus B")
    ax.bar(x, series("A_B", "mean"))
    ax.axhline(0, color="#555", lw=0.8)
    ax = figure("cumulative", "Cumulative selected-path improvement", "Improvement")
    ks = sorted(selected)
    gains = [direction * (comps[k][selected[k]]["mean"] - comps[ks[0]]["baseline"]["mean"]) for k in ks]
    ax.plot([0] + ks, [0] + gains, marker="o")
    ax = figure("budget", "Score and measured compute time", measure)
    ax.set_xlabel("Worker seconds per branch")
    ax.set_xticks([], minor=False)
    from matplotlib.ticker import AutoLocator

    ax.xaxis.set_major_locator(AutoLocator())
    times = {
        (e["round"], e["branch"]): e["payload"]["seconds"] for e in events if e["event"] == "train_finished"
    }
    for label in ("A", "B"):
        ax.scatter([times.get((k, label), 0) for k in x], series(label, "mean"), label=label)
    ax.legend()
    ax = figure("edit-size", "Human edits and paired difference", "A minus B")
    sizes = {
        e["round"]: sum(
            s.startswith(("+", "-")) and not s.startswith(("+++", "---")) for s in e["payload"]["diff"]
        )
        for e in events
        if e["event"] == "human_decision"
    }
    ax.set_xlabel("Added + removed JSON lines")
    ax.xaxis.set_major_locator(AutoLocator())
    ax.scatter([sizes[k] for k in x], series("A_B", "mean"))
    if team:
        ax = figure("deciders", "Score by decision maker", measure)
        actors = sorted(
            {who for k in x for label, who in comps[k].get("authors", {}).items() if label != "A"}
        )
        for actor in actors:
            points = [
                (k, comps[k][label]["mean"])
                for k in x
                for label, who in comps[k].get("authors", {}).items()
                if who == actor
            ]
            ax.scatter(*zip(*points), label=actor)
        if actors:
            ax.legend()
        for name, _, fig in figures:
            chart = fig.axes[0]
            for k in sorted(affected.intersection(x)):
                if name in ("budget", "edit-size"):
                    for label in ("A", "B") if name == "budget" else ("A_B",):
                        location = times.get((k, label), 0) if name == "budget" else sizes[k]
                        chart.scatter(location, comps[k][label]["mean"], marker="x", s=100, color="crimson")
                        chart.annotate(
                            f"R{k} peek", (location, comps[k][label]["mean"]), color="crimson", fontsize=8
                        )
                else:
                    chart.axvspan(k - 0.13, k + 0.13, color="crimson", alpha=0.15)
                    chart.text(
                        k,
                        0.98,
                        f"R{k} peek",
                        transform=chart.get_xaxis_transform(),
                        va="top",
                        ha="center",
                        color="crimson",
                        fontsize=8,
                    )
    md = ["# RSI 实验报告", "[逐轮决策路径](decisions.html)"]
    body = ["<h2>逐轮决策路径</h2>", write_local_view(root, c, events), "<h2>实验图表</h2>"]
    for name, title, fig in figures:
        png = io.BytesIO()
        fig.savefig(png, format="png", dpi=120)
        plt.close(fig)
        data = png.getvalue()
        atomic(root / "charts" / (name + ".png"), data)
        md.append(f"![{title}](charts/{name}.png)")
        body.append(f"<img alt='{title}' src='data:image/png;base64,{base64.b64encode(data).decode()}'>")
    for title, content, code in sections:
        # Indented Markdown code blocks also safely contain arbitrary model-provided backticks.
        md += ["## " + title, "\n".join("    " + s for s in content.splitlines()) if code else content]
        tag = "pre" if code else "p"
        body.append(f"<h2>{html.escape(title)}</h2><{tag}>{html.escape(content)}</{tag}>")
    atomic(root / "report.md", ("\n\n".join(md) + "\n").encode())
    atomic(root / "report.html", page("RSI 实验报告", "\n".join(body)).encode())
