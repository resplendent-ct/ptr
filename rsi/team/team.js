"use strict";
const view = document.querySelector("#view"),
  nav = document.querySelector("#nav"),
  notice = document.querySelector("#notice");
let token = sessionStorage.getItem("rsi-member") || "",
  stream,
  version,
  changed = false,
  generation = 0;
const esc = (x) =>
  String(x ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const info = (title, data) =>
  "<details><summary>" +
  esc(title) +
  "</summary><pre>" +
  esc(typeof data === "string" ? data : JSON.stringify(data, null, 2)) +
  "</pre></details>";
const link = (path, title) =>
  '<a href="#' + esc(path) + '">' + esc(title) + "</a>";
const date = (t) => (t ? new Date(t * 1000).toLocaleString() : "—");
const option = (x) => "<option>" + esc(x) + "</option>";
const states = {
  LLM_PENDING: "等待模型",
  LLM_DONE: "模型已提案",
  BRANCH_A_RUNNING: "模型分支训练中",
  A_SEALED: "A 已封存",
  AWAITING_DECISIONS: "独立决策中",
  DECISIONS_LOCKED: "方案已锁定，等待投票",
  BRANCH_B_RUNNING: "人工分支训练中",
  REVEALABLE: "可以揭晓",
  REVEALED: "已揭晓，等待选择",
  NEXT_NODE_CHOSEN: "已选择起点",
  ARCHIVED: "历史实验",
};
const title = (s) => states[s] || s;
async function request(path, body) {
  const r = await fetch(path, {
    headers: {
      Authorization: "Bearer " + token,
      ...(body ? { "Content-Type": "application/json" } : {}),
    },
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    if (r.status === 401) logout();
    throw Error((await r.json()).detail || r.statusText);
  }
  return r;
}
async function get(p) {
  return (await request(p)).json();
}
function logout() {
  token = "";
  sessionStorage.removeItem("rsi-member");
  if (stream) stream.abort();
  nav.innerHTML = "";
  location.hash = "";
  render();
}
async function events() {
  if (stream) stream.abort();
  const controller = new AbortController();
  stream = controller;
  while (token && !controller.signal.aborted) {
    try {
      const r = await fetch("/api/stream", {
        headers: { Authorization: "Bearer " + token },
        signal: controller.signal,
      });
      if (!r.ok) return;
      const reader = r.body.getReader(),
        decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const part = await reader.read();
        if (part.done) break;
        buffer += decoder.decode(part.value, { stream: true });
        let i;
        while ((i = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, i);
          buffer = buffer.slice(i + 2);
          if (!frame.startsWith("data:")) continue;
          const v = frame.slice(5).trim();
          if (version !== undefined && v !== version) {
            if (
              changed ||
              (view.contains(document.activeElement) &&
                document.activeElement.matches("input,select,textarea"))
            )
              notice.textContent = "状态有更新。完成当前输入后可刷新。";
            else await render();
          }
          version = v;
        }
      }
    } catch (e) {
      if (controller.signal.aborted) return;
    }
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
}
let actor = "";
async function render() {
  const turn = ++generation;
  if (!token) {
    view.innerHTML =
      '<h1>成员登录</h1><form id="login"><label>个人访问令牌 <input id="credential" type="password" autocomplete="current-password" required></label><button>登录</button></form>';
    return;
  }
  const [e, k] = location.hash.slice(1).split("/");
  try {
    const h = await get("/api/home");
    if (turn !== generation) return;
    actor = h.user;
    nav.innerHTML =
      link("", "我的待办") +
      " " +
      link("@workers", "运维") +
      " <span>" +
      esc(actor) +
      '</span> <button class="secondary" data-do="logout">退出</button>';
    let html;
    if (!e) {
      html =
        "<h1>我的待办</h1>" +
        (h.todo
          .map(
            (t) =>
              '<article class="row">' +
              link(t.exp + "/" + t.round, t.exp + " · 第 " + t.round + " 轮") +
              "<span>" +
              (t.paused
                ? "已暂停"
                : t.submitted
                  ? "已提交，等待锁定"
                  : "待提交") +
              " · " +
              date(t.deadline) +
              "</span></article>",
          )
          .join("") || "<p>当前没有待决策轮次。</p>") +
        "<h2>实验</h2>" +
        h.experiments
          .map((x) => "<article>" + link(x, x) + "</article>")
          .join("") +
        '<details><summary>导入历史实验</summary><form id="import"><label>共享目录中的实验 ID <input name="experiment" required></label><button>导入档案</button></form></details><h2>站内通知</h2>' +
        h.notifications
          .map(
            (n) =>
              "<p>" +
              link(n.exp + "/" + n.k, n.exp + " · N" + n.k) +
              "　" +
              esc(
                {
                  decision_window: "决策窗口已开放",
                  window_paused: "未达到法定人数，已暂停",
                  ballot_open: "请投票选择人工分支",
                }[n.kind] || n.kind,
              ) +
              "</p>",
          )
          .join("");
    } else if (e === "@workers") {
      const d = await get("/api/ops");
      html =
        "<h1>Worker 运维</h1>" +
        d.workers
          .map(
            (w) =>
              '<article class="row"><b>' +
              esc(w.name) +
              "</b><span>" +
              (w.online ? "在线" : "离线") +
              " · " +
              date(w.seen) +
              '</span><button data-do="worker" data-name="' +
              esc(w.name) +
              '" data-enabled="' +
              !w.enabled +
              '">' +
              (w.enabled ? "停领新任务" : "恢复领取") +
              "</button></article>",
          )
          .join("") +
        info("当前租约与尝试次数", d.jobs) +
        d.jobs
          .filter((j) => j.status === "failed")
          .map(
            (j) =>
              '<button data-do="retry" data-id="' +
              j.id +
              '">重新排队 #' +
              j.id +
              "</button>",
          )
          .join("") +
        info("失败与重领记录", d.failures);
    } else if (!k) {
      const d = await get("/api/experiments/" + encodeURIComponent(e));
      html =
        "<h1>" +
        esc(e) +
        (d.ended ? " · " + esc(d.ended) : "") +
        "</h1><p class='actions'><button data-do='preview'>预览报告</button><button data-do='download' class='secondary'>下载报告与事件 ZIP</button></p><h2>实验树</h2><ul class='tree'>" +
        d.nodes
          .map((n) => {
            const r = d.rounds.find((x) => x.k === n.round),
              children = d.branches.filter((b) => b.k === n.round);
            return (
              "<li><b>" +
              (r ? link(e + "/" + n.round, n.node_id) : esc(n.node_id)) +
              "</b>　" +
              esc(r ? title(r.state) : "下一轮起点") +
              (r && r.affected ? "　⚑ 盲评受影响" : "") +
              "<ul>" +
              children
                .map(
                  (b) =>
                    "<li>" +
                    esc(b.label + " · " + b.author + " · " + b.action) +
                    (r.chosen === b.label ? " → N" + (n.round + 1) : "") +
                    "</li>",
                )
                .join("") +
              "</ul></li>"
            );
          })
          .join("") +
        "</ul>";
    } else {
      const d = await get(
        "/api/experiments/" + encodeURIComponent(e) + "/rounds/" + Number(k),
      );
      html = roundPage(e, k, d);
    }
    if (turn === generation) {
      view.innerHTML = html;
      changed = false;
    }
  } catch (err) {
    if (turn === generation) notice.textContent = err.message;
  }
}
function roundPage(e, k, d) {
  const flag = d.affected
    ? '<p class="flag"><strong>⚑ 盲评受影响</strong> · 此轮排除于盲评有效统计。</p>'
    : "";
  let html =
    link(e, "← " + e + " 实验树") +
    "<h1>N" +
    Number(k) +
    " · " +
    esc(title(d.state)) +
    "</h1>" +
    flag +
    info("起点、基线与 checkpoint 哈希", d.node);
  const trace = d.events.filter((r) =>
    [
      "prompt_sent",
      "llm_response_raw",
      "plan_rejected",
      "plan_parsed",
    ].includes(r.event),
  );
  html += trace
    .map((r) =>
      info(
        {
          prompt_sent: "发送给驱动模型的原文",
          llm_response_raw: "模型返回、思考块与用量",
          plan_rejected: "校验失败",
          plan_parsed: "模型方案与理由",
        }[r.event],
        r.payload,
      ),
    )
    .join("");
  if (d.state === "ARCHIVED") return html + info("历史记录", d.events);
  if (d.state === "AWAITING_DECISIONS") {
    html +=
      "<h2>独立决策</h2><p>截止 " +
      date(d.deadline) +
      " · 指定成员已提交 " +
      d.submitted.filter((n) => d.settings.members.includes(n)).length +
      "/" +
      d.settings.members.length +
      " · 法定人数 " +
      d.settings.quorum +
      "</p>";
    if (d.paused) html += '<button data-do="reopen">重新开放窗口</button>';
    else {
      if (d.submitted.includes(actor))
        html += "<p>已提交，等待锁定。截止前可以修改。</p>";
      html +=
        '<form id="decision"><label>决策 <select name="action"><option value="adopt">采纳模型</option><option value="edit">修改（JSON Merge Patch）</option><option value="rewrite">改写方案</option><option value="skip">不训练</option></select></label><label>方案 JSON<textarea name="plan">' +
        esc(
          JSON.stringify(
            d.plans.find((p) => p.author === actor)?.plan || d.model.plan,
            null,
            2,
          ),
        ) +
        "</textarea></label><button>提交决策</button></form>";
    }
  }
  html += d.plans
    .map((p) => info(p.author + " · " + p.action + " · 方案与 diff", p))
    .join("");
  if (d.state === "DECISIONS_LOCKED")
    html +=
      '<form id="vote"><label>投票选方案 <select name="choice">' +
      d.plans.map((p) => option(p.author)).join("") +
      "</select></label><button>投票</button></form>";
  if (d.state === "REVEALED" && d.policy === "ask")
    html +=
      '<form id="choose"><label>提议或确认下一轮起点 <select name="choice">' +
      d.branches.map((b) => option(b.label)).join("") +
      "</select></label><button>确认选择</button></form>";
  if (d.votes.length) html += info("投票记录", d.votes);
  if (
    d.plans.length &&
    ![
      "AWAITING_DECISIONS",
      "LLM_PENDING",
      "LLM_DONE",
      "BRANCH_A_RUNNING",
      "A_SEALED",
    ].includes(d.state)
  ) {
    html +=
      "<h2>方案讨论</h2>" +
      d.comments
        .map(
          (c) =>
            "<article><b>" +
            esc(c.author) +
            "</b> → " +
            esc(c.target + " · " + (c.parameter || "整份方案")) +
            "<p>" +
            esc(c.body) +
            "</p></article>",
        )
        .join("") +
      '<form id="comment"><label>方案 <select name="target">' +
      ["llm", ...d.plans.map((p) => p.author)].map(option).join("") +
      '</select></label><label>参数 <select name="parameter"><option value="">整份方案</option>' +
      Object.keys(d.node.parameters).map(option).join("") +
      '</select></label><label>评论 <textarea name="body" required maxlength="4000"></textarea></label><button>发表评论</button></form>';
  }
  html += "<h2>揭晓与对比</h2>" + info("各分支与承诺值", d.branches);
  if (!d.result) {
    html += '<button data-do="reveal">校验承诺并揭晓</button>';
    const targets = d.branches
      .filter((b) => b.commitment)
      .map((b) => ["score", b.label])
      .concat(
        d.state === "AWAITING_DECISIONS"
          ? d.submitted.filter((n) => n !== actor).map((n) => ["plan", n])
          : [],
      );
    if (targets.length)
      html +=
        "<details><summary>提前查看</summary><p>查看会记录身份与时间，并将该轮标为盲评受影响。</p>" +
        targets
          .map(
            ([kind, target]) =>
              '<button class="secondary" data-do="peek" data-kind="' +
              kind +
              '" data-target="' +
              esc(target) +
              '">' +
              (kind === "plan" ? "方案 " : "成绩 ") +
              esc(target) +
              "</button>",
          )
          .join(" ") +
        "</details>";
  } else
    html +=
      "<p>承诺值校验通过</p>" +
      Object.entries(d.result.authors)
        .map(
          ([b, n]) =>
            "<article class='row'><b>" +
            esc(b + " · " + n) +
            "</b><span>" +
            esc(d.result.comparison[b].mean) +
            "</span></article>",
        )
        .join("") +
      info("各分支、基线与配对差值", d.result);
  return html;
}
const api = () =>
  "/api/experiments/" +
  location.hash.slice(1).split("/").map(encodeURIComponent).join("/rounds/");
async function done(fn) {
  try {
    await fn();
    changed = false;
    notice.textContent = "操作已记录";
    await render();
  } catch (err) {
    notice.textContent = err.message;
  }
}
view.addEventListener("input", () => {
  changed = true;
});
document.addEventListener("submit", (ev) => {
  ev.preventDefault();
  const f = ev.target,
    data = Object.fromEntries(new FormData(f));
  if (f.id === "login") {
    token = document.querySelector("#credential").value.trim();
    done(async () => {
      await get("/api/home");
      sessionStorage.setItem("rsi-member", token);
      version = undefined;
      events();
    });
    return;
  }
  done(async () => {
    if (f.id === "import") {
      await request("/api/experiments/" + encodeURIComponent(data.experiment), {
        import: true,
      });
      location.hash = data.experiment;
      return;
    }
    if (f.id === "decision") {
      if (["edit", "rewrite"].includes(data.action))
        data.plan = JSON.parse(data.plan);
      else delete data.plan;
    }
    if (f.id === "choose") data.kind = "next";
    await request(api() + "/" + (f.id === "choose" ? "vote" : f.id), data);
  });
});
document.addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-do]");
  if (!b) return;
  const action = b.dataset.do;
  if (action === "logout") {
    logout();
    return;
  }
  if (action === "peek") {
    if (
      !confirm(
        "确认提前查看？你的身份、时间和查看对象会永久记录，本轮将排除于盲评有效统计。",
      )
    )
      return;
    done(async () => {
      const r = await (
        await request(api() + "/peek", {
          confirm: true,
          kind: b.dataset.kind,
          target: b.dataset.target,
        })
      ).json();
      alert(JSON.stringify(r.value, null, 2));
    });
    return;
  }
  if (action === "preview" || action === "download") {
    const frame =
      action === "preview" ? window.open("about:blank", "_blank") : null;
    done(async () => {
      const r = await request(
        api() + (action === "preview" ? "/report.html" : "/export.zip"),
      );
      const url = URL.createObjectURL(await r.blob());
      if (frame) {
        frame.opener = null;
        frame.location = url;
      } else {
        const a = document.createElement("a");
        a.href = url;
        a.download =
          location.hash.slice(1) + (action === "preview" ? ".html" : ".zip");
        a.click();
      }
      setTimeout(() => URL.revokeObjectURL(url), 60000);
    });
    return;
  }
  done(async () => {
    if (action === "worker")
      await request("/api/ops/workers/" + b.dataset.name, {
        enabled: b.dataset.enabled === "true",
      });
    else if (action === "retry")
      await request("/api/ops/jobs/" + b.dataset.id + "/retry", {});
    else await request(api() + "/" + action, {});
  });
});
window.addEventListener("hashchange", () => {
  changed = false;
  notice.textContent = "";
  render();
});
render();
if (token) events();
