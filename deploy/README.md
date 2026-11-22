# RSI 三人协作台

一个 FastAPI 进程维护决策窗口和 SQLite 状态，一个或多个 worker 领取任务。网页与 CLI 使用相同的成员 HTTP API。训练仍由现有 `rsi.experiment.compute` 在独立目录、独立子进程中驱动。模型提案使用 `rsi.planning`，封存使用原有 `rsi.storage.seal`。数据库没有模型权重。

## 在一台机器启动

在仓库根目录执行。需要 Python 3.11+、Git、Docker Compose。以下为 Bash。

```bash
python deploy/team_env.py
dc() { docker compose --env-file .env.team -f compose.team.yaml "$@"; }
dc up --build -d
alice=$(dc exec -T platform rsi team add-user alice)
bob=$(dc exec -T platform rsi team add-user bob)
chen=$(dc exec -T platform rsi team add-user chen)
dc exec -T -e RSI_MEMBER_TOKEN="$alice" platform rsi team run demo --dry-run
```

把每个令牌私下交给对应成员。在 http://127.0.0.1:8000 打开协作台，使用个人令牌登录。令牌只在当前浏览器标签页的会话存储中保存，点击退出清除。三个账号权限相同。创建账号的本地命令只输出一次令牌。PowerShell 可用 `$alice = docker compose --env-file .env.team -f compose.team.yaml exec -T platform rsi team add-user alice` 接收令牌。部署到内网时用内网 HTTPS 反向代理转发到这个端口，关闭 SSE 代理缓冲；通过 `RSI_BIND`、`RSI_PORT` 调整监听。升级代码时只更新 .env.team 中的 RSI_SOURCE_REVISION，然后重新构建。保留其余密钥。

```bash
dc exec -T -e RSI_MEMBER_TOKEN="$alice" platform rsi team status demo
dc exec -T -e RSI_MEMBER_TOKEN="$bob" platform rsi team reveal demo 1
dc exec -T -e RSI_MEMBER_TOKEN="$chen" platform rsi team export demo /tmp/demo.zip
dc cp platform:/tmp/demo.zip ./demo.zip
```

真实实验可将已备好的数据集和 YAML 用 `dc cp` 拷入 platform，在 YAML 写入容器内的数据目录，再执行 `rsi team run <id> --config <yaml>`。初始基线由发起命令的机器计算一次，后续任务由 worker 执行。输入会冻结到共享 runs 卷。HTTP 驱动的网关和模型遵循现有配置，在 worker 环境设置 RSI_API_KEY。worker 可单独运行在训练机上。双方以相同目录结构挂载同一个共享文件系统，数据库保留在平台本地。训练机安装同一提交的源码并执行 `python -m pip install -e '.[team]'`，设置 RSI_TEAM_URL、RSI_WORKER_TOKEN、RSI_SEAL_KEY、RSI_TEAM_ARTIFACTS 后运行 `rsi team worker --name gpu-1`。每次领取有 60 秒租约，每 15 秒续租。训练中断后从冻结节点重跑此分支；已完成并原子发布的 checkpoint 可直接重新上报。

## 成员如何协作

1. 站内「我的待办」列出指定给自己的窗口、截止时间、提交状态。展开实验树的节点可查看发送的原文、驱动接口实际返回的思考/用量、模型方案、种子和起点哈希。
2. 每人独立采纳、修改、改写或选择不训练。修改使用 JSON Merge Patch，如 `{"changes":[{"path":"learning_rate","from":0.001,"to":0.002}]}`。改写接收完整 plan 对象。白名单验证复用 CLI 的同一个函数。截止前可改投自己的决策。加密保存每次提交的版本，锁定后在事件与报告公布版本及最终 diff。
3. 全员已提交或截止且达到 quorum 后锁定，可以按方案及具体参数讨论。超过分支上限时，成员各投一票；最后一票或投票截止后选出 B、B2 等。每条入选分支独立执行；skip 直接使用起点的同种子基线。网页显示票数所对应的投票记录及最终分支。
4. 全部分支完成后，任一成员触发揭晓。服务端在一次事务内解密并验证全部成绩承诺，再公开各分支成绩和差值。重复请求返回相同结果。ask 下，成员第一次投给某分支即发起选择，其他人投给同一分支即确认，获得严格过半数后晋级。
5. 主动提前查看需要再次确认。系统只向发起人返回此次查看的内容，先提交一条含身份、时间、轮次和目标的审计记录。全员可见「盲评受影响」标记。报告保留原始分数，六张图用红色标出受影响轮，盲评有效汇总只计入未受影响的已揭晓轮次。

## 假设与默认值

- 注册时固定需等待的决策者，默认包括当时的全部账号。所有成员都可主动提交一个方案，指定名单用于待办、锁定条件和法定人数。所有当前成员均可参与投票，ask 以该次投票事务时的成员总数计算多数。
- `rsi team run demo --dry-run --settings team.json` 从 JSON 读取决策策略。示例见下。决策窗口和投票窗口期限分别从 A 封存和方案锁定时计算。quorum 达到后仍等待剩余成员至截止；不足才执行超时策略。pause 通知后可由任一成员重开窗口。skip 或 adopt_llm 保留已提交提案，再增加一个署名 timeout 的兜底提案，一同参与筛选。
- 默认按得票降序，平票按最后一次有效提交时间及提交顺序；也可设置 tie_break 为 name 按账号名。相同内容的重试不改变顺序。ask 的确认没有自动超时。best 服从任务指标方向；human 在多个入选人工分支中选表现最好者。单种子只描述本次结果，多种子区间为实际种子间的最小、最大值。
- 队列记录每次派发的步数和时长预留，重领会再次保守预留；耗尽原配置上限时停止实验。API 上报可以重复，租约过期后旧持有者无法写入。独立尝试三次失败后，可在运维页重新排队。网关应支持 Idempotency-Key，跨进程崩溃的外部计费依赖网关对该键的支持。
- RSI_TEAM_WEBHOOK 可设为团队接收地址，接收只含实验号、轮次、事件类型、notification_id 的 POST。失败退避重试，接收方按通知 ID 去重。站内通知独立保存在数据库。SSE 仅发送审计版本号，浏览器使用当前账号重新读取数据。
- 这是软盲评。能访问服务器的人可直接读取数据库中的草案、复制密文；掌握服务端或 worker 密钥的人可离线解密，也能绕开页面留痕。承诺值 SHA-256(规范化的 score_json 字节 + 原始 nonce 字节) 用于发现成绩篡改。有效性依赖团队约定、服务器访问管理及审计。成员在评论里主动粘贴已看到的信息也超出技术门控范围。

```json
{"members":["alice","bob","chen"],"quorum":1,"window_seconds":86400,
 "max_human_branches":2,"vote_seconds":3600,"tie_break":"earliest","on_timeout":"pause"}
```

## 状态、接口与复盘

完整状态依次为 LLM_PENDING → LLM_DONE → BRANCH_A_RUNNING → A_SEALED → AWAITING_DECISIONS → DECISIONS_LOCKED → BRANCH_B_RUNNING → REVEALABLE → REVEALED → NEXT_NODE_CHOSEN。瞬时状态也写入审计链。后台进程重启会补处理过期窗口、通知和事件导出。

| 数据 | 主键及主要字段 |
| --- | --- |
| users、experiments | name、token_hash；id、config、settings、archived |
| nodes、rounds | (exp,k)，节点元数据、ref；状态、截止、暂停、affected、result、chosen |
| plans、decisions、decision_revisions | (exp,k,author)，plan JSON、动作、提交时间、锁定标志；各次提交的密文 |
| branches、sealed_scores | (exp,k,label)，作者、动作、checkpoint 引用、文件哈希；Fernet 密文和 commitment。揭晓状态随轮次 result 原子提交 |
| votes、comments | 每个成员每种投票每轮一票；评论含成员、目标方案、参数、时间 |
| audit_log、audit_tail、peek_events | 顺序号、前一条哈希、HMAC、事件及操作者；链尾；提前查看目标与审计外键 |
| workers、worker_leases | worker 心跳、启用状态；任务类型、轮次、租约、到期、尝试、世代、预算和幂等回执 |
| notifications、exports | 通知及投递尝试、下次重试；逐实验的事件落盘游标及报告状态 |

所有写入在 SQLite 事务中串行提交。SQL 触发器阻止普通 UPDATE/DELETE 修改审计和密文，强制窥视记录对应审计项、永久标记受影响轮、门控首次揭晓。完整数据库约束见 schema.sql。成员用 Authorization: Bearer 成员令牌，worker 客户端使用独立机器令牌。常用端点如下。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | /api/worker/claim、/heartbeat、/report（共同前缀 /api/worker） | 拉取、续租、幂等回报 |
| GET | /api/home、/api/stream、/api/ops、/api/audit/verify | 待办、SSE、租约/失败、全局查链 |
| POST | /api/experiments/{id} | 注册共享目录中的实验或导入旧记录 |
| GET | /api/experiments/{id}、其下的 /rounds/{k} | 树和成员可见的一轮详情 |
| POST | /api/experiments/{id}/rounds/{k}/{action} | decision、comment、vote、peek、reopen、reveal |
| GET | /api/experiments/{id}/events.jsonl、/report.html、/export.zip | 当前事务视图的事件、预览及下载 |
| POST | /api/ops/workers/{name}、/api/ops/jobs/{id}/retry | 停领/恢复领任务、重试失败任务 |

将已有 CLI 实验的 config.snapshot.yaml、events.jsonl、nodes/N*/node.json 放在 RSI_TEAM_ARTIFACTS/<id>/ 下，运行 `rsi team import <id>`。导入为可复盘的档案，原始时间和身份保存在 source_ts 和 source_actor。已有待揭晓实验仍由创建它的 CLI 完成；导入器不接管未知密钥和在途训练。平台任务的断点恢复使用原数据库、原共享目录和密钥。镜像 runs/<id>/collab/events.jsonl 可由数据库游标恢复。结束时在同目录生成自包含报告、六张 PNG 和 ZIP。ZIP 只含公共事件、元数据、checkpoint 引用、报告和图，解压后可直接用旧版 rsi report 在相应 runs 目录重绘原有五图。

## 备份与恢复

先在运维页停领新任务，等待已有租约结束。停止平台与 worker，备份两个命名卷及单独保管的 .env.team。下面从停止的容器复制一致快照，涵盖 SQLite 的 WAL 文件和共享 checkpoint。用新的空项目/卷恢复演练。

```bash
dc stop worker platform
mkdir -p backup/db backup/runs
dc cp platform:/data/. backup/db/
dc cp platform:/runs/. backup/runs/
dc start platform worker
# 在恢复机，用同一版本代码、原密钥和独立的 Compose 项目名：
dc create
dc cp backup/db/. platform:/data/
dc cp backup/runs/. platform:/runs/
dc start platform worker
```

恢复后以成员身份请求 /api/audit/verify，核对链头、最后一个节点和分支状态，按需重新启用 worker。报告 ZIP 可单独分享，不含训练权重和服务密钥。

## 验收与演示

在仓库根目录安装 `python -m pip install -e '.[team]'`，执行 `python -m unittest discover -s tests -p test_team.py -v`。要留下真实生成的复盘包，设置环境变量 RSI_DEMO_OUTPUT 为一个新目录再运行测试。其中 summary.json 是三人三轮的均值摘要，export.zip 含事件和自包含报告。见 [三轮演示记录](team-demo.md)。
