# PTR — A/B/C 多人协作项目

这个私有仓库用于维护 A/B/C 工业模型、比赛接口与验证材料。最新交付为 **parentfix v9**：本地验证通过，尚未提交比赛平台。

| 入口 | 内容 |
| --- | --- |
| [最新源码](artifacts/contest-abc-parentfix-v9/) | 可编辑、可构建的完整项目 |
| [最新交付与验证说明](parentfix-20261119-v9/) | 源码压缩包、验证报告、结果和文件摘要 |
| [下载 v9 镜像与交付包](https://github.com/resplendent-ct/ptr/releases/tag/parentfix-20261119-v9) | 已验收的 Linux/amd64 Docker 镜像及 SHA-256 校验文件 |
| [协作指南](CONTRIBUTING.md) | 分支、代码审查、问题跟踪和验证要求 |
| [问题与分工](https://github.com/resplendent-ct/ptr/issues) | 提交问题、记录工作、邀请成员后分配负责人 |

## 最新版本解决的问题

v9 按父产物清单和平台指定摘要选择训练检查点，支持更名、嵌套路径和多个声明检查点。它保留 v8 的预测路径修复和 v7 的零更新防护。

本机 Linux/amd64、2核、4GiB、禁网与只读根目录验证通过：9次路径训练、9项清单选择、33项异常拒绝；与v8旧路径的训练轨迹及检查点摘要一致。官方SDK、正常训练、零更新故障与独立预测检查通过。[详细结果](parentfix-20261119-v9/verification-summary.json)

比赛宿主和模型网关回复为离线模拟，工业模型训练为真实计算。平台摘要选择规则（U1）、关闭思考的服务端效果（U2）、时间预算语义（U3）仍待平台明确；这些本地结果不等于平台审核或隐藏评测通过。

## 使用项目

### 本地 RSI 盲评实验

在仓库根目录安装 Python 3.11+ 的可编辑包。下面的三轮演示使用模拟驱动、模拟训练和三个配对种子，B 自动选择不训练。去掉 `--auto-human skip` 即可交互决策。实验 ID 在同一个 `--runs` 目录内唯一。

```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell 可改用 .\.venv\Scripts\Activate.ps1
python -m pip install -e .
rsi run demo --dry-run --auto-human skip
rsi status demo
rsi resume demo
rsi report demo
python -m unittest discover -s tests -v
```

中断后用相同的实验 ID 和 `--runs` 路径恢复。四个命令也可以通过 `python -m rsi` 调用。人工阶段支持 adopt、edit、rewrite、skip 和 stop，也支持对应中文选项。edit 接受以 `changes` 数组为单位的 JSON Merge Patch，rewrite 接受完整的 `{"changes":[...]}`。两条路径都重新验证白名单和旧值。终止保留已封存结果。EOF 或 Ctrl+C 会暂停，之后可继续。

### 查看逐轮决策路径

**本地 RSI 实验。** 终端等待人工决策时，打开它打印的 `runs/<exp_id>/decisions.html`。点开节点即可查看提问时的基线、允许修改的参数范围、预算、模型公开理由与预期效果。在终端输入人工方案。揭晓后，页面并排显示模型与人工方案、diff、各个种子的配对成绩和晋级 checkpoint。使用 `next_node_policy: ask` 时，在终端选择下一节点前刷新页面即可看到已揭晓的对照。多轮页面顶部可以直接跳到任一轮。暂停或结束后可执行 `rsi report <exp_id>`，重新生成决策页和内嵌决策视图的完整报告。

**比赛 harness。** 将该次运行导出的 `saved-state` 放在本地，用下列命令生成单文件 HTML。页面列出每轮的模型绑定、模型选择与理由、调用重试、公开验证指标、harness 的最终选择及产物 ID。

```sh
rsi contest-view saved-state/history-A.json --output contest-A.html
```

v9 旧记录可直接读取。为了在后续比赛运行中查看实际提供给模型的每个候选、未运行的选项及每次重试的原文，可从已加载的 v9 镜像构建独立版本。构建后用新镜像运行时，保存的状态中会包含 `A-round-1-model-inputs.json` 一类文件。将它们与同次运行的 `history-A.json` 放在一起，仍使用上面的命令。B、C 使用各自的历史文件。

```sh
docker build -t ptr-harness:decision-trace-v1 artifacts/contest-decision-trace-v1
```

### 接入真实训练和驱动

生产入口在 `artifacts/contest-abc-parentfix-v9/harness.py`。官方 SDK 分派 `describe/train/predict`，`contest_submission.train(rnd)` 按宿主摘要选择父 checkpoint，通过 `rnd.model(...)` 发送消息，`execute` 训练，`measure` 评分。任务 A 使用 macro-F1 和准确率，任务 B/C 使用 RMSE 和 MAE。生产流程按验证表现选择 checkpoint，并把包含成绩的 trace 写入 `training.json`。

RSI 的独立 CLI 用 `rsi/worker.py` 调用相同模型、`rows_data`、`plans_for`、单轮优化器更新、更新检查和 `measure`。它在固定预算后评估最终 checkpoint。模型驱动可连接兼容 Chat Completions 的 HTTP 网关。比赛平台的 `trio://` 模型绑定通过宿主 SDK 可用，本地 CLI 需要单独配置可访问的网关及其模型名。

以 `rsi.example.yaml` 为起点，设置开发包目录、任务和网关，再运行 `rsi run study --config rsi.example.yaml`。开发包中需要 `checkpoint.npz`、`public/train.jsonl` 和 `public/validation.jsonl`。实验会复制这些输入、冻结评测源码、记录文件摘要。真实训练也可以设 `driver: mock` 离线测试。HTTP 凭据只通过 `RSI_API_KEY` 环境变量提供，URL 中勿放凭据。真实实验的 `RSI_SEAL_KEY` 由运行者保存并在恢复时提供。以下命令在 PowerShell 中创建实验密钥，不向终端打印。

```powershell
$env:RSI_SEAL_KEY = python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 假设与默认值

- 本地决策页按轮读取公开事件与该轮起点元数据。只有本轮的 `score_revealed` 事件能提供分支成绩。页面在人工交互点和生成报告时写出，已经打开的浏览器标签需要手动刷新。
- 本地可搜索范围由配置声明，比赛可选策略来自实际请求。历史文件缺少请求副本时，页面注明候选清单缺失。公开理由来自模型的结构化返回；驱动来源取自运行记录。比赛视图按调用 ID 匹配候选和回执，公开验证指标沿用产物中的原始名称。新比赛版本复用 v9 的选择、训练、评测和 SDK，额外保存每次有回执的 harness 提问。

- 每个种子在每个节点各有一份 checkpoint，保存权重、优化器及计数器。A 和 B 从同一份逐字节复制的状态开始，使用相同的种子序列和线程设置。每次晋级一起继承所选分支的全部种子。每个节点包含配置和数据摘要、代码 commit 和源码摘要、运行环境、已揭晓历史。
- 白名单采用扁平训练参数名。默认开放学习率；A 可在配置中再开放 `input_dropout`。新参数需要受信任适配器实现其训练语义并给出安全范围。方案只能提交数值变更。训练和评测脚本路径、数据路径、预算和种子均由运行者控制。
- 每种子默认最多 128 个优化器步、1 个完整 epoch，每分支上限为 120 秒（含启动和评测）。每轮预留两支相同预算；人工选 skip 时 B 沿用基线且花费为零。训练分支不调用语言模型，两个分支的训练 token 均为零。规划调用有独立的输出 token 上限与校验重试次数。为防止崩溃后超支，总步数按每次已启动训练的上限扣减。人工输入的等待时间不计训练预算。
- `best` 在 A/B 中依主指标均值选择。分类和 mock 越大越好，回归 RMSE 越小越好，平分选 A。`llm` 固定选 A，`human` 固定选 B，`ask` 在揭晓后询问。每轮报告逐种子原始成绩、均值、最小至最大区间，以及同种子的配对差；区间描述实际观测范围。单种子输出仅供描述。
- 模型提示词、网关返回的正文和可见思考块、用量、结构化方案和 `rationale` 进入事件记录。模型未提供的块保持为空。网关请求发出后若回执丢失，恢复会要求运行者决定是否以同一请求 ID 重发。服务商能否去重取决于其网关实现。
- 以独立工作目录运行受信任的训练代码。Fernet 加密成绩和随机的 32 字节 nonce。承诺为规范 JSON 的 UTF-8 字节拼接 nonce 原始字节后的 SHA-256。公开事件先写承诺，揭晓事件写入原值和十六进制 nonce。mock 默认在 `sealed/mock.key` 存放演示密钥。持有密钥或管理进程权限的人员可以主动解密；正式盲评应由独立运行账号保管密钥及私有 checkpoint，让决策人仅接触公开交互和报告。
- 日志按单写者锁串行追加，恢复时修复未写完的末行。完整分支先原子发布，再记完成事件。未发布的工作目录可能在强制退出后留下；重试从已校验节点重新开始，消耗新的尝试预算。代码或环境摘要改变时恢复会报错。公开日志在揭晓前扫描，已公开的相同数值可能合法重复。

每个实验在 `runs/<exp_id>/` 下保存 `config.snapshot.yaml`、`events.jsonl`、终端日志、节点、只读输入、分支和封存文件。结束自动生成 `report.md`、带内嵌 PNG 的 `report.html` 以及 `charts/` 中的五张图。随时可以重新生成报告。生成物和开发包由 Git 忽略。

`budget.round_steps` 和 `budget.round_seconds` 可进一步限制每轮累计工作量。默认允许四次分支尝试的步数，以及 `(5 + retries) × seconds` 的主动工作时长。调度器按每次任务的上限预留额度，进程被强制结束后也会保留这笔预留。每次训练及 HTTP 规划请求均有独立的子进程超时。

要单独复跑已经揭晓的分支，可以在相同 checkout 和环境里用 `shutil.copytree` 将 `nodes/N<k>/state` 复制到新的临时目录。将 `config.snapshot.yaml`、临时目录、实验的 `inputs/`、对应 `train_started.payload.parameters` 和 `True` 依次传给 `rsi.experiment.compute`，返回的 `scores` 顺序和配置的种子一致。可将结果与 `score_revealed` 逐种子核对，并核对 checkpoint 摘要。直接读取 `events.jsonl` 或打开 HTML 即可查看已记录的决策和差值。

### 使用比赛项目

1. 克隆本仓库。生产源码位于 `artifacts/contest-abc-parentfix-v9/`。
2. 直接从版本下载区获取镜像，核对 `SHA256SUMS` 后用 Docker 加载；或者进入源码目录执行 `sh build-image.sh` 重建。
3. 需要数据验证时，将官方A/B/C开发包分别放在仓库根目录的 `cpu-a-guide-20261110-v1`、`cpu-b-rul-20261110-v1`、`cpu-c-guide-20261110-v1` 中。数据不随本次交付重复上传。

```sh
git clone https://github.com/resplendent-ct/ptr.git
cd ptr
# 下载版本文件后，校验并加载已经验收的镜像
shasum -a 256 -c SHA256SUMS
docker load -i ptr-harness-parentfix-abc-v9-sdk104.tar
# 或从源码重新构建
cd artifacts/contest-abc-parentfix-v9
sh build-image.sh
```

`SHA256SUMS` 校验下载区的全部文件，需将列出的文件下载到同一目录。历史源包内的“未上传”字段保留验收时状态；本次GitHub上传不改变比赛平台提交状态。

## 协作与历史版本

按当前安排，先准备协作项目，稍后邀请成员。仓库保持私有；成员加入后使用各自分支提交Pull Request，Issues记录问题和分工。没有创建或启动计费的在线开发环境，也没有新增自动运行任务。

历史交付保留在 `contest-abc-trial-v1/`、`latest-results-20261118-v4/`、`replyfix-20261119-v5/`、`artifactfix-20261119-v6/`、`updateguard-20261119-v7/`。最新指针为 [LATEST_PTR.json](LATEST_PTR.json)。原50元训练总预算不重置；平台试运行、正式评测及新增付费调用需要已有范围内的明确授权。
