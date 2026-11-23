# 2026-11-21 v21 / A local 90% target and real Qwen evidence

A Batch3-6 pooled development accuracy: v20 local best 90.95%, v21 official-parent replay and one-real-Qwen selected model 90.57%. These are reused development data, not platform hidden scores. Per-batch weaknesses and old Batch2 regression are disclosed. [Full v21 report and evidence](output/platform_margin_v21_20261121/README.md).

## A 时间泛化修复（2026-11-21，v19）

Batch3–6 开发集准确率 **60.49% → 73.04%**，Macro-F1 **0.5311 → 0.7351**；旧 Batch2 准确率 **98.79% → 98.39%**。另保留旧指标不退步版（新 Macro-F1 0.5791 / 准确率 62.70%）。两份模型已通过真实续训、恢复与独立 SDK 测试，SwanLab 全量回读通过；未提交平台。用户追加目标为新开发集准确率 90%，**尚未达到**，继续另轮优化。Batch3–6 已用于选模，Batch7–10 封存。[完整记录](output/A_generalization_v19_20261121/README.md)。

## RSI 盲评与回滚实验

三人异步协作用 `rsi team`。平台提供独立决策窗口、多人分支与投票、提前查看审计、共享报告和 worker 租约。部署、备份、接口及验收步骤见 [协作台使用说明](deploy/README.md)，实跑数据见 [三人三轮演示](deploy/team-demo.md)。

### B 任务的预测头归因

B 的官方父模型续训中，上一轮相对 `clean_polish` 的 39.20 分钟 RMSE 改善可以拆成两项。把源数据多项式预测头按 10% 混入，可降低 42.90 分钟；在相同终点关闭预测头，其余改动合计比对照高 3.69 分钟。把占比单独提高到 25%，在三个原种子上进一步降低 58.81 分钟，三个新种子也复现了这个方向。公开验证中 90.23% 的样本来自同一根轴承，其余两根均有回退。九次整根轴承留出、从头训练父模型后，六根的 RMSE 改善，按行汇总的改善缩小至 1.17%。[逐设备结果、封存验证与复现命令](research/b-head-attribution/README.md)

本地模型驱动与人工可以通过 `rsi.b-head.yaml` 在两种占比之间选择。每轮揭晓后，决策页同时展示每根轴承的验证行数、样本占比和配对误差差值，下一轮模型可读取同一结果。配置继续使用既有的预训练权重与优化器。

### 阶段变化与三方晋级

使用 `rsi replay research/rsi-stage-search/platform-public.json` 可以离线回放三个任务的 30 个真实试运行轮次。每轮先从历史前缀和当前父模型的公开测量生成 `before_decision`，再附上原记录的动作和结果。历史样例的未训练轮使用平台展示的同一产物公开值，原请求和逐轮验证文件摘要未随旧记录提供。回放无需调用模型。

在本地实验配置中设置 `next_node_policy: best_guarded` 可启用模型、人工与父节点三方选择。A 的 Macro-F1 须提升超过 1e-8 且准确率不降低；B/C 的 RMSE 须降低超过 0.001 且 MAE 不升。固定的首个种子、至少三分之二配对种子、跨种子均值均须通过。合格分支先比较主指标增益、再比较次指标，完全相同取 A；两支都未达门槛时逐字节继承父状态。A 的混淆矩阵、B 的逐轴承误差、C 的逐发动机误差、NASA 非对称总分和高估误差第 95 百分位均随分支成绩封存。设备分组只取官方元数据。报告和下一轮提示词可使用已揭晓的诊断。

B 对照可运行 `rsi run paired-b --config rsi.b-paired.yaml`，先按下文提供 `RSI_SEAL_KEY`。示例的模拟提案选择 `v15_anchor`，在人工提示输入 `edit` 再输入 `{"changes":[]}` 即可在相同预算下训练 `clean_polish`。两路共用冻结的 v15 运行时。新路线复用源数据多项式、固定父模型预测约束和余弦学习率，保留父骨干宽度、优化器和已有专家。已有多项式随 checkpoint 继承。A/B 两支使用相同的官方开发包父 checkpoint，此设置可独立复跑。[实测与解释](research/rsi-stage-search/README.md)

比赛阶段提示词版本在 v1 决策记录镜像上增加基于当前公开验证文件摘要、父产物 ID、最近路线结果的摘要。它记录同一产物的退化幅度、实际试过的路线和可用的其他选项。按下文构建 v1 后，在仓库根运行 `docker build -f artifacts/contest-stage-aware-v2/Dockerfile -t ptr-harness:stage-aware-v2 .`。比赛运行保持全自动；B 的新研究路线目前通过本地盲评 CLI 使用。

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

协作模式默认每轮等待 24 小时，法定人数 1，最多运行两条人工分支；不足法定人数时暂停。任何成员均可主动提前查看，系统将该轮标记并排除于盲评有效汇总。拥有服务器访问权限的人仍然可以直接读数据库，因此软盲评依赖团队自觉和审计。[完整协作默认值](deploy/README.md#假设与默认值)

- 本地决策页按轮读取公开事件与该轮起点元数据。只有本轮的 `score_revealed` 事件能提供分支成绩。页面在人工交互点和生成报告时写出，已经打开的浏览器标签需要手动刷新。
- 本地可搜索范围由配置声明，比赛可选策略来自实际请求。历史文件缺少请求副本时，页面注明候选清单缺失。公开理由来自模型的结构化返回；驱动来源取自运行记录。比赛视图按调用 ID 匹配候选和回执，公开验证指标沿用产物中的原始名称。新比赛版本复用 v9 的选择、训练、评测和 SDK，额外保存每次有回执的 harness 提问。

- 每个种子在每个节点各有一份 checkpoint，保存权重、优化器及计数器。A 和 B 从同一份逐字节复制的状态开始，使用相同的种子序列和线程设置。每次晋级一起继承所选分支的全部种子。每个节点包含配置和数据摘要、代码 commit 和源码摘要、运行环境、已揭晓历史。
- 白名单采用扁平训练参数名。默认开放学习率；A 可在配置中再开放 `input_dropout`。新参数需要受信任适配器实现其训练语义并给出安全范围。数值变更按范围校验。B 可额外声明固定的 route 枚举。训练和评测脚本路径、数据路径、预算和种子均由运行者控制。
- 每种子默认最多 128 个优化器步、1 个完整 epoch，每分支上限为 120 秒（含启动和评测）。每轮预留两支相同预算；人工选 skip 时 B 沿用基线且花费为零。训练分支不调用语言模型，两个分支的训练 token 均为零。规划调用有独立的输出 token 上限与校验重试次数。为防止崩溃后超支，总步数按每次已启动训练的上限扣减。人工输入的等待时间不计训练预算。
- `best` 在 A/B 中依主指标均值选择。分类和 mock 越大越好，回归 RMSE 越小越好，平分选 A。`llm` 固定选 A，`human` 固定选 B，`ask` 在揭晓后询问。每轮报告逐种子原始成绩、均值、最小至最大区间，以及同种子的配对差；区间描述实际观测范围。单种子输出仅供描述。
- 模型提示词、网关返回的正文和可见思考块、用量、结构化方案和 `rationale` 进入事件记录。模型未提供的块保持为空。网关请求发出后若回执丢失，恢复会要求运行者决定是否以同一请求 ID 重发。服务商能否去重取决于其网关实现。
- 以独立工作目录运行受信任的训练代码。Fernet 加密成绩和随机的 32 字节 nonce。承诺为规范 JSON 的 UTF-8 字节拼接 nonce 原始字节后的 SHA-256。带诊断指标的成绩 JSON 为含 scores 与 metrics 的对象；早期仅含主分的格式使用 scores 数组。公开事件先写承诺，揭晓事件写入原值和十六进制 nonce。mock 默认在 `sealed/mock.key` 存放演示密钥。持有密钥或管理进程权限的人员可以主动解密；正式盲评应由独立运行账号保管密钥及私有 checkpoint，让决策人仅接触公开交互和报告。
- 日志按单写者锁串行追加，恢复时修复未写完的末行。完整分支先原子发布，再记完成事件。未发布的工作目录可能在强制退出后留下；重试从已校验节点重新开始，消耗新的尝试预算。代码或环境摘要改变时恢复会报错。公开日志在揭晓前扫描，已公开的相同数值可能合法重复。

每个实验在 `runs/<exp_id>/` 下保存 `config.snapshot.yaml`、`events.jsonl`、终端日志、节点、只读输入、分支和封存文件。结束自动生成 `report.md`、带内嵌 PNG 的 `report.html` 以及 `charts/` 中的五张图。随时可以重新生成报告。生成物和开发包由 Git 忽略。

`budget.round_steps` 和 `budget.round_seconds` 可进一步限制每轮累计工作量。默认允许四次分支尝试的步数，以及 `(5 + retries) × seconds` 的主动工作时长。调度器按每次任务的上限预留额度，进程被强制结束后也会保留这笔预留。每次训练及 HTTP 规划请求均有独立的子进程超时。

要单独复跑已经揭晓的分支，可以在相同 checkout 和环境里用 `shutil.copytree` 将 `nodes/N<k>/state` 复制到新的临时目录。将 `config.snapshot.yaml`、临时目录、实验的 `inputs/`、对应 `train_started.payload.parameters` 和 `True` 依次传给 `rsi.experiment.compute`，返回的 `scores` 顺序和配置的种子一致。可将结果与 `score_revealed` 逐种子核对，并核对 checkpoint 摘要。直接读取 `events.jsonl` 或打开 HTML 即可查看已记录的决策和差值。

## A 优先续训结果（2026-11-21，v17）

完成 33 个实验，A 3,456 个真实 epoch，C 192 个。A 原开发集 Macro-F1 **0.971672 → 0.972373**，准确率 **98.7138% → 98.7942%**，三个种子均改善，但只是多判对 1 条样本。长程及类别均衡对照未通过；C 保留原成绩，B 未再训练。68 项测试和 3 个隔离 SDK 预测通过，SwanLab 三组记录已逐点核验。未提交平台，未读外部 audit。[报告与实验链接](output/continuation_fusion_v17_20261121/REPORT.md) · [新训练数据核查](output/additional_training_20261121/REPORT.md)。

## 新外部验证补充（2026-11-20）

冻结候选实测：B v15 在 FEMTO 的 RMSE/MAE 为 449.8319 / 333.1546，相对当前父模型降幅为 44.10% / 48.08%，也优于此前 v12 的总体成绩。v16 为 589.9817 / 449.1549；C 检查点未变，仍为 110.1091 / 85.2323。A 暂无兼容独立新验证集。本次没有训练、校准或改选模型，保留 audit 未评分，未提交平台。SwanLab 与 GitHub 已核验。[外部评估报告](https://github.com/resplendent-ct/ptr/blob/b5a653ad4c101d6644ef0d7c1f35f05df91b7c5e/output/external_validation_20261120/v15-v16-followup/REPORT.md)。

## 继续训练结果（2026-11-20，v15/v16）

完成 30 个实验/诊断、1,440 个真实 epoch。B 新候选通过三种子总体 RMSE/MAE 双指标复验；直接分支为 172.582808 / 136.706307，更均衡的残差分支为 175.869754 / 138.156235。A、C 保留原检查点。源设备诊断仍有退步，不能宣称独立泛化或历史最佳。五组 SwanLab 曲线和 GitHub 远端文件已核验，未提交平台。[本地报告](output/continuation_averaging_v15_20261120/REPORT.md) · [GitHub 交付](https://github.com/resplendent-ct/ptr/tree/f882219e3c76822a87526db56da75c62993ef655/continuation-20261120-v15-v16)。

## 继续训练结果（2026-11-20，v14）

完成 36 个固定实验、2,304 个真实 epoch，比较匹配原目标续训与 L2-SP。新候选未通过保留条件，ABC 保留原检查点。56 项测试与六候选独立预测通过；SwanLab 六组曲线已同步核验，外部验证和 audit 本轮未评分，未提交平台。[本地报告](output/continuation_stability_v14_20261120/REPORT.md) · [GitHub 交付](https://github.com/resplendent-ct/ptr/tree/d7a42c37be6f60a8f303626a020204f718fadb0a/stability-20261120-v14)。

## 泛化研究与独立验证（2026-11-20，v13）

[报告](output/pdf/ABC-泛化验证与论文训练方法-20261120.pdf) · [GitHub 研究交付](https://github.com/resplendent-ct/ptr/tree/49e6aba2407b3a4cb50bbe2014ab5c1601049d8a/research-20261120-v13)。已完成 B 分组修复、24 个固定论文方法对照和 FEMTO/PHM08 外部诊断。A 保持最佳，B/C 尚未达到历史最佳且外部表现退步；未推广新方案、未提交比赛平台，保留审计集未评分。SwanLab 负结果已同步核验。

## A/B 最终本地优化草稿 v12（2026-11-20）

已完成 [v12 代码](artifacts/contest-abc-experts-v12/README.md)、本地十轮真实续训/独立预测和 SwanLab 回读验证。A 补齐形状分类、甲苯纠错与融合强度保留，Macro-F1 **0.971672**、Accuracy **98.7138%**，超过已核实的历史同验证集记录 0.962548 / 98.2315%。B 为 RMSE **198.783340**、MAE **161.006174**，优于本轮开始的 v10；但仍未追平历史离线研究，Bearing1_4 存在退步。C 对照保持。

[详细报告](output/continuation_a_v12_20261120/verification-report.html) · [源码包](artifacts/contest-abc-experts-v12-source.zip) · [SwanLab A](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/1iqxhmen) · [SwanLab B](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/is8hstqz)。**未提交比赛平台或 GitHub，没有新增付费模型请求、试运行或正式评测。**数据是反复使用的公开开发集，不是隐藏成绩；下方记录保留历史上下文，不代表新的提交授权。

## 上一轮 v10 续训策略草稿（历史记录）

已完成 [adaptive-v10](artifacts/contest-abc-adaptive-v10/README.md)：修复 A/B 在未实测方案仍存在时直接保留的问题，按父检查点、数据投影和计划摘要管理实验；修正最佳 epoch 的辅助指标约束，增加逐类/寿命区间诊断及 B 无损提速。相同规划回复、固定公开数据的完整十轮对照：A Macro-F1 0.719784→0.726830，Accuracy 88.7460%→88.6656%；B RMSE 224.796814→223.945369，MAE 176.619028→177.433696。主指标改善有限且有辅助指标取舍；不是隐藏成绩。B 扩容和强制寿命区间保护经过对照后未采用，C 数值与请求对照一致。

[详细验证报告](output/continuation_ab_v10_20261120/verification-report.html) · [源码草稿](artifacts/contest-abc-adaptive-v10-source.zip)。**本地测试完成，未提交平台或 GitHub，未新增付费调用。**用户最新要求暂不提交；下方上传/试运行授权和状态均为历史记录，不代表当前授权。原 v9 的 75 个文件未改。

## GitHub 最新交付与多人协作（2026-11-19）

v9源码、验证材料和镜像已上传并校验到私有协作仓库 [resplendent-ct/ptr](https://github.com/resplendent-ct/ptr)。[版本下载](https://github.com/resplendent-ct/ptr/releases/tag/parentfix-20261119-v9)包含6项已校验文件；已整理协作说明与问题/代码审查模板，按用户要求稍后邀请成员。比赛平台仍未提交v9，本次未增加付费调用、平台试运行或正式评测。[上传回执](output/platform_parentfix_v9_20261119/github-upload-receipt.json)。

# 智训引擎：CPU 检查点续训项目

2026-11-19 父检查点兼容修复：本地 [parentfix-v9](artifacts/contest-abc-parentfix-v9/README.md) 已修复文档核查F1，按平台父摘要匹配清单检查点，支持更名、嵌套和多个声明文件，仍由原版SDK校验。9次真实CLI路径续训、9项选择边界、33项非法父产物拒绝及原有防护回归通过，旧布局训练轨迹和检查点摘要与v8一致。详见[验证报告](output/platform_parentfix_v9_20261119/verification-report.html)。U1–U3仍待平台明确；未上传、未提交，新增付费调用和平台试运行均为0，50元总预算不重置。

2026-11-19 文档专项核查：已读取规则页的下载版与网页内完整使用文档，并对当前未提交的pathfix-v8做新增离线边界测试。发现训练父检查点文件名固定导致的条件性兼容缺口，以及宿主验证摘要、关闭思考开关的服务端效果、时间预留三项未完全明确的调用假设。两份文档的试运行资源段落也不一致。详见[审计报告](output/platform_usage_audit_20261119/audit-report.html)。本轮源码未改、未上传、未提交，未产生付费调用或平台试运行；此前“检查通过”仅适用于其已列出的测试范围。

2026-11-19 最新：用户提供的 v5 运行诊断为 **PREFLIGHT_NONCOMPLIANT**，指出预测入口误把宿主指定检查点限制在 SDK 的 `/model` 根目录之内。已在独立本地草稿 [pathfix-v8](artifacts/contest-abc-pathfix-v8/README.md) 修复，保留训练、父状态继承及零更新防护；**尚未上传或提交**。原版 SDK、本机 Linux 预测与续训回归全部通过，详见[核查报告](output/platform_pathfix_v8_20261119/verification-report.html)。本轮未新增付费调用、平台试运行或正式评测，原50元总预算不重置。以下 v5 上传和“准备中”描述为此前历史快照，并非最新运行结论。

2026-11-19 已补齐训练零更新防护，经过本地与独立云端 Linux 验收后上传镜像 5 并保存平台 **v5**（源码 updateguard v7），**基础提交校验通过**。云端 93 个真实 SDK CLI 故障均安全失败且零上传，另 3 个训练内部非法值边界同样安全失败；10 条正常路线与 v4 的逐 epoch 数值、候选选择及检查点摘要完全一致，12 轮继承与声明产物独立预测通过。v4 已修复 v3 的候选入口、SDK 和 A/B 公共依赖缺失，当前 v4 基础校验也已通过；平台独立合规审核未确认。

用户随后明确授权一次 v5 完整试运行，已于 **2026-11-19 11:53:23** 入队，最后观察为“准备中”。队伍试运行计数由 3/10 增为 **4/10**，正式评测仍为 **0/2**；没有第二次试运行或正式评测。原 **50 元总预算不重置**。离线修复验证无付费模型调用，平台完整试运行可能计费，结果和最终费用尚未产生。详见[提交与试运行回执](output/platform_updateguard_v7_20261119/submission_receipt.json)、[双环境验收说明](output/platform_updateguard_v7_20261119/updateguard-submission.pdf)、[云端验收](output/platform_updateguard_v7_20261119/cloud-acceptance.json)及[当前版本指针](artifacts/contest-current.json)。已上传仓库的报告和 delivery 为上传前不可变验证快照，当前平台状态以回执为准。

2026-11-18 离线研究复现包（历史记录）：A Macro-F1 **0.962547906**，B RMSE **170.661396918**，C RMSE **45.515730003**。这些是本地研究复现包成绩，C 仍未达到 10% 改善目标；平台镜像从平台父检查点续训，未将本地研究权重代入。平台成绩尚未产生。以下按日期保留历史记录。

2026-11-17 B/C多种子实验：已完成B 6组×200 epoch、C 4组×300 epoch，全部采用固定终点比较。B加入EMA后最佳新候选RMSE为200.0449，但短轴承及末期退步超过预设门槛；C的EMA将三种子平均RMSE从46.3748降到46.3178，辅助监督先导试验未通过。因此当前B、C选择保持201.0151、45.9951。10组本地状态、日志和推理核验完整保存，本批SwanLab上传等待授权。

- [多种子、EMA与辅助监督结果](docs/BC多种子与EMA实验结果.md)
- [本批完整复现包（含原有当前模型）](artifacts/BC-stability-20261117.zip)

2026-11-16 C追加两轮：每轮150 epoch，新增模型最低RMSE分别为46.1547、46.1852，均未超过原有45.9951，因此当前最佳保持不变。两轮已上传SwanLab，profile=C，36条曲线各151个点已逐点核验。

- [追加两轮结果与分析](docs/C再续训两轮结果.md)
- [追加两轮完整模型与证据包](artifacts/C-continuation-rounds03-04.zip)

2026-11-16 C用户方案更新：已完成一次300 epoch复现及一次150 epoch优化，当前公开验证RMSE **45.9951**、MAE **32.0392**。两次均在SwanLab逐epoch记录，profile=C。

- [两次训练结果与分析](docs/C用户方案两次训练结果.md)
- [当前完整模型包](artifacts/C-best-repro-two-runs.zip)
- [选中模型曲线](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/skrnhjmw)

以下为历史结果。

2026-11-15 Harness 开发：新增 [本地 A Harness v0.1](harness/README.md)，支持从原始 A 开发检查点执行参数化续训、独立评估、模型采纳/拒绝、状态恢复、预算记录与可独立预测的模型导出。它使用独立运行目录，保留已有 A/B/C 最佳模型选择；当前未接入 PyTRIO、SwanLab 或正式评测 SDK。

```sh
.venv/bin/python -m harness init --config harness/configs/a-smoke.json --output runs/harness/my-a-run
.venv/bin/python -m harness run --run-dir runs/harness/my-a-run
```

2026-11-15 C继续优化：已完成C04–C06各150个新增epoch，当前最佳为C06。公开验证RMSE **46.9010→46.8317**、MAE **32.9210→32.7599**；相对上一版为小幅改善，尚未证明独立泛化提升。三组均已在SwanLab逐epoch记录，profile=C。

- [C第四至六组结果、子集表现与复现说明](docs/C第四至六组优化结果.md)
- [当前C06完整模型包](artifacts/C-optimized-next-three.zip)
- [C06逐epoch曲线](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/lkfoqh29)

以下为前三组及更早的历史结果；当前C选择见runs/C/selected.json。

2026-11-15 C更新：已完成前三组训练，每组200个新增epoch，SwanLab ptr逐epoch记录且profile=C。当前最佳C03将公开验证RMSE从52.8686降至46.9010循环（下降11.29%），MAE从38.8998降至32.9210（下降15.37%）；四个FD子集均优于原base。采用训练集拟合的工况标准化特征及保函数网络扩展，尚无隐藏测试结果。

- [C前三组完整结果与复现说明](docs/C前三组训练结果.md)
- [C模型、数据和训练代码包](artifacts/C-first-three.zip)
- [C03完整曲线](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/uyzow71e)

C当前选择见runs/C/selected.json。下方提到“C尚未续训”的段落属于此前历史记录。

2026-11-15 更新：按用户提供的 ptr_best_repro.zip 完整重训并继续改进，当前 B 本地最佳候选为 **best-repro/03-late-risk**，公开验证 **RMSE201.0151、MAE164.4164分钟**。相对压缩包最佳202.6136/164.9190小幅改善，三根验证轴承RMSE/MAE均下降。其他种子没有一致改善，不能宣称独立泛化提升。七组实验已按原配置重放并逐epoch记录训练/验证指标，新的SwanLab ptr实验以B-epoch-命名，profile均为B；原7组云端实验已按用户要求删除。

- [本次全部实验、核验及限制](docs/B复现包训练与改进结果.md)
- [新候选、训练代码与完整复现包](artifacts/B-best-repro-improved.zip)
- [新候选SwanLab](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/wtmhxjdk)

当前选择见 runs/B/selected.json；此前Research06选择保留为 runs/B/selected-before-best-repro.json。以下各节为历史阶段结果，历史模型均保留。

## B 新策略研究（2026-11-13，原十轮之后）

追加七组研究后，当时推荐 research06：公开验证 RMSE **390.77→262.63 分钟（下降 32.8%）**，MAE **317.69→216.18 分钟**；训练 RMSE **314.97→152.89**。采用比例/谱形特征、同轴承寿命差损失和保留旧参数的网络扩展。Bearing1_4 仍有退步，隐藏测试未验证，不能称为全面解决。

- [研究结果、对照与剩余短板](docs/B新策略研究结果.md)
- [代码阅读与运行说明](training/B_research/README.md)
- [模型和配套预测代码](artifacts/B-physics-research06.zip)
- [SwanLab 最佳研究实验](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/jcgi1i2c)

当前选择见 `runs/B/selected.json`；原十轮选择保留在 `runs/B/selected-ten-rounds.json`。新实验独立位于 `runs/B/research/`，不表示平台正式执行了额外轮次。以下 B 十轮部分为此前历史记录。

## B 十轮已完成（2026-11-13）

B 已完成十轮本地 CPU 续训，SwanLab ptr 已核实全部完成。公开验证 RMSE 从第一轮的 **653.42 降到 390.77 分钟**，MAE **544.29→317.69 分钟**。通过正则化和保留原状态的对数特征扩展改善泛化；三根验证轴承均优于第一轮。训练集误差有所上升，隐藏测试未验证，不能将当前结果称为理论最低。

- [B 十轮优化、偏差原因与停止依据](docs/B十轮优化与偏差复盘.md)
- [B 代码与运行说明](training/B/README.md)
- [SwanLab B 第十轮](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/njx7a7ys)

当前模型在 `runs/B/round-10/checkpoint.npz`，使用 `artifacts/B-refined-round10.zip` 内配套预测代码，不能仅替换原预测器的 NPZ。全部 1679 条验证样本已独立进程复测。A 保留第十轮成果，C 尚未续训。

## 最新实验（2026-11-12，第十轮）

A 已完成十轮本地实验，当前采用第十轮联合续训模型。正常训练正确率 **99.7753%（444/445）**，排除自身参照训练正确率 **98.8764%（440/445）**，公开验证正确率 **97.4277%（1212/1244）**，Macro-F1 **0.922469**。乙醛仍正确识别 **107/109**，乙醇误报为乙醛从 15 条减为 **14 条**。验证集仅净增加 1 条正确，小幅改善，隐藏测试未验证。

- [训练代码在哪里、怎样阅读](docs/代码阅读指南.md)
- [第八至十轮结果](docs/第八至十轮_整体正确率优化.md)
- [第十轮运行说明](artifacts/A-refined-round10/README.md)
- [SwanLab ptr 实验](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/xkugp50f)

第八、九轮没有同时守住训练与验证指标，因此保留父模型；第十轮才替换。三轮各通过 26 项核验和独立预测进程复测。当前模型是 `runs/A/round-10/checkpoint.npz`，选择清单为 `runs/A/selected.json`。必须使用配套新预测代码，原 MLP 加载器无法读取扩展格式。旧模型和各轮代码快照完整保留。B 已完成十轮，C 尚未续训。

## 当前入口（2026-11-11 更新）

新增的三个 `cpu-*-20261110-v1/` 包包含公开训练/验证 JSONL、CPU 模型检查点和续训代码。当前任务以这些包为开发起点：A 六类气体识别看 Macro-F1；B 预测剩余分钟看 RMSE、MAE；C 预测剩余循环看 RMSE，参考 NASA 非对称评分。按用户提供的新规则，每个数据集进行 10 轮优化，从指定检查点在 CPU 上续训，最终由隐藏测试评测。

- [从零开始：数据使用与项目规划](docs/从零开始_官方包使用与项目规划.md)：推荐先读，包含具体续训命令。
- [最新讲义 PDF](output/pdf/工业模型自进化_数据总览与项目规划.pdf)：沿用之前高代、高数讲义排版。
- [本地核验报告](reports/platform_package_audit.json)：数据与代码哈希、划分隔离、输入模式和验证推理均通过；没有执行续训。
- `python scripts/audit_platform_packages.py`：使用安装了 NumPy 的 Python 复现只读审计。

三个下载包自身均声明 `development_reference`、`official_scoring_ready=false`。当前公开验证分数不等于比赛成绩；正式计分起点和 Harness 接口仍应以平台为准。大模型由 Harness 调用 PyTRiO，参数量不超过 27B，使用允许的基础模型或微调 Sampler；被评分的是续训后的工业模型。

当前 B 包是 **34 维**，此前自行整理的轴承 NPZ 是 **32 维**；当前 C 包合并四个 FD 子集，划分也与此前不同。续训直接使用各 CPU 包的 JSONL，不要用旧 NPZ 替换或混合。每个包应使用自己的 `baselines/` 代码。10 轮优化不等于 `epochs=10`。

## 历史公开开发数据（development-v1）

面向“工业制造场景下的模型训练与超参数优化”赛题，整理 UCI Gas、XJTU-SY 和 NASA C-MAPSS 三套公开数据，供开发工业模型持续更新与漂移监测系统使用。

**以下各节只描述旧的公开数据开发划分，不描述新增 CPU 包。** `data/protocol.json` 中的流式评估、标签请求等是旧开发设想，不是当前 10 轮续训的已确认赛规。旧数据和压缩包保留供学习、来源核查和独立研究；当前主线请读上方的新讲义。

## 从这里开始

- `docs/数据整理说明.md`：数据来源、划分理由、字段、标签、赛题要求映射与局限。
- `data/processed/`：可直接加载的预提取特征与训练/验证/模拟测试流。
- `reports/数据质量报告.md`：处理后的实际数量与检查结果。
- `reports/source_manifest.json`：原始压缩包来源、字节数和本地 SHA-256。
- `reports/validation.json`：程序化数据验收结果。
- `data/protocol.json`：开发评估协议及待官方确认的参数。
- `docs/赛题规则.pdf`：用户提供的原始赛题文件副本。

## 目录约定

```text
data/
  sources.json                         # 来源与引用
  protocol.json                        # 开发协议
  raw/                                 # 原始包；不纳入 Git，也不放入轻量交付压缩包
    gas/source.zip
    cmapss/source.zip
    xjtu_sy/*.rar
    xjtu_sy/extracted/                  # 完整的双通道振动 CSV
  processed/
    gas/
    cmapss/FD001/ ... FD004/
    xjtu_sy/
      train.npz                        # X, y, sample_id
      validation.npz                   # X, y, sample_id
      stream.npz                       # X, sample_id；没有 y
      *_index.csv.gz                   # 原始位置与设备/批次元数据
      normalizer.npz                   # 仅在 train 上拟合
      dataset.json                     # 数据说明；属于评估/审计侧资料
      evaluator_only/labels.npz        # 模拟测试流标签，仅评估端读取
scripts/
  download_data.py
  prepare_data.py
  validate_data.py
  finalize_package.py
tests/test_data_contract.py
```

## 使用示例

以下命令在项目根目录执行。依赖 Python 3.10+、NumPy 和 pandas。

```python
from pathlib import Path
import numpy as np

folder = Path("data/processed/gas")  # 或 cmapss/FD001、xjtu_sy
with np.load(folder / "train.npz", allow_pickle=False) as data:
    X_train, y_train = data["X"], data["y"]
with np.load(folder / "validation.npz", allow_pickle=False) as data:
    X_val, y_val = data["X"], data["y"]

# 以下仅在评估端执行；模型端应由评估端逐条接收样本，不能读取完整未来流。
with np.load(folder / "stream.npz", allow_pickle=False) as stream:
    for sample_id, x in zip(stream["sample_id"], stream["X"]):
        pass  # 交给模型预测，记录预测后，才按预算决定是否请求该样本的标签
```

`X` 已按训练集参数标准化，类型为 float32，不需再次对全量数据拟合归一化。分类标签保留 1–6，回归标签保留原始周期数/分钟数。元数据中的设备编号、批次编号等不自动作为模型特征。

## 复现

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py

# 将六个 RAR 分卷放在同一目录，仅从 part01 解压。需要支持 RAR5 的 7-Zip。
7zz x data/raw/xjtu_sy/XJTU-SY_Bearing_Datasets.part01.rar -odata/raw/xjtu_sy/extracted -y

python3 scripts/prepare_data.py
python3 -m unittest discover -s tests -v
python3 scripts/validate_data.py --require-all
python3 scripts/finalize_package.py
```

也可先运行 `python3 scripts/prepare_data.py --datasets gas cmapss`。下载脚本对已存在的完整包进行验证并跳过；若发现损坏或未完成文件会报错，不把 HTML 网页误当数据包。重新下载前请自行移动错误文件。

本次验证环境：Python 3.12.14、NumPy 2.3.5、pandas 2.2.3，XJTU-SY 解压使用 7-Zip 26.06。项目内脚本使用标准库、NumPy 和 pandas，不依赖 GPU、在线 API 或预训练模型。

## 原始来源

- [UCI Gas](https://archive.ics.uci.edu/dataset/224/gas)
- [XJTU-SY 作者仓库](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets/blob/master/README.md)及[数据说明](https://biaowang.tech/xjtu-sy-bearing-datasets/)
- [NASA C-MAPSS 目录](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data)

引用信息保存在 `data/sources.json`。下载与本地科研处理不改变原始数据的授权条件。
