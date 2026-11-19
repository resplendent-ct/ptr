# updateguard-v7 云端离线验收

## 验收结论

零更新防护通过本次云端验收。A/B/C 的全部 10 条非 retain 路线均在原 SDK CLI 上拒绝了假训练。93 个故障用例发出 `round_failed` 并返回退出码 1，其中 63 个为 `TRAINING_NO_UPDATE`，30 个为 `TRAINING_STATE_INVALID`。失败用例均未提交候选、未上传状态、未发轮次完成帧。3 个显式 retain 正常完成，仍选父检查点，未触发训练。

v7 使用与此前 v4 云端核查相同的数据和原 64 epoch 计划。10 条正常路线逐 epoch 的 loss、指标、累计步数精确一致，候选选择和候选检查点 SHA‑256 也一致。比较只排除了 v7 新增的 `update` 字段和运行耗时。A/B/C 各四轮的父摘要、训练轨迹和候选摘要同样一致。增量标记父检查点与禁止新建模型的两组插桩均覆盖 10 条路线，确认复用真实父权重、Adam 两组矩、累计步数、epoch 和标准化状态，并改变已有骨干。

## 独立故障复现

- 每条非 retain 路线均测了原 v4 式静默空操作、仅增加计数器、仅更改 Adam（同时增加计数器）、真实拟合后恢复 steps、真实拟合后将 epoch 改为 +2、参数和两组 Adam 各自非有限，以及第二 epoch 静默失败。A capacity64、B log_physics、C condition_capacity 另测只改新增参数，三种都被拒绝。
- 第二 epoch 故障测试先让第一 epoch 真实训练，并用测试验证门条件确保出现临时 `checkpoint.npz`。CLI 侧在注入第二次故障前实际读回该文件，验证 epoch。十条路线均零上传，已经产生的临时文件未被用作轮次结果。
- `contest_submission.py:119–146` 比较本 epoch 前的父骨干前缀、计数器和有限值，`171–189` 在计算候选指标及写候选之前调用。正常训练中仅校验 Adam 有限，不要求每次都变化。三项标记父摘要、过期摘要和错任务父文件的证据见 `marked/results.jsonl`；另有官方 SDK 18 项、回复解析 7 项、交接故障测试 73 项。
- **错误分类边界。** 如果训练函数自身先在 `Model.validate()` 中拒绝了非有限值，控制流没有到达 `contest_submission.py:179` 的训练后防护。A/B/C 三个额外 CLI 用例均发出 `round_failed / PARTICIPANT_EXCEPTION`，并且零上传。直属训练后检查收到非有限张量时，真实协议错误为 `TRAINING_STATE_INVALID`。此边界影响诊断粒度，未造成错误成功。计数器和非有限值同时违规时，代码先检查计数器。
- CLI 注入器仅替换容器内测试进程的拟合函数或验证钩子，然后执行原 `/app/harness.py train`。比赛宿主和模型回复为离线模拟；`round_failed`、退出码和上传事件是实际 SDK CLI 的输出。

## 正常路线与隔离预测

| 数据集 | 路线 | v4/v7 执行 epoch | v4/v7 最佳 epoch | v7 预测证据 |
|---|---|---:|---:|---|
| A | `dropout_continuation` | 61 | 45 | 声明产物通过 |
| A | `balanced_continuation` | 20 | 4 | 声明产物通过 |
| A | `clean_polish` | 16 | 0 | 未晋升；末次实际训练状态夹具通过 |
| A | `capacity64` | 35 | 19 | 声明产物通过 |
| B | `log_physics` | 64 | 63 | 声明产物通过 |
| B | `late_penalty` | 64 | 58 | 声明产物通过 |
| B | `clean_polish` | 63 | 5 | 声明产物通过 |
| C | `condition_capacity` | 40 | 24 | 声明产物通过 |
| C | `late_penalty` | 37 | 21 | 声明产物通过 |
| C | `clean_polish` | 64 | 60 | 声明产物通过 |

原始 CLI 训练每条路线使用 A 的 445 行或 B/C 各 2,048 行训练样本，并用 512 行分散公开验证样本选择。A clean_polish 真实训练后无改善，因此正常轮次保留父模型。其测试夹具取单独重跑的最后训练状态，重跑轨迹与原 CLI 逐项相同，只用于验证声明产物预测。

独立预测隐藏完整 `/app`，只挂载声明代码和检查点到只读目录。按候选原始 `predict_argv` 执行，仅靠预测上下文识别数据集。全量公开验证由本次晋升的 A balanced_continuation（1,244 行）、B clean_polish（1,679 行）和 C clean_polish（23,049 行）完成。全部 10 条路线另测了分散样本、流式响应、输入顺序和重复请求，输出与同一检查点的参考预测最大差值为 0。未复现 v3 缺入口或 A/B 缺 C 包的问题。公开验证无隐藏集数据。

## 环境、身份及范围

Debian 13.6、Linux 6.18.57、x86‑64、Docker 29.9.2。ZIP 长 221327 字节，校验 19 段镜像增量、71 份源码文件、完整归档及镜像内生产/SDK 字节。原标签为 `ptr-harness:updateguard-abc-v7-sdk104`。重建归档 68092416 字节，SHA‑256 为 `fd266432e0dae7b819f564fca91f4d0a8650a4529d5ffe20f6a77e6383dbf97f`。OCI 索引和 config 摘要分别是 `sha256:20f3c3f3d315e1a0ec9cdd8a16df5ea6e20cf9a373a31c5c763c286e2bf53068` 和 `sha256:52686c22fe038fe4014a4ccc13aa77a04a03b39393c26f4fdf541a7bf0c50d63`。

根文件系统只读、工作目录单独可写、测试容器禁网。rootless Docker 未启用 cgroups，容器级配额无法确认。用 `taskset` 和 `prlimit` 实测 CPU 亲和性为 0–1、地址空间硬上限 4294967296 字节。原镜像和生产代码保持原样。首轮辅助套件因可写临时目录或日志文件输出路径不足未通过，修正测试挂载后复跑通过；最终的交接测试仅挂入测试文件，生产模块与 SDK 均由镜像提供。

真实 API 请求、比赛平台试运行和正式评测均为 0，未上传参赛版本，花费 0 元。原人民币 50 元总预算未重置。

## 证据与复现

`summary.json` 为机器可读汇总，`cli-out/*-cli.jsonl` 为真实协议行和脱敏 stderr，`v7/routes/*/receipt.json` 为正常路线完整轨迹及隔离预测证据。运行 `reconstruct.py` 验证并重建镜像；`run-cli-faults.sh` 和 `run-cli-boundary.sh` 分别重放协议故障与内部分类边界；`routes.py v7` 以及 `v7/chain/verify_extended.py chain` 以交接机目录结构重跑正常路线和串联测试。原 v4 云端基准由 `summarize.py` 对照 `../capped/v4` 读取。
