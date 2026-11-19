# ptr parent checkpoint compatibility v9 — local draft, SDK 1.0.4

本包修复文档审计中的 F1：训练入口不再固定读取 checkpoint.npz。v9 是本地版本，尚未上传或提交。

父模型文件只从平台父产物的 checkpoint_paths 和文件清单中选择。候选路径的清单摘要必须匹配平台指定的 parent.checkpoint_sha256；随后仍由原版 rnd.parent.path 校验安全路径和真实文件摘要，再额外核对平台父摘要。支持普通文件名、嵌套目录、多个声明检查点中匹配摘要的文件，以及 sha256: 摘要前缀。多个同摘要副本按声明顺序选第一个，文件缺失或损坏即报错，不切换副本兜底。

不遍历父目录找权重，不采用未声明文件，不把 code_paths 当检查点，不调用新模型初始化，不改变父权重、Adam、标准化、训练超参数或晋升标准。保留 v8 的预测路径修复与 v7 的零更新防护。官方 SDK 和工业模型文件不修改。

## 验证

- test_parent_checkpoint.py：实际原版SDK CLI，对A/B/C的普通路径、更名嵌套路径、多检查点路径运行完整训练；对照既有行为、比较训练轨迹和检查点摘要；异常清单、损坏文件、未声明文件、危险路径均在模型调用及上传前拒绝。
- test_update_guard.py：原有10条正常训练路线、73个零更新/错误状态故障、3个retain。
- test_prediction_contract.py：保留预测路径、逐行输出、全量公开验证样本及10条路线产物隔离检查。

运行环境为本机Docker Linux/amd64、2核、4GiB、关闭网络、只读根目录。比赛宿主与模型回复是离线模拟；工业模型训练为真实计算。原有v8审计证据保留。详细本轮结果放在 output/platform_parentfix_v9_20261119。

文档审计中的 U1（宿主验证摘要结构及选择规则）、U2（enable_thinking 的服务端效果）、U3（wall_seconds 与结束阶段预留语义）仍需平台明确，本次不擅自假定这些未确认合同。B的同轴承分组增强仍关闭。

原50元共享预算不重置。没有新增付费模型请求、平台试运行或正式评测。本地构建不代表平台审核通过。旧版源码及镜像保留。

构建：sh build-image.sh。镜像 ptr-harness:parentfix-abc-v9-sdk104；归档 ptr-harness-parentfix-abc-v9-sdk104.tar。
