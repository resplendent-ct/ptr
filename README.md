## 新外部验证补充（2026-11-20）

[冻结候选的外部实测](output/external_validation_20261120/v15-v16-followup/REPORT.md)：B v15 在 FEMTO 的 RMSE/MAE 为 **449.8319 / 333.1546**，比当前父模型和此前外部表现更好的 v12 均有总体改善；v16 为 589.9817 / 449.1549。C 检查点未变，仍为 110.1091 / 85.2323，无提升。未训练、校准或按外部分数替换模型，保留 audit 未评分；SwanLab 已逐指标回读核验。

## 本轮续训 v15/v16（2026-11-20）

[结果、源码与 SwanLab](continuation-20261120-v15-v16/)：完成 30 个训练实验/分组诊断、1,440 个真实 epoch。B 直接分支 RMSE/MAE 为 172.582808 / 136.706307；更均衡的残差分支为 175.869754 / 138.156235，三根验证轴承 MAE 均改善。A、C 保留原检查点。两个 B 方案均通过三种子总体双指标复验，但旧开发集已反复用于调参，源分组仍有退步，未宣称独立泛化提高。SwanLab 五组曲线全部回读核验，未提交平台。

## 本轮续训 v14（2026-11-20）

[v14 结果与源码](stability-20261120-v14/)：完成 36 个固定实验、2,304 个真实 epoch，对照原目标续训与 L2-SP。新候选未通过保留条件，ABC 均保留原检查点；外部验证和 audit 本轮未评分，未提交平台。56 项测试与六个候选的 Linux SDK 独立预测通过，SwanLab 六组逐 epoch 曲线已回读核验。

## 最新研究：独立验证与论文方法（2026-11-20）

[v13 研究报告与源码](research-20261120-v13/)已记录 B 物理分组修复、24 个预注册论文方法对照和新外部验证。A 保持最佳，B/C 尚未达到历史最佳且外部表现退步；新候选不推广为生产方案，未提交比赛平台。SwanLab 已同步并回读核验，保留审计集未评分。此交付是研究快照，历史平台与发布记录保留。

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
