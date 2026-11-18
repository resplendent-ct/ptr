# ptr reply-fix submission v5 · SDK 1.0.4

本次平台提交准备包绑定最新持久化 Qwen Sampler，并汇总最新 A/B/C 研究结果。平台是否收到本包、是否启动运行，以 `output/platform_replyfix_v5_20261118/submission_status.json` 和平台回执为准。

- Sampler：`trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118`
- 基座：`Qwen/Qwen3.8-27B`。本轮新增 36 次优化器更新，选择第 3 轮；本次不新增微调。
- 官方 SDK `1.0.4`、`contest.harness.workspace.v2`、`chunked-v1`，官方源码和入口不修改。
- 平台执行器继承已验证的 v3 A/B/C 有界续训路线。最新本地研究模型在单独复现包中提供，尚未完整迁移为平台训练路线，也不替换平台提供的父检查点。

## 最新本地研究成绩

|任务|复核成绩|目标状态|
|---|---:|---|
|A Macro-F1|0.9625479058963172|20% 误差改善达标|
|B RMSE 分钟|170.66139691806154|10% 误差改善达标|
|C RMSE 周期|45.51573000321212|10% 目标未达标，阈值 41.395564314684826|

这是反复使用的公开验证开发成绩，不是平台或新留出测试成绩。C 轻量版 RMSE 为 45.524170066387846。完整最新复现包为 `ABC-Qwen-Budget50-Phase3-20261118.zip`，其中含模型参数、推理代码、验收、SwanLab 回读与哈希清单；TabPFN 分支含 1,000 行训练派生上下文及公开 v2 权重。

## 运行与预算

A/B/C 分别保留参数、Adam、标准化状态；扩容保持父函数。A 使用 dropout/类别加权/容量扩充/低学习率路线，B 使用 signed-log/physics/晚期惩罚，C 使用工况特征/容量/晚期惩罚。匿名行 ID 不用于恢复设备分组。每轮从公开训练实际拟合、公开验证筛选，保存后重载复测；主指标提升且辅助指标不退步才提交候选。预测分数原样返回，不依赖未约定的 current_validation。

所有模型请求由平台宿主执行，严格核对 Sampler 路径，不回退到基础模型。每任务最多十轮；每轮通常一次调用，仅收到确定完成但无效的回执后允许再调用一次。每次输出最多 min(4,096, 宿主上限) tokens，enable_thinking=False；上下文 UTF-8 不超过 16,000 bytes。每轮工业训练最多 64 epochs、600 秒，服从宿主剩余时间。镜像不含密钥、原始数据或历史模型权重。总新增 ¥50 预算不重置，平台启动前单独核对额度并预留，预留不等于实际账单。

## 验证

`test_model_decisions.py` 的 7 个测试覆盖空正文、仅思考内容、length 截断（包括看似完整 JSON）、格式与 schema、一次恢复、两次失败、未知 RPC 不重试及宿主 token 上限。
`verification-replyfix-integration.json` 为本次 A/B/C 实际父模型、各 256 条训练与 128 条验证、两 epochs 的离线 SDK 集成检查：首次空正文截断后成功恢复，两个真实测试回执 ID 保留，训练和状态上传完成；两次截断均在训练前停止。模型及宿主是测试替身。
`verification-linux.json` 为最终 Linux/amd64、2 CPU、4 GiB、无网络、只读容器中 A/B/C 各三条流式预测检查。官方 SDK 18 项测试另行重跑。以上不是实际网关或平台评测结果。

## 本次失败修复

用户确认上一轮的原因是模型输出达到长度上限、正文为空，旧代码随后调用 json.loads 失败。平台 UI 当时仍显示 unknown，用户提供的原因与平台公开回执分开记录。

新模块 model_decisions.py 先检查 finish_reason 与正文，再解析唯一 JSON 对象；不解析 reasoning_content，不接受被 length 截断的决策。关闭思考输出，要求短 reason，并提高输出上限但服从宿主限制。仅对有已完成 call_id 的无效回执重试一次；RPC_OUTCOME_UNKNOWN、连接失败和 SDK 异常直接向上传递。连续失败返回 MODEL_REPLY_TRUNCATED / EMPTY 等明确错误码，不伪造保留父模型成功。成功轮状态保存每次回执的 call_id、结束原因、长度、用量和诊断码；失败轮同样记录到工作目录和 stderr。

当前平台的“可行性检查（不计分）”仅检查入口，不证明完整训练、预测或合规。新提交只发起一次该检查，不启动正式评测。真实网关是否尊重 enable_thinking=False 及能否完成正文，仍需实际执行回执验证。


构建：`sh build-image.sh`。将导出的未压缩 Docker tar 上传镜像栏；在新版本表单选择持久化 Sampler，填写上述完整路径、源码仓库、实验记录和报告。仅启动一次试运行，不选择正式评测。源代码仓库发布和平台提交由当前回执确认。

调参 profile：`A-Tuning`、`B-Tuning`、`C-Tuning`，历史 A/B/C 保持分开。实验记录：https://swanlab.cn/@ptr/industrial-cpu-continuation 。Qwen 训练记录为该项目 `1dmbzq1t`，C 最新阶段为 `w4ec5i5x`。Qwen 路线测试命中由 7/12 到 8/12，但 regret 恶化，未宣称其独立因果贡献。

## Full prior research materials

Unchanged A/B/C research models and training source remain at https://github.com/resplendent-ct/ptr/releases/tag/latest-results-20261118-v4 . This folder contains the new platform harness source, patch, validation evidence and revised report.
