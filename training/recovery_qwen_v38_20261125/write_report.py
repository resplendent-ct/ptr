import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';r=json.loads((OUT/'summary.json').read_text());g=json.loads((OUT/'guard-verification.json').read_text());q=r['qwen'];live=r['live_recovery']
rows=[]
for x in r['rejected_floor_confirmation']:
 if x['key']=='B':rows.append(f"| {x['scenario']} / {x['flow']} | {x['old_mean']:.3f} → {x['candidate_mean']:.3f} | {x['old_worst']:.3f} → {x['candidate_worst']:.3f} |")
res=[]
for k,x in r['resource'].items():res.append(f"| {k} | {x['old']['cpu_seconds']:.2f} → {x['new']['cpu_seconds']:.2f} | {x['old']['uploaded_bytes']/1e6:.3f} → {x['new']['uploaded_bytes']/1e6:.3f} | {x['old']['epochs']} → {x['new']['epochs']} |")
text=f'''# v38：真实 Qwen 规划修复与正式提交

2026-11-25。本版保留 v37 的预测和续训核心，修复真实大模型调用暴露的输出可靠性和路线解释问题。额外短寿命预测下限方案未通过确认，已剔除。本文记录正式提交前的本地证据；尚无本次正式成绩。

## 最终交付内容

- 明确将大模型绑定由历史微调 Sampler 改为官方基础模型 `Qwen/Qwen3.8-27B`。这次是经过实测后的版本切换，不是失败后静默回退；没有重新微调大模型。
- 规划上下文明确说明传感器校准实际更新训练统计估计的输入尺度，极小学习率仅用于继承网络更新。建议优先探测该路线，但不强制替换大模型决策。
- 实际训练配置、可选路线、晋级规则、B 的短寿命 3% 保护、A/C 原工况保护均保持 v37。预测函数与训练函数已通过语法树及文件摘要比较；只有规划上下文函数改变，另有模型绑定和版本标签常量变化。
- 延续 v37 的有限历史记忆和 UTF-8 无损保存；不包含被剔除的短寿命下限。

## 真实 Qwen 调用结果

本轮完成 **{q['actual_sampling_requests']} 次真实采样**，服务返回输入 Token {q['input_tokens']}、输出 Token {q['output_tokens']}，合计 **{q['input_tokens']+q['output_tokens']} Token**。另有一次本地分词接口类型错误，在发送前失败；已离线复现，未计为付费采样。保守费用预留累计 {q['reserved_cny']:.4f} 元，包含该本地错误的预留；预留不是实际账单，未自动充值或重置原预算。

| 相同的 B 路线请求 | 历史微调 Sampler | 基础 Qwen |
|---|---:|---:|
| 输入 Token | 855 | 855 |
| 输出 Token | 384 | 44 |
| 完成状态 | 重复文本直到截断，拒绝执行 | 正常 JSON，选中 risk_continue |
| 总 Token | 1239 | 899 |

同一请求总 Token 减少约 27.4%，输出 Token 减少约 88.5%。这是一对实际请求的比较，不是全任务费用预测。历史微调模型的两次采样都被截断，其中一条是研究建议，另一条是实际路线选择；没有把截断内容补写成有效决策。

基础模型五次路线回答均正常结束并符合所需 JSON 字段，但“格式有效”并不等于“选择有效”。修复说明之前，它在变化工况中依次选择 risk_continue 和 energy_continue，均未通过晋级，B MAE 留在 511.267。原上下文把校准也显示为 clean_polish，并只突出 1e-9 学习率，省略了输入变换的作用。

补充校准目的与建议优先路线后，在其他数值、候选集合和约束相同的请求上，Qwen 选择 **sensor_recalibration**。随后使用保存的真实回答重放官方 SDK；每个重放请求与原真实请求逐字核对相等，未伪造新调用，也未产生额外采样费用。

| 修复后的实际训练 | 更新前 | 更新后 |
|---|---:|---:|
| B MAE | {live['before']['mae']:.6f} | {live['after']['mae']:.6f} |
| B RMSE | {live['before']['rmse']:.6f} | {live['after']['rmse']:.6f} |
| 0–30 分钟 MAE | {live['short_before']['mae']:.6f} | {live['short_after']['mae']:.6f} |
| 0–30 分钟 RMSE | {live['short_before']['rmse']:.6f} | {live['short_after']['rmse']:.6f} |

短寿命两项指标均保持在原 3% 上限内；继承网络执行真实更新后才晋级。这里的改善来自让已有有效校准被真实规划器选中，**不宣称预测算法本身比 v37 更准**。原输入 MAE 为 109.771，强扰动恢复到 130.285 仍未达到完整恢复目标。实际调用通过本地 PyTRIO/SDK 适配器完成，关联 ID 不是赛事平台正式回执；保存回答的重放耗时不包含原采样等待时间。

## 剔除的研究方案与完整失败记录

研究尝试用训练集中 0–30 分钟目标中位数作为保护预测下限，保留旧 100 个配置并增加固定配置，总计 199 个；不使用验证标签拟合该数值。两组开发场景的 MAE 曾降至 109.619 和 129.216。

预测代码在查看新确认参数前冻结。确认 seed 19031 / magnitude 0.25、seed 21001 / magnitude 0.35，覆盖突变、渐变和重复工况。A 两组重复序列，B 每组各三序列，C 一组重复和一组渐变；新旧合计 **240 轮真实离线续训**，全部结果保留。重复序列十四步是扩展压力实验，不是平台的十轮 SDK 运行。

| B 确认场景 | 平均 MAE：v37 → 下限候选 | 最差 MAE：v37 → 下限候选 |
|---|---:|---:|
{chr(10).join(rows)}

第二组渐变最差误差明显上升，违反事先设定的无回退要求，因此整个下限方案被剔除，而不是只展示改善场景。`rejected-floor-freeze.json` 及 `rejected-floor-source/` 保存对应版本；最终 `stage_recovery.py` 已恢复为与 v37 字节相同的文件。随后修改的规划说明不参与上述离线第一可执行路线回放，不把旧实验结果冒充真实 Qwen 测试。

## 最终版本验收

- 本机和 Linux/amd64 各 **161 项测试通过**。
- A/B/C 各从官方初始检查点完成十轮 SDK 真实训练回放；逐轮指标、最终权重、Adam、缩放器和元数据与 v37 相同。规划器为明确标识的本地替身，这项检查用于隔离训练实现。
- 最终镜像完成原分布 25,972 条、混合工况 25,972 条逐条预测；另核验重排、重复查询、独立候选包的嵌套/外部/默认路径以及缺失检查点拒绝。容器断网、只读、1 CPU。
- 使用 v37 预测算法的新参数确认检查点，在最终运行时重新加载，完整原分布预测逐位一致；所有已测历史工况满足 5% 保护。渐变中有微小数值退化，未声称所有保持率精确 100%。
- 最大有效参数 A {g['limits']['A']['max_parameters']:,}、B {g['limits']['B']['max_parameters']:,}、C {g['limits']['C']['max_parameters']:,}，包含冻结副本；检查点及展开大小均小于 16 MiB。官方 SDK 文件不变，镜像没有数据集、研究权重或凭据。

## 相同 SDK 流程的资源对照

全局顺序运行 v37 与最终 v38，每个任务十轮，工况及每轮所有指标一致。模型为相同第一可执行路线替身，真实 Qwen Token 证据另见前文。

| 任务 | CPU 秒：v37 → v38 | 上传 MB：v37 → v38 | epoch：v37 → v38 |
|---|---:|---:|---:|
{chr(10).join(res)}

上传包含候选及状态的累计字节，MB 按十进制计算。预测训练核心不变，因此不将小幅 CPU 波动解释为算法加速，也不声称本轮进一步降低了全部资源。上下文与包体的细微变化已计入上表。沿用 v37 的资源优化不能重复算作 v38 新收益。

## 限制及提交材料

真实 Qwen 实验只覆盖 B 的规划上下文，五次有效基础模型回答不足以保证所有未来 A/B/C 决策。仅建议校准优先，不强制选择；未来模型仍可能选错。公开数据反复用于开发，新增变换参数不是独立数据集。历史校准最多三个加当前分支，不能保证无限工况或任意概念变化。官方全标签重训上界、恢复指标映射及资源排名仍未取得，不估算官方 35 分得分。

- 源码：`artifacts/contest-abc-recovery-qwen-v38/`
- 镜像：`ptr-harness:recovery-qwen-v38-sdk104`
- 提交模型：`Qwen/Qwen3.8-27B`，不是历史微调路径。
- 镜像文件：`artifacts/ptr-harness-recovery-qwen-v38-sdk104.tar`
- 源码证据包：`artifacts/ptr-recovery-qwen-v38-source.zip`
- 平台说明：`output/pdf/ptr-v38-submission.pdf`

用户授权取得成果后提交一次正式运行。本轮曾观察到上次正式成绩为 59.63、次数已用 2/3；实际提交前仍需再次核对。本次未启动任何正式运行。最终运行 ID、状态和次数以单独提交回执为准。
'''
(ROOT/'docs/v38真实Qwen规划修复与正式提交.md').write_text(text)
print('REPORT WRITTEN')
