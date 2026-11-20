# ABC 外部验证与论文续训研究（2026-11-20）

**研究与接口修复已完成；新候选未推广为生产方案；未提交比赛平台。** 原“ABC 全部历史最佳”目标尚未达到：A 保持最佳，B/C 仍落后于历史数值，且新候选的外部验证显著退步。

[PDF 报告](ABC-泛化验证与论文训练方法-20261120.pdf) · [源码](../artifacts/contest-abc-historical-v13/) · [复现步骤 / 数据来源 / 论文](../training/external_validation_20261120/) · [预注册](../output/continuation_abc_v13_20261120/paper-study/preregistration.json) · [24 个固定对照摘要](../output/continuation_abc_v13_20261120/paper-study/summary.json) · [外部逐设备结果](../output/external_validation_20261120/model-evaluation/results.json)

| 任务 | 原开发集研究成绩 | 外部验证结果 |
| --- | --- | --- |
| A | Macro-F1 0.971672 / accuracy 0.987138 | 尚未找到兼容的独立数据，不能宣称完成外部验证 |
| B | RMSE 177.9669 / MAE 138.5716 分钟 | FEMTO RMSE 804.74，差于 v12 的 549.12 |
| C | RMSE 45.9959 / MAE 32.0401 循环 | PHM08 RMSE 110.11，差于官方父模型的 85.12 |

已实现并测试 SAM 分类骨干、按设备的混合 Group DRO；3 种子固定预算、相同父检查点比较，无方法通过预设保留条件，负结果全部保留。Group DRO 是 epoch 级 25% 风险混合适配，不冒充完整论文复现。没有将这些方法加入默认生产路线。

B 的平台分组问题已修复：完整物理元数据才启用同设备训练；未知时明确回退。推理不用设备 ID 或标签。49 项单元测试、15 条正常更新路线、110 个更新故障、18 种基线预测布局、30 种候选布局、12 个非法预测路径、9 次父路径训练、9 个选择边界、33 个非法父产物和官方 SDK 18 项均通过。本地宿主/模型回复模拟，不代表平台合规裁定。

新验证集：FEMTO 360 行/3 轴承用于验证，360 行/3 轴承保留审计；PHM08 13,361 行/62 发动机用于验证，32,557 行/156 发动机保留审计。RUL 由完整失效轨迹按明确端点规则计算。窗口长度和工况变化意味着这些是跨域压力测试，不是同分布测试。外部数据未训练、未校准、未选型，审计集未评分。

SwanLab：[A 固定对照](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/w351ta91)、[B 固定对照](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/xbjjb58q)、[C 固定对照](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/1kpqiy6b)、[B 外部诊断](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/fuuquh7j)、[C 外部诊断](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/hq0jbmmy)。上传后全部逐点回读核验。

生产源码包不带外部数据或研究权重。少量冻结父 checkpoint 仅保留在 `output/` 研究目录供复现，不能替换平台父检查点。完整原始外部数据、验证/审计样本、凭据和 SwanLab 本地登录缓存不上传。新增付费模型调用与平台运行均为 0；共享 50 元预算不重置。
