# v14 续训结果（2026-11-20）

完成 36 个固定实验、2304 个真实 epoch；新增付费调用与平台提交均为 0。外部验证和保留审计集本轮均未评分。

本轮保留源父模型原有配对/辅助任务等训练项，对照额外 L2-SP。所有方案提前固定；模型与优化器均继承，没有重置训练。分组对照中的样本已被父模型见过，所以它检验续训遗忘，不能解释成全新独立验证。

|任务 / 方案|原开发集主指标均值|次指标均值|源分组门槛|最终决定|
|---|---:|---:|---|---|
|A / matched|0.971633|0.987138|未通过|retain_parent|
|A / l2sp|0.971633|0.987138|未通过|retain_parent|
|B / matched|187.371543|146.248147|未通过|retain_parent|
|B / l2sp|187.276132|146.149539|未通过|retain_parent|
|C / matched|46.287782|32.207365|未通过|retain_parent|
|C / l2sp|46.280594|32.201366|未通过|retain_parent|

均值来自 3 个预先固定的随机种子，不挑单次最优。完整各设备、各种子、标准差及父模型比较见 `summary.json`。没有通过预设条件的候选不替换原检查点，也不据此宣称泛化或历史最佳。

## 实现与测试

L2-SP 固定父骨干参考值并校验摘要；保存恢复保留同一参考、Adam 和续训计数。C 配对采样向量化经随机数状态、抽样和完整 epoch 数值一致性测试确认。56 项本地测试通过，6 个冻结候选在禁网、只读 Linux SDK 独立预测中通过。默认生产路由未启用新方法。

[L2-SP 原论文（ICML 2018）](https://proceedings.mlr.press/v80/li18a.html)。本实现是在匹配的原训练目标上添加骨干参考惩罚，已有正则项保持，是受论文启发的适配实验。

## SwanLab

- [A-v14-matched-L2SP-source-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/vz8ihuw5)
- [B-v14-matched-L2SP-source-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/y5a7r8bk)
- [C-v14-matched-L2SP-source-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/7h6yiiyh)
- [A-v14-matched-L2SP-full-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/8wuz7oyt)
- [B-v14-matched-L2SP-full-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/cbe4zbe9)
- [C-v14-matched-L2SP-full-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/kd02qx42)

以上曲线均已逐点回读核验。每 step 是一个真实训练 epoch，`trial/index` 区分从同一父检查点出发的独立试验，终点才加入评估指标。

原始外部数据与审计标签未加入本交付。研究候选仅保存在本地 output；提交镜像不包含训练得到的研究权重。后续若尝试新方法，应继续使用训练内诊断预注册，而非围绕已知外部成绩选择参数。
