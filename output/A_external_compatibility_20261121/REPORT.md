# A 新独立验证集兼容性核查（2026-11-21）

按用户确认的选择：优先寻找兼容数据，若找不到就说明限制。本轮检索并结合已有原生文件检查，共核对 13 个候选来源，**未确认任何可直接验证当前 A 的新独立数据集**。这是检索范围内的结论，不是断言其他地方绝不存在。

本轮没有运行模型评分，没有生成新准确率或 Macro-F1，没有适配训练，没有读取保留 audit，也没有使用原 UCI 的后续批次代替独立来源。原 A 检查点及其分数不变。

## 为什么不能直接验证

A 的输入不只是长度为 128 的数组，而是固定 16 个传感器、每个 8 项特征，含电阻变化、按暴露电阻归一化的变化量，以及升/降阶段 EMA 特征。传感器通道、单位、采样与提取方法均需要核对。补零、重复通道或把别的 128 个数塞入模型会产生输出，但不能构成有效验证。

部分气体重合的独立数据，在测量特征兼容时可做明确标注的分类型外部诊断；不能据此报告完整六分类 Macro-F1。本次候选连测量兼容性也未确认，因此没有强行评分。

## 逐项证据

前三个已下载的非同源候选（UCI 1081、UCI 308、Zenodo 13854443）有实际文件检查，见此前 `output/additional_training_20261121/inspection.json`。其他候选依据官方/作者数据页面核查，未将“检索到页面”写成“已下载或验证”。

|来源|不采用原因|
|---|---|
|[uci270](https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+at+different+concentrations)|原 UCI 224 的同一批 13,910 条观测增加浓度信息，不能作为新的独立来源。|
|[uci1081](https://archive.ics.uci.edu/dataset/1081/gas+sensor+array+low-concentration)|已核验 90×9000 原生读数，10 个传感器；仅乙醇、丙酮、甲苯与 A 重合。|
|[uci308](https://archive.ics.uci.edu/dataset/308/gas+sensor+array+under+flow+modulation)|已核验 58×432 特征；每个传感器 27 项，原始响应已按基线归一化；纯气体仅乙醇和丙酮。|
|[uci361](https://archive.ics.uci.edu/dataset/361/twin+gas+sensor+arrays)|5 个 8 传感器阵列；TGS2611/2612/2610/2602，不是 A 的 16 传感器配置；气体为乙醇、乙烯、甲烷、CO。|
|[uci322](https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures)|16 个同型号系列传感器，但为连续混合气浓度任务；仅乙烯与 A 重合；无已核验的同定义 128 特征映射，不能当六分类验证。|
|[uci251](https://archive.ics.uci.edu/dataset/251/gas+sensor+arrays+in+open+sampling+settings)|72 个传感器的开放风洞时序；不能直接对应 A 的固定 16 传感器特征。|
|[uci487](https://archive.ics.uci.edu/dataset/487/gas+sensor+array+temperature+modulation)|14 个温度调制传感器，目标为 CO 浓度，不在 A 六类内。|
|[zenodo13854443](https://zenodo.org/records/13854443)|已核验四个 MAT 的 37 列数值和数字标签；气体名称、列语义尚无确认。|
|[zenodo6821340](https://zenodo.org/records/6821340)|3 个 SGP40、各 4 子传感器、温度循环，标签为多种混合气浓度及湿度。|
|[zenodo15423482](https://zenodo.org/records/15423482)|两次跨年的 SGP40 实验；每个传感器四像素、温度循环、混合气浓度标签。|
|[zenodo15681119](https://zenodo.org/records/15681119)|62 个 MOX 传感器；二乙酰、2-苯乙醇、乙醇，仅乙醇与 A 重合。|
|[zenodo19557093](https://zenodo.org/records/19557093)|温度调制冗余阵列，8 种传感器、12 个重复及 16 种负载电阻；气体为乙醇、丙酮、丁酮。|
|[zenodo13283893](https://zenodo.org/records/13283893)|MQ2/MQ3/MQ5/MQ6/MQ7/MQ8/MQ135 传感器读数，非 A 的传感器体系。|

UCI 270 官方说明其为原始漂移数据增加浓度信息，不能因为换一个下载地址就称为新数据。原包公开训练是 Batch 1（445 条），旧开发验证是 Batch 2（1,244 条）；其他同源批次可以用于另行设计的时间漂移研究，但不等于新增独立采集。平台隐藏名单未公开，本轮也没有假定这些批次与隐藏数据无交集。

## Qwen 复现状态

用户授权的顺序是“新数据验证一次，确认后调用一次 Qwen 复现”。有效新验证这一前置条件尚未满足，因此 **Qwen 调用数为 0，新增费用预留为 0**。没有读取 API 凭据、发出采样请求或用旧验证成绩冒充前置确认。一次调用的授权未被消费。

当前冻结 A 候选：`output/continuation_fusion_v17_20261121/jobs/A-fusion-anchor-lr2e-05-seed42/last.npz`，SHA256：`57f08552978f18cab53f004c7b990299d2151242dc006516283f23a581dcf950`。上一轮旧开发集 Macro-F1 0.9723734213、Accuracy 0.9879421222 仍是旧开发成绩，不是本次外部结果。

没有创建新的 SwanLab 训练/验证曲线，因为本轮没有有效评分或训练。此前 v17 曲线保持原样。若以后取得兼容的新采集数据，应先固定数据摘要、来源独立性、类别映射、分组及模型，再执行一次冻结验证；之后才能按既定授权进行一次 Qwen 复现。
