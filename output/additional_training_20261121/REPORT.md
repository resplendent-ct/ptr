# A 新训练数据候选核查（2026-11-21）

已实际下载并检查 3 个公开数据包，两个已整理成保持原始语义的 NPZ。它们都不能直接作为当前 A 的 128 维输入。**本轮 A/C 训练新增外部训练样本数为 0**；不能把下载完成写成已接入训练，更不能把同源重复数据写成独立泛化验证。

当前 A 是 16 个传感器 × 8 个特征，类别为 Ethanol、Ethylene、Ammonia、Acetaldehyde、Acetone、Toluene。输入长度相近不代表物理量、传感器顺序或标签语义一致。

|候选|实际文件检查|与 A 标签重合|接入判断|
|---|---|---|---|
|[UCI 1081 低浓度气体](https://archive.ics.uci.edu/dataset/1081/gas+sensor+array+low-concentration)|90 行；每行标签、浓度、9,000 个读数；10 传感器 × 900 时刻；数值有限|乙醇、丙酮、甲苯，共 45 条|优先作为跨传感器辅助训练候选，不能直接填充成 128 维|
|[UCI 308 流量调制气体](https://archive.ics.uci.edu/dataset/308/gas+sensor+array+under+flow+modulation)|58 次实验、5 批；432 特征；乙醇 15、丙酮 15、混合气 20、空气 8；数值有限|纯乙醇、纯丙酮，共 30 条|可做分批次辅助训练；16 传感器各 27 特征，与 A 的特征定义不同|
|[Zenodo 13854443 漂移数据](https://zenodo.org/records/13854443)|4 个 MAT；分别 210、211、209、206 行，均 37 维，带数字标签|气体名称映射未知|暂不纳入；37 列含义、气体映射、样本是否重复、许可仍需确认|

UCI 两个来源页面均注明 CC BY 4.0；作者、DOI 和下载来源见原页面。Zenodo 下载 MD5 与作者发布值一致，但页面文本未明确显示许可，不能把“可公开下载”视为已确认可复用。

UCI 1081 每种气体各 15 条，浓度为 50/100/200 ppb。已核验 CSV 中气体标签是文字，无须猜测数字标签顺序。UCI 308 的混合气和空气保留原标签，未重标为任一纯气体；批次及实验号也保留。

后续若接入：先建立具有物理依据的域适配或传感器通用表征，再做源数据训练对照；以完整实验/批次分组，不能把同一次测量切出的窗口随机拆为训练和验证。现有 FEMTO/PHM08 外部验证和 audit 不进入训练。UCI 224 与 270 是同一批原始观测的版本关系，不作为“新增数据”。

可进一步研究但本次未下载的候选包括 [UCI 251 开放采样气体](https://archive.ics.uci.edu/dataset/251/gas+sensor+arrays+in+open+sampling+settings) 和 [Zenodo 6821340 MOS 迁移学习数据](https://zenodo.org/records/6821340)。前者通道数量与当前 A 不同；后者是多气体混合浓度任务，均需另行验证转换方法。

复现：`training/additional_training_20261121/download.py`、`inspect_data.py`。下载 SHA256/MD5 见 `data/additional-training-20261121/download-manifest.json`；检查结果见本目录 `inspection.json`；原生数组位于 `data/additional-training-20261121/inspected/`，未上传原始数据到 GitHub。
