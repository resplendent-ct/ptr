# A、C 传感器表示与局部纠错

A 的最大收益来自限制纠错范围。用同一组训练权重和完全相同的气体响应形状证据，只在骨干首选乙醇或乙醛时纠错，比六类统一混合更能应对后续批次。C 从官方起点出发，按运行工况标准化传感器优于全局标准化；从历史保留模型出发，本轮仍应保留父节点。两个结论均来自真实 CPU 训练，驱动提案和人工对照按协议固定。

## A · 去掉共同幅度能解决多少漂移

A 用 Batch 1 的 445 行训练，在 Batch 2 的 1,244 行及此前已查看的 Batch 3–6 的 4,244 行评测。每个种子从相同官方父节点续训 4 个 epoch、16 步。下表为种子 42、43、44 的平均，历史 v17 行引用原冻结模型的评测。固定六类汇总混淆矩阵后计算 Macro-F1。[历史时间外评测](../../output/A_batch_audit_20261121/local-validation/REPORT.md)

| 方法 | Batch 2 Macro-F1 | Batch 2 准确率 | Batch 3–6 Macro-F1 | Batch 3–6 准确率 |
|---|---:|---:|---:|---:|
| 官方父节点 | 0.7140 | 87.86% | 0.4843 | 64.92% |
| 本轮续训骨干，关闭新预测头 | 0.7173 | 88.37% | 0.4917 | 65.39% |
| 绝对响应核回归 | 0.6915 | 89.71% | 0.3320 | 55.91% |
| 去除跨传感器共同幅度 | 0.6873 | 78.38% | 0.3800 | 57.20% |
| 六类瞬态近邻 | 0.6003 | 68.41% | 0.3236 | 53.49% |
| 六类瞬态/稳态比值近邻 | 0.5496 | 79.26% | 0.4707 | 52.76% |
| **相同比值近邻，仅纠正乙醇/乙醛** | **0.8877** | **95.18%** | **0.6295** | **72.15%** |
| 历史保留 v17 | 0.9724 | 98.79% | 0.5311 | 60.49% |

前两组实验分别改变跨传感器共同幅度、同一传感器的瞬态与稳态之比。两种变化都提高了时间外 Macro-F1，但统一覆盖六类会损害骨干原本较强的类别。第三组只改变同一个比值近邻预测头介入的位置。原官方混淆矩阵中有 108 条乙醛被判为乙醇，因此事前指定这对气体。程序核验两路骨干、Adam 状态、源参照、标签、尺度和温度完全相同。种子 42 在后续批次的 4,244 行中，有 1,972 行允许纠错，551 行改变类别；其余 2,272 行的完整概率向量逐值一致。所有行上其余四类的概率也保持一致。输入只使用单次测量的 128 个特征。[传感器及八个描述符的原始说明](https://archive.ics.uci.edu/dataset/224/gas) · [单因素协议](pair-scope.json)

| 时间批次 | 历史 v17 Macro-F1 | 局部纠错 Macro-F1 |
|---|---:|---:|
| Batch 3 | 0.6619 | 0.7824 |
| Batch 4 | 0.4322 | 0.6296 |
| Batch 5 | 0.5504 | 0.7722 |
| Batch 6 | 0.3034 | 0.3964 |

局部纠错的收益有明确边界。种子 42 在后续批次正确识别 254/345 条乙醛，但只有 3/467 条甲苯；六类统一混合识别出 419 条甲苯，却只识别出 2/358 条氨。三个新种子 142、143、144 的局部纠错平均 Macro-F1 为 **0.6290**，准确率 **72.18%**。这验证了同一投影上的种子稳定性。Batch 3–6 已用于本轮开发，所有结果限于本地研究；Batch 7–10 保持封存，比赛隐藏集仍待独立验证。[首轮](results/a-primary.jsonl) · [比值对照](results/a-followup.jsonl) · [局部纠错](results/a-pair.jsonl) · [新种子](results/a-pair-rep.jsonl)

## C · 哪些收益能从官方起点迁移到强父节点

C 的公开训练集有 113,089 行，公开验证有 23,049 行、106 台与训练集不重叠的发动机。每个种子从指定父权重和 Adam 状态续训 2 个 epoch、884 步。两路使用相同的传感器、工况指示、训练行和高斯核基函数构造方法。第一个实验只改变传感器的均值和尺度来自全局还是相应工况。六个工况中心只从源训练的三项运行设置拟合；预测每行只用该行的设置和传感器读数。

| 三种子均值 | RMSE（循环） | MAE（循环） | 高估量 P95（循环） | NASA 非对称总分 |
|---|---:|---:|---:|---:|
| 官方父节点 | 52.869 | 38.900 | 72.19 | 5.82×10⁹ |
| 续训骨干，关闭新预测头 | 49.727 | 35.786 | 66.38 | 4.49×10⁹ |
| 全局标准化 | 50.923 | 37.443 | 67.35 | 2.77×10⁹ |
| **按工况标准化** | **48.206** | **33.980** | **64.63** | **5.66×10⁹** |
| 历史强父节点 | 45.996 | 32.040 | 64.03 | 1.28×10¹⁰ |
| 强父节点续训，工况头拟合完整寿命 | 47.577 | 33.380 | 64.73 | 8.30×10⁹ |
| 强父节点续训，工况头拟合骨干残差 | 46.390 | 32.251 | 64.30 | 2.08×10¹⁰ |

官方起点上，工况标准化相对全局对照降低 RMSE **5.34%**。FD001、FD002、FD003、FD004 的 RMSE 分别从 40.85、40.63、50.66、61.37 降至 38.87、39.46、46.17、58.05。三个种子分别有 84、83、84 台发动机改善。新种子下总体 RMSE 从 50.906 降至 48.293，分别改善 82、83、82 台。NASA 总分对极端高估更敏感，两组种子上均比全局对照更差。

在真实的历史强父节点上，学习残差相对拟合完整寿命改善了 1.187 个循环，但两个候选均未通过相对父节点的 RMSE/MAE 门槛。harness 实际选回了父节点。工况方法可作为官方冷启动路线，已有强模型继续使用原 checkpoint。[官方起点](results/c-primary.jsonl) · [新种子](results/c-primary-rep.jsonl) · [强父节点](results/c-followup.jsonl)

## 复现与核验

在仓库根目录安装 `python -m pip install -e .`，准备官方 A/C 开发包并按根 README 设置 `RSI_SEAL_KEY`。C 强父节点由仓库内的检查点及 SHA-256 指定。以下命令完成盲评，A 的时间外投影只在两路成绩揭晓后供独立核验器读取。

```sh
python research/ac-sensor-representation/run_pair.py A pair
python research/ac-sensor-representation/run_pair.py C primary
python research/ac-sensor-representation/run_pair.py C followup
python research/ac-sensor-representation/run_pair.py A pair --replication
python research/ac-sensor-representation/run_pair.py C primary --replication
python research/ac-sensor-representation/temporal.py /path/to/uci-gas.zip runs/temporal.jsonl
python research/ac-sensor-representation/evaluate.py A runs/pair-a --stage pair --temporal runs/temporal.jsonl --output runs/gas-evidence.jsonl
python research/ac-sensor-representation/evaluate.py C runs/primary-c --output runs/engine-evidence.jsonl
python -m unittest discover -s tests -v
```

使用 `A primary` 和 `A followup` 可复现前两组 A 对照。核验复制种子实验时向 `evaluate.py` 传入 `--replication`。时间外转换器校验原始归档 SHA-256，仅解压 Batch 3–6，生成的投影与既有开发清单逐字节匹配。本轮未调用付费模型或提交比赛试运行。

CPU 训练、验证及 SDK 预测在禁网 WSL 沙箱内执行。研究脚本核验每个分支的成绩承诺、父状态、预算、继承参数与 Adam 摘要，并用候选自己声明的 SDK 文件在新进程中对重复、乱序输入预测。A 局部纠错与 C 强父节点对照另行同种子复跑，终点 checkpoint、预测摘要和逐组结果完全一致。自动化测试 37 项通过。JSONL 中的 `commitment` 记录包含原始已揭晓载荷和 nonce，可按仓库 `rsi.storage.encoded` 的规范编码独立重算 SHA-256。[初始协议](protocol.json) · [第二阶段](followup.json) · [复制种子](replication.json)
