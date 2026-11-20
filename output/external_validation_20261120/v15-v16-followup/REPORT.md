# v15/v16 新外部验证集复查

此前 v15/v16 训练报告中的提升仅来自原开发集。本次在用户询问后，对已经冻结的检查点做单次外部评估；没有重新训练、校准、选择模型或访问保留 audit 集。历史训练记录中的“当时未做外部评分”保持不变。

## B：FEMTO / PRONOSTIA，360 条样本、3 根独立物理轴承

RMSE / MAE 单位均为分钟，越低越好。数据 SHA 与最初冻结清单一致。

|模型|RMSE|MAE|
|---|---:|---:|
|official_baseline|719.162213|595.571432|
|v12_final|549.124433|339.032607|
|v13_source_parent|804.742248|641.721837|
|v15_direct_seed42|449.831852|333.154570|
|v16_residual_seed42|589.981712|449.154898|

v15 直接分支相对当前 v13 父模型，RMSE 降低 44.10%、MAE 降低 48.08%；三根 FEMTO 验证轴承的 RMSE、MAE 均改善。相对此前表现更好的 v12，RMSE 降低 18.08%、MAE 降低 1.73%。但对 v12 的逐设备改善并不一致：Bearing2_1 的 MAE 从 409.3288 上升到 501.0757，其他两根下降。

v16 残差分支相对当前父模型改善，但总体成绩仍不如 v12，也不如 v15。此前“更均衡”的称呼针对原开发集三根轴承的 MAE，不能套用到这份新数据。

## C：PHM08，13,361 条样本、62 台发动机

|模型|RMSE（周期）|MAE（周期）|
|---|---:|---:|
|official_baseline|85.122334|66.181858|
|v13_source_parent|110.109070|85.232315|

C 本轮保留原检查点，因此外部成绩没有变化；本次重复评估严格复现先前结果，且仍差于官方 baseline。A 尚未得到符合现有输入格式和标签体系、可作为独立新验证集的数据，不能报告新数据集上的提升。

## 解释边界

FEMTO 与原 XJTU 数据的窗口长度不同，PHM08 有不同运行条件。这是跨设备/条件诊断；B 的改善是这份外部验证集上的实际改善，不能据此宣称已解决过拟合或在所有工况改善。尤其 B 只有 3 根验证轴承，且绝对误差仍较大。

五个原对照检查点的总体指标与此前结果在严格数值容差内一致；两个新 B 检查点分别使用各自原始运行时代码，SHA-256 均核验。两份验证集 SHA 一致，数据预处理没有根据本次成绩做修改。保留 audit 未读取。

## SwanLab

- [B-external-v15-v16-frozen-followup-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/5z9w84bt)
- [C-external-v15-v16-frozen-followup-20261120](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/3j79suz5)

每 step 是一个已冻结模型，顺序见配置 catalog，不是训练 epoch。全部总体和逐设备指标均上传。详细结果、checkpoint SHA 和冻结清单见同目录 results.json / frozen-models.json。
