# A 源数据续训与泛化修复 v19

[结果、限制与验证](../../output/A_generalization_v19_20261121/README.md)。experiment.py 先 freeze，再 train，最后 evaluate。不可覆盖已有协议或产物；只训练 Batch1，Batch2 / Batch3–6 是开发集，Batch7–10 封存。

新增训练模块的梯度、状态继承及恢复测试：`.venv/bin/python training/A_generalization_v19_20261121/test_experiment.py`。

所有诊断脚本只用源数据拟合模型，输出各候选的新旧开发指标。SwanLab 上传全方案；未采用方案不删除。当前未达到用户追加的 90% 时间开发集准确率目标。
