# v17 可复现续训

从已保存父检查点继续，A 为主、C 为辅。不会调用付费模型接口、读取外部 audit 或提交平台。

先执行 `train.py freeze`，再运行 `train.py A` / `train.py C`，全部固定终点完成后分别运行 `train.py evaluate-A` / `train.py evaluate-C`。第二阶段在看到第一阶段结果后制定，执行 `refine_a.py freeze` / `train` / `evaluate`。已存在协议或评估文件拒绝覆盖，避免事后改写。

`verify_continuation.py` 检查融合输出与预测一致、保存恢复后的下一 epoch 参数和 Adam 完全一致。`select.py` 执行双指标和多种子门槛；`verify_isolated.py` 使用本地 Docker 镜像验证真实 SDK 的声明文件、只读、禁网、重复/乱序预测。`sync_swanlab.py` 对 A、C、A-long 分别 prepare / upload / verify。

本轮未用新下载数据训练。开发集已多次用于选择，不能称独立泛化。数据下载与兼容性核查见相邻 `additional_training_20261121`，不要将其中原始数组强制补齐为当前 A 的 128 个特征。
