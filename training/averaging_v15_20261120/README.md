# v15 / v16 真实续训复现

从仓库根目录使用现有 `.venv/bin/python`。父检查点路径和 SHA-256 在对应 output 下的 `protocol.json` 内；本次源码上传不包含新训练权重或原始数据。官方训练数据必须保持原来的物理设备分组。不要以外部验证或 audit 标签替代训练数据。

v15 的流程是 `train.py freeze`、`train.py B`、`train.py C`，所有固定终点完成后分别 `train.py evaluate-B`、`train.py evaluate-C`。B 的第二阶段为 `refine_b.py freeze/train/evaluate`；`diagnose_b.py` 仅做源设备留组诊断。现有目录已经冻结，脚本拒绝覆盖评估结果；复现时使用独立副本/新的 output 路径，保留本轮证据。

v16 流程位于 `training/trust_v16_20261120/train_b.py`，依次执行 `freeze`、`train`、`evaluate`；随后 `diagnose_b.py`。v16 保留 v15 作为不可变对照，未修改原研究运行时。新增 source_polynomial 分支必须明确由研究脚本初始化，默认平台训练路由尚未启用。

每个任务使用固定种子 42、43、44，选型时固定使用种子 42 的检查点，另要求三种子均值通过且至少 2/3 通过。B 与 C 都须降低 RMSE 且 MAE 不增加。B 残差方案在合格项中按训练设备误差离散度选型。旧开发集是已多次使用的调参集，所有改善只能按此口径报告。

SwanLab 同步使用各目录的 `sync_swanlab.py B|C prepare/upload/verify`；v16 只用 B。上传需要现有用户授权与本机登录，不要把密钥写入脚本。payload 冻结后不得修改再覆盖已有实验；所有失败试验和留组退步均保留。

单元测试从对应源码目录执行 unittest discover。`verify_isolated.py B|all` 使用离线 Linux/amd64 镜像、2 CPU / 4 GiB、禁网、只读与声明文件预测；该脚本不提交平台。C 平均权重另外验证了保存/恢复后继续训练的逐张量一致性。

完整结果和局限见 `output/continuation_averaging_v15_20261120/REPORT.md`。
