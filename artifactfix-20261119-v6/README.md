# ptr candidate artifact fix v6 - SDK 1.0.4

平台运行记录给出的具体原因是 A/B 候选产物漏带 harness_c_v6.data 依赖。平台同时确认官方父检查点加载、真实训练、Adam/scaler 继承、迁移 delta 0.0 以及模型调用均正确。本次修复只改变公共输入模块与候选代码打包，不改变工业模型训练或预测数学实现。

## 修改

- 将官方 baseline 的 flatten 函数逐语义保留在独立 input_schema.py；每个候选都声明并携带它，不再跨任务导入 C 包。
- package_candidate 统一生成候选文件及声明。包含检查点、对应任务的推理依赖、共享入口、回复处理模块和字节未修改的官方 SDK 运行时代码。
- 产物真实文件集合必须与 checkpoint_paths + code_paths 完全一致，且不超过 SDK 64 文件限制。predict_argv 仍为 python3 /app/harness.py predict。
- A/B/C 均继续从 rnd.parent.path 提供的检查点加载，继承参数、Adam 与 scaler；模型构造器不参与本轮初始化；不会用本地研究权重替换平台父模型。
- 保留 v5 的截断/空正文防护和最多一次已完成回复重试。所有模型调用由宿主完成，镜像和产物不含密钥。

## 验证

本次核心检查是 test_candidate_artifacts.py：先在缺少完整镜像源码的隔离布局复现旧版 A/B ModuleNotFoundError、保留旧版 C 正常对照，再以官方父检查点实际续训所有声明路线，把仅有声明文件的产物挂入 Linux /app 和 /model，运行真实 predict_argv，逐条检查输出与训练进程一致。另验证 A/B/C 将首次训练产物作为下一轮父检查点继续更新并独立预测。

训练使用公开 train，验证只测量和选择。离线测试中为覆盖所有路线而保存的未达晋升门槛状态仅用于测试，不会上传平台或冒充正式候选。生产代码仍保留原有晋升门槛。

机器可读验收结果见 verification-candidate-artifacts.json。其余 SDK、回复防护及集成证据以各 verification 文件为准；不得将离线测试当作平台已通过。

## 身份与提交范围

Sampler: trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118

实验记录: https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/1dmbzq1t

本次仅修复、上传镜像并提交新版本；平台审核结论以实际回执为准。历史 A/B/C 研究模型与微调结果保持不变，仍见 https://github.com/resplendent-ct/ptr/releases/tag/latest-results-20261118-v4 。这些公开验证开发结果不等于本次平台成绩。共享新增 50 元预算不重置，不新增微调或充值。

构建: sh build-image.sh。输出 ptr-harness-artifactfix-abc-v6-sdk104.tar 是用于平台的未压缩 Docker 镜像归档。
