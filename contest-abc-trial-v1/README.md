# ptr Harness：A/B/C 平台试运行准备包

状态：源码及离线验证已准备；**未构建 Linux 容器、未上传镜像、未创建平台版本、未提交试运行或正式评测**。

## 平台接口

- 官方 `contest_harness==1.0.2`，协议 `contest.harness.workspace.v2`。
- `/app/harness.py` 保留官方模板；`contest_submission.py` 提供 `train` / `predict`。
- 基础模型 `Qwen/Qwen3.8-27B` 已在平台白名单核对。
- 模型请求只通过 `rnd.model()`，凭据由平台持有；包内不含 API Key、密码、训练数据或历史权重。
- 每轮读取宿主历史、调用一次模型、选择有限训练路线、真实续训及验证，最后引用本轮真实回执完成轮次。
- 续训从 `/previous` 的哈希校验检查点开始。保留既有参数、Adam 和标准化状态，扩容时保持初始预测函数。
- 工作文件写入 `/workspace`；跨轮状态经 SDK 保存；推理从 `/model` 读取并逐行刷新。
- 每个数据集最多 10 轮，每轮候选训练最多 64 epochs、600 秒，服从更低的宿主剩余时间。

## 训练路线与限制

|任务|已适配路线|当前限制|
|---|---|---|
|A|输入 dropout、类别加权、隐藏层保函数扩容至 64、低学习率续训|尚未把历史 pair adapter 迁移到阶段变化的公共投影接口|
|B|signed-log / physics 特征、晚期高估惩罚、低学习率续训|投影没有可信轴承分组，关闭分组配对和依赖分组的辅助目标|
|C|训练集拟合工况特征、扩容至 128、晚期惩罚、低学习率续训|不从匿名行 ID 推断发动机分组；关闭配对与 MixUp|

`route_knowledge.json` 给 Qwen 提供此前路线与本地最佳成绩摘要，明确标注它们不是平台成绩。本包是比赛接口试运行适配版，不能保证重现此前本地最佳结果，也未宣称完整迁移了所有历史方法。

选取候选必须满足主指标改善且辅助指标不退步：A 检查 Macro-F1 / Accuracy，B、C 检查 RMSE / MAE。仅本地验证通过时上传候选，再依据宿主实际指标复核；宿主指标缺失或含糊则保留父模型。

## 已完成验证

- 官方 SDK 15 项离线协议测试通过。
- A、B、C 各 3 轮真实公开数据训练，通过官方 SDK 序列化与回执校验逻辑；模型和宿主由明确标注的离线测试替身提供，**不是平台实际模型调用或平台试运行成绩**。
- 参数 / Adam 继承、迁移前后预测一致、候选重载复测、历史及状态继承、两条输入在不等待 EOF 时分别输出均通过。
- C 从初始模型直接选择 clean / late 两条路线的执行检查通过。
- 当前宿主为 macOS，尚未完成 Linux/amd64 容器内部执行验证。

完整结果：`verification.json`。运行测试需要显式提供含三个官方 CPU 包的目录：

```sh
python3 test_trial_offline.py /path/to/official-packages
```

## 构建与导出

需要已运行的 Docker 引擎。进入本目录执行：

```sh
sh build-image.sh
```

脚本会构建 Linux/amd64 镜像、在只读无网络容器中运行 describe、检查架构，并执行 `docker save` 生成上一级目录的 `ptr-harness-trial-abc-v1.tar`。不要将本源码 ZIP 作为镜像上传。

## 平台操作

1. 上传导出的未压缩 tar，等待镜像就绪。
2. 新建版本，选基础模型 `Qwen/Qwen3.8-27B`。
3. 填写可访问的源码仓库 HTTPS 链接、平台密钥栏和作品文档；此前记录位于 https://swanlab.cn/@ptr/industrial-cpu-continuation 。这仅为 CPU / Harness 实验记录，不是大模型微调记录。
4. 保存版本后仅选择“试运行”。**不要选择正式评测。**

当前仍待准备：Docker 构建环境、可访问的源码仓库链接。此包没有公开发布到 GitHub。

来源：官方赛事 CPU 基线和 SDK，以及 ptr 项目已有 A/B/C 续训实现。本包未修改官方 SDK。
