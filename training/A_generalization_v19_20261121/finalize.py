"""Freeze completed v19 evidence before pursuing the user's 90% development goal."""
from experiment import *
import shutil

def main():
    report=read(OUT/'evaluation.json');checks=read(OUT/'verification.json');assert checks['frozen_runtime_matches']
    swan={k:read(OUT/'swanlab'/k/'verification.json') for k in ['diagnostics','continuation']};assert all(v['passed'] for v in swan.values())
    selected={role:next(v for v in report['candidates'] if v['seed']==42 and v['arm']==report[key]) for role,key in [('strict','selected_strict'),('tradeoff','selected_tradeoff')]}
    records=[read(p) for p in sorted((OUT/'jobs').glob('*/result.json'))]
    for r in records:
        assert len(r['trace'])==16 and r['steps_added']==64
        for row in r['trace']:assert set(row['update']['inherited_parameter_tensors_changed'])=={'w1','b1','w2','b2'}
    save(OUT/'completion.json',dict(completed_at=datetime.now(timezone.utc).isoformat(),version='v19',jobs=9,epochs=144,optimizer_steps=576,selection=selected,swanlab=swan,verification=checks,source_training_rows=445,temporal_development_rows=4244,sealed_test_read=False,platform_submitted=False,paid_calls=0,new_user_target='Continue optimization toward 90% Batch3-6 development accuracy; v19 does not reach target'))
    lines=['# A 时间泛化修复 v19','',
      '本轮已定位并修复甲苯纠错模块覆盖原后验概率的问题，完成源数据真实续训和隔离 SDK 测试。用户随后要求新时间验证集准确率达到 90%；当前最佳版本为 73.0443%，未达到该目标，后续实验另建记录，不改写本轮证据。','',
      '## 固定终点结果','', '|版本（固定 seed42）|旧 Batch2 Macro-F1|旧准确率|Batch3–6 Macro-F1|新准确率|','|---|---:|---:|---:|---:|']
    for name,m in [('原 v17',report['parent'])]+[(r['id'],r['metrics']) for r in report['candidates'] if r['seed']==42]:
        lines.append(f"|{name}|{m['old']['pooled']['macro_f1']:.8f}|{100*m['old']['pooled']['accuracy']:.4f}%|{m['new']['pooled']['macro_f1']:.8f}|{100*m['new']['pooled']['accuracy']:.4f}%|")
    lines+=['','保守版三个种子旧指标均不退步；提升较大的 balanced 版三个种子均提升新指标，但旧集多错 5 条，准确率降约 0.402 个百分点、Macro-F1 降约 0.01573。两份检查点分别保留，未替换平台版本。A 是分类任务，无 MAE；B/C 检查点摘要保持不变。','',
      '## 问题与修复','',
      '原甲苯专家在融合强度为 1 时，把已有甲苯概率直接替换为源数据二分类回归输出。在新批次的 467 个甲苯样本中，进入该头之前有 262 个预测正确，之后全部被压掉，最终甲苯召回率为 0。源数据上的二分类概率在时间漂移后不能可靠替代已有后验。','',
      '新模块对远离源样本支持区域的单个输入，改用有界、源先验校正的对数几率证据，并保留主网络及配对分支的后验信息。源支持阈值、先验和核中心只从 Batch1 获得；阈值比例、融合强度等由开发集选择。这是本项目的启发式概率融合，不是严格独立证据假设下的校准保证。','',
      '先以融合强度 0 加入模块，核对父函数、所有参数和 Adam 动量未变，再逐 epoch 提升强度。续训计算实际混合后验交叉熵的精确梯度；专家使用固定源特征映射下删除本条标签的证据，支持度使用源样本留一近邻。保留源输入上对父骨干的 KL 约束。每个 epoch 的四个继承骨干张量均发生真实变化。','',
      '三方案 × 三种子 × 固定 16 epoch；总计 144 epoch、576 次 Adam 更新。所有模型只训练 Batch1 的 445 条样本，无新增付费 Qwen 调用。主要收益来自融合修正；16 epoch 续训本身增益较小，不能把整个提升归功于增加训练轮数。未训练的修复消融与全部失败方案均保存在 evaluation.json 和诊断文件。','',
      '## 新批次分项（balanced seed42）','', '|批次|原 Macro-F1|新 Macro-F1|原准确率|新准确率|','|---|---:|---:|---:|---:|']
    for batch,m in selected['tradeoff']['metrics']['new']['by_batch'].items():
        old=report['parent']['new']['by_batch'][batch];lines.append(f"|{batch}|{old['macro_f1']:.6f}|{m['macro_f1']:.6f}|{old['accuracy']:.2%}|{m['accuracy']:.2%}|")
    lines+=['','Macro-F1 固定按六类计算，缺失类别的批次也保持同一口径。甲苯召回率从 0 提到 58.67%，但丙酮召回率仍仅 33.47%，Batch6 准确率仅 58.91%，是后续重点。','',
      '## 数据边界与验证','',
      'Batch2 与 Batch3–6 已反复用于模型选择，均属于开发集，以上不是平台隐藏成绩，也不是独立泛化证明。用户授权只作本地研究评测；赛事方对后续批次许可尚未获得明确说明。Batch7–10 的 7,977 条封存测试保持未读取、未评分。不能通过对开发标签拟合参数来宣称达到 90%。','',
      '3 项新增测试覆盖精确梯度、零影响迁移、非法元数据拒绝、单条/批量/重排一致性、真实更新及保存后续训位级一致。10 项现有相关回归测试通过。两份候选各验证 /model 内嵌路径与 /model 外宿主指定路径：真实 Linux/amd64 SDK 共 128 条逐条流式请求，容器无网络、根目录只读，另有 2 个非法路径拒绝测试。','',
      '## 同步与复现','']
    for k,v in swan.items():lines.append(f"- [{k}]({v['url']})：{v['points']} 个指标点回读核对通过。")
    lines+=['','诊断横轴是方案编号；续训横轴是九次实验拼接的实际 epoch，trial/index 与 trial/epoch 区分实验。新旧成绩明确分别命名 old_development / new_development。','',
      '源码：artifacts/contest-abc-generalization-v19。运行脚本：training/A_generalization_v19_20261121/experiment.py（freeze → train → evaluate）。已有输出不可覆盖；另做实验需新目录、新协议。复现数据路径和 SHA 在 training-protocol.json 中，原数据与新权重仅本地保存，GitHub 仅同步源码和聚合证据。','',
      '两份独立预测产物位于 output/A_generalization_v19_20261121/verified-artifacts/{strict,tradeoff}/candidate；不是已上传镜像，也没有提交平台。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'training/A_generalization_v19_20261121/README.md').write_text('# A 源数据续训与泛化修复 v19\n\n[结果、限制与验证](../../output/A_generalization_v19_20261121/README.md)。experiment.py 先 freeze，再 train，最后 evaluate。不可覆盖已有协议或产物；只训练 Batch1，Batch2 / Batch3–6 是开发集，Batch7–10 封存。\n\n新增训练模块的梯度、状态继承及恢复测试：`.venv/bin/python training/A_generalization_v19_20261121/test_experiment.py`。\n\n所有诊断脚本只用源数据拟合模型，输出各候选的新旧开发指标。SwanLab 上传全方案；未采用方案不删除。当前未达到用户追加的 90% 时间开发集准确率目标。\n')
    prefix='## A 时间泛化修复（2026-11-21，v19）\n\nBatch3–6 开发集准确率 **60.49% → 73.04%**，Macro-F1 **0.5311 → 0.7351**；旧 Batch2 准确率 **98.79% → 98.39%**。另保留旧指标不退步版（新 Macro-F1 0.5791 / 准确率 62.70%）。两份模型已通过真实续训、恢复与独立 SDK 测试，SwanLab 全量回读通过；未提交平台。用户追加目标为新开发集准确率 90%，**尚未达到**，继续另轮优化。Batch3–6 已用于选模，Batch7–10 封存。[完整记录](output/A_generalization_v19_20261121/README.md)。\n\n'
    p=ROOT/'README.md';old=p.read_text()
    if not old.startswith(prefix):p.write_text(prefix+old)
    p=ROOT/'artifacts/contest-current.json';state=read(p)
    state['A_generalization_research']=dict(version='v19',report='output/A_generalization_v19_20261121/README.md',strict_candidate=selected['strict']['checkpoint'],tradeoff_candidate=selected['tradeoff']['checkpoint'],production_promoted=False,platform_submitted=False,target_accuracy=.9,target_met=False)
    save(p,state)
    print('v19 evidence finalized; 90% target remains open')
if __name__=='__main__':main()
