"""Summarize actual results; never promote a research candidate to the platform."""
from train import *
import zipfile
def main():
    selected=read(OUT/'selection.json');records=[]
    for f in sorted((OUT/'jobs').glob('*/result.json')):
        r=read(f)
        for e in r['trace']:
            u=e['update'];assert u['steps_after']>u['steps_before'] and u['epochs_after']==u['epochs_before']+1
            assert set(u['inherited_parameter_tensors_changed'])=={'w1','b1','w2','b2'}
        records.append(dict(id=r['id'],task=r['task'],epochs=len(r['trace']),steps=r['steps_added'],evidence_sha256=sha(f)))
    assert runtime()==read(OUT/'protocol.json')['runtime'];assert read(OUT/'continuation-verification.json')['passed'];assert read(OUT/'isolated-prediction/verification.json')['passed'];assert 'Ran 68 tests' in (OUT/'unit-tests.log').read_text()
    receipts=[]
    for stage in ('A','C','A-long'):
        v=read(OUT/(stage+'-sync/swanlab/verification.json'));assert all(r['passed'] for r in v);receipts.extend(v)
    manifest={str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    write(OUT/'source-manifest.json',manifest)
    with zipfile.ZipFile(PKG.with_name(PKG.name+'-source.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for n in manifest:z.write(PKG/n,PKG.name+'/'+n)
    summary=dict(version='v17',completed_at=datetime.now(timezone.utc).isoformat(),jobs=len(records),epochs=sum(r['epochs'] for r in records),optimizer_steps=sum(r['steps'] for r in records),task_epochs={k:sum(r['epochs'] for r in records if r['task']==k) for k in 'AC'},selection=selected,swanlab=receipts,tests=dict(unit_tests=68,isolated_sdk_candidates=3,save_resume_bit_identical=['A','C']),added_external_training_rows=0,external_validation_scored=False,audit_scored=False,platform_submitted=False,production_promoted=False,paid_calls=0,budget_reset=False)
    write(OUT/'completion.json',summary);write(OUT/'training-integrity.json',records);write(ROOT/'tmp/continuation_v17_state.json',summary)
    a=selected['A'];c=selected['C'];paired=read(OUT/'A-paired-development-diagnostic.json')
    report=['# v17：A 优先训练、C 小规模优化','',f"完成 {summary['jobs']} 个实际续训实验，A {summary['task_epochs']['A']} 个 epoch、C {summary['task_epochs']['C']} 个 epoch，共 {summary['optimizer_steps']} 次真实优化器更新。保留所有失败结果。未提交平台、未新增付费模型调用、未重置原预算。",'',
    '## 本地原开发集结果','',
    '|任务|原保留成绩|本轮保留成绩|结论|','|---|---|---|---|',
    f"|A Macro-F1|{a['parent']['macro_f1']:.8f}|{a['entry']['metrics']['macro_f1']:.8f}|三个种子均改善|",
    f"|A 准确率|{100*a['parent']['accuracy']:.4f}%|{100*a['entry']['metrics']['accuracy']:.4f}%|三个种子均改善|",
    f"|C RMSE / MAE|{c['metrics']['rmse']:.6f} / {c['metrics']['mae']:.6f}|相同|新候选未通过，保留父模型|",'',
    f"A 原开发集 {paired['rows']} 条，错误数 {paired['parent_errors']} → {paired['candidate_errors']}；修正 {paired['fixed']} 条原错误，没有把原正确样本改错。改善很小，不能据此声称已解决过拟合。三个种子预测成绩相同说明这次优化可复现，不构成新的独立样本。剩余错误主要是乙醇/乙烯互相混淆。",'',
    'B 没有新训练，仍保留前轮候选。C 当前保留 checkpoint 的外部 PHM08 历史结果仍为 RMSE 110.109070 / MAE 85.232315，本轮未重测，也未据此外部标签调参。','',
    '## 方法与对照','',
    'A 原训练损失只作用于主网络，但预测会继续经过配对证据、形状专家和甲苯专家。v17 对实际融合输出计算源训练交叉熵，并反传到继承主网络；配对度量与专家也继续真实更新。为避免源样本引用自身标签，配对证据排除完全相同输入，专家证据采用固定源特征映射下删除本条标签的岭回归预测。此处特征归一化及核中心仍来自源训练输入，不是独立验证。','',
    '第一阶段事先固定 64 epoch、两个学习率、普通续训/融合训练/融合加父预测约束，三个种子，共 18 个 A 实验。普通续训不改善；小步长融合改善一条开发集决策；较大步长无约束的融合退步。第二阶段根据该结果另立协议，测试固定 256 epoch 和仅基于训练频率的类别均衡，共 9 个实验，全部未通过保留门槛。没有逐 epoch 在验证集选最优。','',
    '父模型预测约束借鉴 [Learning without Forgetting](https://arxiv.org/abs/1606.09282) 的保留能力思路；A 使用源输入上的 KL 约束，C 使用源输入上的回归预测平方误差，是本项目适配，不是原论文实验复现。C 比较小学习率下有/无父预测约束，三种子各 32 epoch，共 6 个实验。约束减小退步，但未得到双指标改善。','',
    '## 保留条件与局限','',
    'A 必须 Macro-F1 提高且准确率不下降；C 必须 RMSE 至少降低 0.001 且 MAE 不上升。固定种子 42、三个种子均值和至少 2/3 种子均需通过。未挑选分数最高的随机种子。几个合格 A 方案分数完全一致，事后按骨干参数偏移最小选取；这一同分规则并非预注册。最终保留 fusion-anchor-lr2e-05 的种子 42，64 epoch。','',
    '原开发集已经反复用于方法选择，属于调参数据。这一轮未读外部验证或 audit，新增下载的数据也未参与本轮训练。没有证明新的独立泛化改善，尚未将研究方法接入默认平台训练路由。','',
    '## 新训练数据','',
    '3 个公开气体数据包已下载检查，UCI 1081 和 UCI 308 已整理成原生数组；分别有 45 和 30 条与 A 部分类别重合的纯气体样本。但传感器/特征语义不兼容 A 的 128 维输入，目前新增训练行数仍为 0。Zenodo 候选还缺标签语义和许可确认。详见 [数据核查报告](../additional_training_20261121/REPORT.md)。','',
    '## 核验与复现','',
    '68 项单元测试通过，包括融合梯度数值差分、删除标签的预测与逐条重拟合一致、C 锚定梯度。A 融合前向与部署 predict 数值一致；A/C 保存恢复后下一 epoch 的全部参数、Adam 状态和预测完全一致。每个真实 epoch 的步数、轮次和四个继承骨干张量变化均验证。','',
    '3 个检查点通过真实 Linux/amd64 SDK：只读、禁网、隐藏完整应用目录、只挂载声明文件、重复及乱序输入。新增参数规模未扩张；没有训练替代模型、重置 Adam 或把验证标签用于梯度。','',
    '`training/fusion_v17_20261121` 包含固定协议、训练、评估、保留、核验和同步脚本；`artifacts/contest-abc-fusion-v17` 是运行源码。新权重保存在本地，父/子 SHA 记录于 protocol.json 和 selection.json；源码上传不包含原始数据或新权重。','',
    '## SwanLab（逐点回读核验）','']
    for r in receipts:report.append(f"- [{r['name']}]({r['url']})：{r['verified_series']} 条指标序列、{r['verified_points']} 个数值点。")
    report+=['','每个训练 step 对应一个真实 epoch，trial/index 和 trial/epoch 区分从同一父模型出发的独立实验。终点开发集成绩仅在最后一个 epoch 记录，不能把整条曲线当作单次连续训练。','',
    '## 全部固定终点均值','', '|阶段/方案|主指标均值|辅助指标均值|通过种子数|合格|','|---|---:|---:|---:|---|']
    for stage,file,key in [('A 首轮','A-evaluation.json','A'),('A 长程','A-refinement-evaluation.json','A'),('C','C-evaluation.json','C')]:
        for name,r in read(OUT/file)['arms'].items():
            main,aux=('macro_f1','accuracy') if key=='A' else ('rmse','mae');report.append(f"|{stage} / {name}|{r['mean'][main]:.8f}|{r['mean'][aux]:.8f}|{r['wins']}/3|{r['eligible']}|")
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({k:summary[k] for k in ('jobs','epochs','optimizer_steps','task_epochs')}))
if __name__=='__main__':main()
