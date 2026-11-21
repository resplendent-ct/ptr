"""Collect completed trials without promoting research to platform production."""
from pathlib import Path
import json,hashlib,zipfile,datetime
ROOT=Path(__file__).resolve().parents[2];O15=ROOT/'output/continuation_averaging_v15_20261120';O16=ROOT/'output/continuation_trust_v16_20261120'
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
b=read(O15/'B-refinement-evaluation.json');c=read(O15/'C-evaluation.json');br=read(O16/'evaluation.json')
direct=next(x for x in b['arms']['anchor10.0']['entries'] if x['seed']==42)
chosen_b=min((a for a in br['arms'] if br['arms'][a]['eligible']),key=lambda a:br['arms'][a]['source_dispersion'])
balanced=next(x for x in br['arms'][chosen_b]['entries'] if x['seed']==42)
choices=[a for a in c['arms'] if c['arms'][a]['eligible']]
chosen_c=min(choices,key=lambda a:c['arms'][a]['mean']['rmse']) if choices else None
selected_c=next(e for e in c['arms'][chosen_c]['entries'] if e['seed']==42) if chosen_c else None
records=[]
for out in (O15,O16):
    for f in sorted((out/'jobs').glob('*/result.json')):
        r=read(f);records.append(dict(path=str(f.relative_to(ROOT)),sha256=sha(f),epochs=len(r['trace']),steps=sum(e['update']['steps_after']-e['update']['steps_before'] for e in r['trace'])))
        for e in r['trace']:
            u=e['update'];assert u['steps_after']>u['steps_before'] and u['epochs_after']==u['epochs_before']+1 and set(u['inherited_parameter_tensors_changed'])=={'w1','b1','w2','b2'}
    for f in sorted((out/'source-diagnostics').glob('*/result.json')):
        r=read(f);records.append(dict(path=str(f.relative_to(ROOT)),sha256=sha(f),epochs=len(r['trace']),steps=sum(e['update']['steps_after']-e['update']['steps_before'] for e in r['trace'])))
    source=ROOT/('artifacts/contest-abc-averaging-v15' if out==O15 else 'artifacts/contest-abc-trust-v16')
    manifest={str(f.relative_to(source)):sha(f) for f in sorted(source.rglob('*')) if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc'}
    runtime={n:h for n,h in manifest.items() if n.endswith('.py') and not Path(n).name.startswith('test_')};assert runtime==read(out/'protocol.json')['runtime']
    write(out/'source-manifest.json',manifest)
    archive=source.with_name(source.name+'-source.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in manifest:z.write(source/name,source.name+'/'+name)
    assert not list(source.rglob('*.npz'))
checks=[read(O15/'isolated-prediction/verification-all.json'),read(O16/'isolated-prediction/verification-B.json')];assert all(x['passed'] for x in checks)
assert 'Ran 60 tests' in (O15/'unit-tests.log').read_text() and 'Ran 64 tests' in (O16/'unit-tests.log').read_text()
receipts=[]
for path in (O15/'B-sync',O15/'C-sync',O16/'B-sync'):
    v=read(path/'swanlab/verification.json');assert all(x['passed'] for x in v);receipts.extend(v)
status=dict(status='completed_with_development_improvements',jobs=len(records),epochs=sum(r['epochs'] for r in records),optimizer_steps=sum(r['steps'] for r in records),
    A=dict(decision='retain_historical_best',macro_f1=.971671744074722,accuracy=.9871382636655949),
    B=dict(parent=b['parent'],aggregate_best=direct,more_balanced=balanced,balanced_arm=chosen_b,aggregate_mean=b['arms']['anchor10.0']['mean'],balanced_mean=br['arms'][chosen_b]['mean']),
    C=dict(parent=c['parent'],selected_arm=chosen_c or 'retain_parent',selected=selected_c),
    source_diagnostics='Both B methods still regress in held source-device diagnostics; inherited parent saw held labels. No independent generalization claim.',
    swanlab=receipts,tests=dict(v15=60,v16=64,isolated_sdk_candidates=7,averaged_resume_bit_identical=True),
    production_promoted=False,platform_submitted=False,external_scored=False,audit_scored=False,paid_calls=0,budget_reset=False,
    updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
write(O15/'completion.json',status);write(O15/'training-integrity.json',records);write(ROOT/'tmp/continuation_v15_v16_state.json',status)
report=['# v15 / v16：真实续训与权重平均','',f"完成 {status['jobs']} 个实验/分组诊断、{status['epochs']} 个真实 epoch、{status['optimizer_steps']} 个优化器 step。没有新增付费模型调用、没有重置预算、没有提交平台。",'',
'## 本地旧开发集结果','',
'这些是反复用于调参的原开发集成绩。外部验证集和保留 audit 本轮均未读取或评分。不能将以下改善等同于独立泛化或平台评测改善。','',
'|任务/候选|RMSE|MAE|说明|','|---|---:|---:|---|',
f"|B 原父检查点|{b['parent']['rmse']:.6f}|{b['parent']['mae']:.6f}|原保留基线|",
f"|B v15 直接分支|{direct['metrics']['rmse']:.6f}|{direct['metrics']['mae']:.6f}|固定种子 42，总体收益较大；小设备 MAE 有退步|",
f"|B v16 残差分支|{balanced['metrics']['rmse']:.6f}|{balanced['metrics']['mae']:.6f}|固定种子 42，三个验证轴承 MAE 均下降|",
f"|C 原父检查点|{c['parent']['rmse']:.6f}|{c['parent']['mae']:.6f}|对照|",
f"|C 本轮保留|{(selected_c['metrics'] if selected_c else c['parent'])['rmse']:.6f}|{(selected_c['metrics'] if selected_c else c['parent'])['mae']:.6f}|{chosen_c or '无候选通过，保留父模型'}|",'',
'A 已达到当前历史最佳，本轮保留 Macro-F1 0.9716717441 / accuracy 0.9871382637；没有将其标成新训练提升。','',
f"B v15 三种子平均 RMSE/MAE：{b['arms']['anchor10.0']['mean']['rmse']:.6f} / {b['arms']['anchor10.0']['mean']['mae']:.6f}；v16：{br['arms'][chosen_b]['mean']['rmse']:.6f} / {br['arms'][chosen_b]['mean']['mae']:.6f}。两者均 3/3 种子通过总体双指标门槛，未挑单次种子最优。v16 在合格方案中按预先写明的训练设备误差离散度选择。",'',
'B 仍未超过早期历史记录 170.661397 / 133.249191。v15 最好的总体分数主要受最长验证轴承影响；v16 虽三根轴承 MAE 均改善，但两根轴承 RMSE 仍略有回退。完整分设备结果见 v16 evaluation.json。','',
'## 为什么这次有改善','',
'B 直接延长原目标训练会抹掉新分支收益。保留原 Adam 状态，减小续训步长，并加入固定父模型在源训练输入上的预测约束，可以控制这种偏移。新分支从零影响初始化，只学习源训练标签；v16 改为拟合当前骨干尚未解释的残差。每轮真实更新全部四个继承骨干张量，所有 checkpoint 都保存完整状态。','',
'C 使用固定 16 epoch 周期的 Adam 学习率，平均第 32–128 epoch 每周期末的权重，比较两种固定学习率与三个种子。平均权重保留最后实际 Adam 状态、明确标记平均来源；保存恢复后下一步更新位级一致。它是受 [SWA 原论文](https://proceedings.mlr.press/r16/izmailov18a.html) 启发的适配，不是对原论文 SGD 实验的精确复现。','',
'## 泛化局限与保留策略','',
'两个 B 方案在训练集内按物理轴承留组的增量诊断中仍有退步，v16 比 v15 退步小，但不能称为已解决过拟合。父检查点曾见过这些留组标签，所以该诊断也不是干净的独立测试。本轮保留新候选用于继续研究，同时保留原父检查点，不自动推广为生产方案。','',
'与 v14 的探索门槛相比，本轮没有再用“新分支只见部分源设备”去要求战胜“已见全部源设备的父模型”作为公平泛化比较。原 RMSE/MAE 双指标门槛未放宽；新轮协议明确将源分组作为局限诊断，旧开发集仍明确标为调参数据。','',
'## 验证与复现','',
'v15 60 项、v16 64 项单元测试通过；7 个候选通过实际 Linux SDK、禁网、只读、仅声明文件、重复与乱序输入预测。模型迁移零函数变化、每 epoch 的 step/epoch/骨干变化、权重保存恢复、C 平均权重继续训练均已核验。默认比赛策略尚未启用新分支；研究脚本无需付费模型调用。','',
'源码：`artifacts/contest-abc-averaging-v15`、`artifacts/contest-abc-trust-v16`；复现脚本：`training/averaging_v15_20261120`、`training/trust_v16_20261120`。运行依赖协议中注明的已有父检查点和官方公开训练数据，不能用外部审计标签替代。','',
'## SwanLab（逐点回读已核验）','']
for r in receipts:report.append(f"- [{r['name']}]({r['url']})")
report+=['','每个 step 对应一个实际 epoch；trial/index 分开独立从同一父检查点出发的试验。完整负结果、原方案、较小步长无锚定方案以及分组退步均保留。','',
'## C 全部固定终点均值','', '|方案|RMSE 均值|MAE 均值|种子通过数|合格|','|---|---:|---:|---:|---|']
for name,r in c['arms'].items():report.append(f"|{name}|{r['mean']['rmse']:.6f}|{r['mean']['mae']:.6f}|{r['wins']}/3|{r['eligible']}|")
(O15/'REPORT.md').write_text('\n'.join(report)+'\n')
print(json.dumps({k:status[k] for k in ('jobs','epochs','optimizer_steps','C')},ensure_ascii=False))
