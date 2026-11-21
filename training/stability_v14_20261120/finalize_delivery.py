"""Record tested research outcome without changing the production recommendation."""
from pathlib import Path
import json,hashlib,zipfile,datetime
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_stability_v14_20261120';P=ROOT/'artifacts/contest-abc-stability-v14'
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=read(OUT/'summary.json');reg=read(OUT/'preregistration.json');isolated=read(OUT/'isolated-prediction/verification.json');assert isolated['passed']
assert 'Ran 56 tests' in (OUT/'unit-tests.log').read_text() and '\nOK' in (OUT/'unit-tests.log').read_text()
verifications={phase:read(OUT/(phase+'-sync')/'swanlab/verification.json') for phase in ['source','full']}
assert all(all(x['passed'] for x in rows) for rows in verifications.values())
report=['# v14 续训结果（2026-11-20）','',f"完成 {s['completed_jobs']} 个固定实验、{s['epochs']} 个真实 epoch；新增付费调用与平台提交均为 0。外部验证和保留审计集本轮均未评分。",'',
 '本轮保留源父模型原有配对/辅助任务等训练项，对照额外 L2-SP。所有方案提前固定；模型与优化器均继承，没有重置训练。分组对照中的样本已被父模型见过，所以它检验续训遗忘，不能解释成全新独立验证。','',
 '|任务 / 方案|原开发集主指标均值|次指标均值|源分组门槛|最终决定|','|---|---:|---:|---|---|']
for key,v in s['tasks'].items():
 primary,secondary=('macro_f1','accuracy') if key=='A' else ('rmse','mae')
 for arm,record in v['arms'].items():
  m=record['development_mean'];report.append(f"|{key} / {arm}|{m[primary]:.6f}|{m[secondary]:.6f}|{'通过' if record['source_eligible'] else '未通过'}|{v['selected_arm']}|")
report+=['','均值来自 3 个预先固定的随机种子，不挑单次最优。完整各设备、各种子、标准差及父模型比较见 `summary.json`。没有通过预设条件的候选不替换原检查点，也不据此宣称泛化或历史最佳。','',
 '## 实现与测试','',
 'L2-SP 固定父骨干参考值并校验摘要；保存恢复保留同一参考、Adam 和续训计数。C 配对采样向量化经随机数状态、抽样和完整 epoch 数值一致性测试确认。56 项本地测试通过，6 个冻结候选在禁网、只读 Linux SDK 独立预测中通过。默认生产路由未启用新方法。','',
 '[L2-SP 原论文（ICML 2018）](https://proceedings.mlr.press/v80/li18a.html)。本实现是在匹配的原训练目标上添加骨干参考惩罚，已有正则项保持，是受论文启发的适配实验。','',
 '## SwanLab','']
for phase in ['source','full']:
 for name,r in read(OUT/(phase+'-sync')/'swanlab/receipts.json').items():report.append(f"- [{name}]({r['url']})")
report+=['','以上曲线均已逐点回读核验。每 step 是一个真实训练 epoch，`trial/index` 区分从同一父检查点出发的独立试验，终点才加入评估指标。','',
 '原始外部数据与审计标签未加入本交付。研究候选仅保存在本地 output；提交镜像不包含训练得到的研究权重。后续若尝试新方法，应继续使用训练内诊断预注册，而非围绕已知外部成绩选择参数。']
(OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
(P/'README.md').write_text('# ABC 稳定续训研究 v14\n\n本地研究快照，未提交比赛平台；L2-SP 未加入默认生产路由。\n\n完成 36 个固定实验、2,304 个真实 epoch，比较匹配原目标的续训与额外固定父参数 L2-SP。所有优化器状态和骨干参数继承；外部验证及 audit 本轮均未评分。完整结果见仓库 output/continuation_stability_v14_20261120/REPORT.md，方法与复现步骤见 training/stability_v14_20261120/。\n\n56 项单元测试及六个研究终点的 Linux SDK 独立预测通过。测试宿主为模拟，工业模型训练真实执行。研究最优分数不等于平台或独立泛化成绩。构建脚本只构建/导出本地镜像，不提交平台。\n')
manifest={str(p.relative_to(P)):sha(p) for p in sorted(P.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'};assert not list(P.rglob('*.npz'))
archive=ROOT/'artifacts/contest-abc-stability-v14-source.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for name in manifest:z.write(P/name,'contest-abc-stability-v14/'+name)
write(OUT/'source-manifest.json',manifest)
completion=dict(status='training_completed_and_verified',jobs=s['completed_jobs'],epochs=s['epochs'],source_archive=str(archive.relative_to(ROOT)),source_sha256=sha(archive),unit_tests=56,isolated_prediction=isolated,swanlab_verified_runs=sum(map(len,verifications.values())),decisions={k:dict(selected=v['selected_arm'],metrics=v['selected_metrics'],checkpoint_sha256=v['selected_sha256']) for k,v in s['tasks'].items()},external_validation_scored=False,audit_scored=False,platform_submitted=False,paid_calls=0,budget_reset=False,report='output/continuation_stability_v14_20261120/REPORT.md',updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
write(OUT/'completion.json',completion);write(ROOT/'tmp/continuation_stability_v14_state.json',completion)
print(json.dumps({k:v for k,v in completion.items() if k!='isolated_prediction'},ensure_ascii=False))
