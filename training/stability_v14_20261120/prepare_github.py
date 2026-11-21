"""Stage this training iteration, without raw samples or research weights."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_stability_v14_20261120';STAGE=OUT/'repo-payload'
STAGE.mkdir(exist_ok=True)
def copy(relative):
 p=ROOT/relative;q=STAGE/relative;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
for path in ['artifacts/contest-abc-stability-v14','training/stability_v14_20261120']:
 for f in (ROOT/path).rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':copy(f.relative_to(ROOT))
copy('artifacts/contest-abc-stability-v14-source.zip')
for name in ['REPORT.md','completion.json','preregistration.json','frozen-endpoints.json','summary.json','source-manifest.json','training-integrity.json','new-method-tests.log','unit-tests.log','isolated-prediction/verification.json']:
 copy(Path('output/continuation_stability_v14_20261120')/name)
for f in (OUT/'jobs').glob('*/result.json'):copy(f.relative_to(ROOT))
for phase in ['source','full']:
 for name in ['payload.json','receipts.json','verification.json']:copy(Path('output/continuation_stability_v14_20261120')/(phase+'-sync')/'swanlab'/name)
delivery=STAGE/'stability-20261120-v14';delivery.mkdir(exist_ok=True)
(delivery/'README.md').write_text('''# v14：继续训练，守住父检查点

完成 **36 个固定实验、2,304 个 epoch、242,944 个优化器 step**，全程真实更新继承骨干并保留 Adam 状态。无新增付费模型调用，未提交比赛平台，外部验证与 audit 本轮未评分。

对照匹配原训练目标的续训与额外 L2-SP。L2-SP 三种子均值：A Macro-F1 0.971633 / accuracy 0.987138；B RMSE 187.2761 / MAE 146.1495；C RMSE 46.2806 / MAE 32.2014。各任务均未通过预先固定的保留条件，继续保留原检查点。B/C 的设备分组诊断显示明显遗忘，L2-SP 减轻但未消除退步，不将继续训练等同于继续提升。

[完整结果与 SwanLab 链接](../output/continuation_stability_v14_20261120/REPORT.md) · [方法、局限与复现](../training/stability_v14_20261120/) · [源码](../artifacts/contest-abc-stability-v14/) · [预注册](../output/continuation_stability_v14_20261120/preregistration.json) · [训练更新核验](../output/continuation_stability_v14_20261120/training-integrity.json)

56 项本地测试与六个候选的禁网只读 Linux SDK 独立预测通过。C 配对采样提速保持抽样、随机状态及完整一轮更新一致。新方法没有加入默认生产路由。

源训练集分组中的样本已被继承父模型见过；因此这只是增量稳定性诊断，不能冒充新独立测试。每个方案只在固定终点评估，所有全量模型固定后才读原开发验证集，未挑最佳单次种子。SwanLab 保留全部真实逐 epoch 曲线及负结果，并已逐点回读核验。
''')
manifest={str(p.relative_to(STAGE)):dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(STAGE.rglob('*')) if p.is_file()}
assert not any(Path(name).suffix in ('.npz','.jsonl','.csv') for name in manifest)
(delivery/'checksums.json').write_text(json.dumps(manifest,indent=2)+'\n')
(STAGE/'LATEST_RESEARCH.json').write_text(json.dumps(dict(version='stability-v14',source_path='artifacts/contest-abc-stability-v14',report_path='stability-20261120-v14',prior_research='research-20261120-v13',jobs=36,epochs=2304,all_tasks_retain_parent=True,promoted_to_production=False,platform_submitted=False,external_validation_scored=False,external_audit_scored=False),indent=2)+'\n')
print(json.dumps(dict(files=len(manifest)+2,bytes=sum(v['bytes'] for v in manifest.values()))))
