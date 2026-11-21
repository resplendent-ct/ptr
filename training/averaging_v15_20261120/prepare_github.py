"""Curated source/evidence upload: excludes weights, raw data, logs with auth."""
from pathlib import Path
import json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_averaging_v15_20261120';STAGE=OUT/'repo-payload'
STAGE.mkdir(exist_ok=True)
def copy(p):
    dst=STAGE/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
for folder in ['artifacts/contest-abc-averaging-v15','artifacts/contest-abc-trust-v16','training/averaging_v15_20261120','training/trust_v16_20261120']:
    for p in (ROOT/folder).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':copy(p)
for name in ['contest-abc-averaging-v15','contest-abc-trust-v16']:copy(ROOT/'artifacts'/(name+'-source.zip'))
for folder in ['output/continuation_averaging_v15_20261120','output/continuation_trust_v16_20261120']:
    out=ROOT/folder
    for p in out.glob('*.json'):copy(p)
    for name in ['REPORT.md','unit-tests.log']:
        if (out/name).exists():copy(out/name)
    for pat in ['jobs/*/result.json','source-diagnostics/*/result.json','isolated-prediction/verification-*.json','*-sync/swanlab/payload.json','*-sync/swanlab/receipts.json','*-sync/swanlab/verification.json']:
        for p in out.glob(pat):copy(p)
delivery=STAGE/'continuation-20261120-v15-v16';delivery.mkdir(exist_ok=True)
summary=json.loads((OUT/'completion.json').read_text())
(delivery/'README.md').write_text('''# v15/v16 本地真实续训

B 取得新的本地旧开发集改进。直接分支固定种子 RMSE/MAE 为 172.582808 / 136.706307；残差分支为 175.869754 / 138.156235，后三根验证轴承的 MAE 均有下降。两个方案总体双指标均通过三个种子复验，但尚未达到更早的历史最好成绩；源设备留组诊断仍有退步，不能宣称独立泛化提升。

[完整报告、C 结果与 SwanLab](../output/continuation_averaging_v15_20261120/REPORT.md) · [全部结果与核验摘要](../output/continuation_averaging_v15_20261120/completion.json) · [v15 源码](../artifacts/contest-abc-averaging-v15/) · [v16 源码](../artifacts/contest-abc-trust-v16/)

共 30 个训练实验/分组诊断、1,440 个实际 epoch。A 保留历史最佳。所有新增运行保留继承骨干和 Adam，未新增付费模型调用、未重置预算、未提交平台。本轮外部验证与保留审计集均未评分。新方法是研究候选，未自动启用为默认平台策略。

v15 60 项、v16 64 项测试通过，7 个候选通过禁网只读 Linux SDK 独立预测。SwanLab 逐 epoch 数据已逐点回读核验。原始数据和新训练权重没有加入本次源码上传，所需本地父检查点路径和 SHA 在训练协议中明确记录。
'''.replace('后三根','后者三根'))
(STAGE/'LATEST_RESEARCH.json').write_text(json.dumps(dict(version='continuation-v15-v16',source_paths=['artifacts/contest-abc-averaging-v15','artifacts/contest-abc-trust-v16'],report_path='continuation-20261120-v15-v16',prior_research='stability-20261120-v14',jobs=summary['jobs'],epochs=summary['epochs'],B=summary['B'],C=summary['C'],promoted_to_production=False,platform_submitted=False,external_scored=False,audit_scored=False),ensure_ascii=False,indent=2)+'\n')
files={str(p.relative_to(STAGE)):dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),git_blob=hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(STAGE.rglob('*')) if p.is_file() and p!=delivery/'checksums.json'}
assert not any(Path(n).suffix in ('.npz','.jsonl','.csv','.ubj','.joblib') for n in files)
(delivery/'checksums.json').write_text(json.dumps(files,indent=2)+'\n')
print(json.dumps(dict(files=len(files)+1,bytes=sum(v['bytes'] for v in files.values()))))
