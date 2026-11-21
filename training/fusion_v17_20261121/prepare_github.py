"""Curated private-repository delivery: source and aggregate evidence only."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_fusion_v17_20261121';STAGE=OUT/'repo-payload';STAGE.mkdir(exist_ok=True)
def copy(p):
    dst=STAGE/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
for name in ['artifacts/contest-abc-fusion-v17','training/fusion_v17_20261121','training/additional_training_20261121']:
    for p in (ROOT/name).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':copy(p)
copy(ROOT/'artifacts/contest-abc-fusion-v17-source.zip')
for p in OUT.glob('*.json'):
    if p.name not in ['github-upload-receipt.json']:copy(p)
for name in ['REPORT.md','unit-tests.log']:copy(OUT/name)
for pat in ['jobs/*/result.json','isolated-prediction/verification.json','*-sync/swanlab/payload.json','*-sync/swanlab/receipts.json','*-sync/swanlab/verification.json']:
    for p in OUT.glob(pat):copy(p)
for name in ['output/additional_training_20261121/REPORT.md','output/additional_training_20261121/inspection.json','data/additional-training-20261121/download-manifest.json']:copy(ROOT/name)
for name in ['README.md','artifacts/contest-current.json']:copy(ROOT/name)
summary=json.loads((OUT/'completion.json').read_text());delivery=STAGE/'continuation-20261121-v17';delivery.mkdir(exist_ok=True)
(delivery/'README.md').write_text('''# A 优先续训 v17

A 原开发集 Macro-F1 0.971672 → 0.972373，准确率 98.7138% → 98.7942%；三个种子均改善，但仅多判对 1 条，不能宣称已解决过拟合。A 长程和类别均衡对照退步；C 锚定减轻退步但未超过原模型，因此保留原 C。B 未再训练。

完成 33 个续训实验、3,648 个真实 epoch（A 3,456 / C 192），保留全部负结果。68 项测试、3 个真实 Linux SDK 隔离预测、A/C 保存恢复继续训练一致性通过。三组 SwanLab 指标逐点回读已核验。

[完整报告与 SwanLab](../output/continuation_fusion_v17_20261121/REPORT.md) · [源码](../artifacts/contest-abc-fusion-v17/) · [复现脚本](../training/fusion_v17_20261121/) · [新增训练数据核查](../output/additional_training_20261121/REPORT.md)

3 个公开气体数据包已下载检查；当前都不能直接接入 A 的 128 维接口，本轮新增外部训练行数为 0。外部验证与 audit 本轮未读；未提交平台、未启用默认比赛路由、无新增付费模型调用。源码交付不包含原始数据、新训练权重或凭据。
''')
(STAGE/'LATEST_RESEARCH.json').write_text(json.dumps(dict(version='continuation-v17',source_paths=['artifacts/contest-abc-fusion-v17'],report_path='continuation-20261121-v17',prior_research='continuation-20261120-v15-v16',jobs=summary['jobs'],epochs=summary['epochs'],selection=summary['selection'],promoted_to_production=False,platform_submitted=False,external_scored=False,audit_scored=False),ensure_ascii=False,indent=2)+'\n')
files={str(p.relative_to(STAGE)):dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),git_blob=hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(STAGE.rglob('*')) if p.is_file() and p!=delivery/'checksums.json'}
assert not any(Path(n).suffix in ['.npz','.jsonl','.csv','.rar','.tar'] for n in files)
(delivery/'checksums.json').write_text(json.dumps(files,indent=2)+'\n')
print(json.dumps(dict(files=len(files)+1,bytes=sum(v['bytes'] for v in files.values()))))
