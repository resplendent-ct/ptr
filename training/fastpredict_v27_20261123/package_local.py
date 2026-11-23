"""Package verified v27 files locally; performs no remote operation."""
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/fastpredict_v27_20261123'
SOURCE=ROOT/'artifacts/contest-abc-fastpredict-v27'
IMAGE=ROOT/'artifacts/ptr-harness-fastpredict-v27-sdk104.tar'
ZIP=ROOT/'artifacts/ptr-harness-fastpredict-v27-sdk104-source.zip'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


checks=json.loads((OUT/'linux-verification.json').read_text())
continuation=json.loads((OUT/'continuation-equivalence.json').read_text())
assert checks['passed'] and continuation['passed']
source_hashes=json.loads((OUT/'image-source-hashes.json').read_text())
assert all(sha(SOURCE/name)==expected for name,expected in source_hashes.items())
with tarfile.open(IMAGE) as archive:
    index=json.load(archive.extractfile('index.json'))
    root_digest=index['manifests'][0]['digest']
    assert root_digest==checks['after_id']
    verified_blobs=0
    for entry in archive.getmembers():
        if entry.isfile() and entry.name.startswith('blobs/sha256/'):
            digest=hashlib.sha256()
            with archive.extractfile(entry) as handle:
                for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
            assert digest.hexdigest()==entry.name.rsplit('/',1)[-1],entry.name
            verified_blobs+=1
    manifest=json.load(archive.extractfile('manifest.json'))
    assert len(manifest)==1 and manifest[0]['RepoTags']==['ptr-harness:fastpredict-v27-sdk104']
    config=json.load(archive.extractfile(manifest[0]['Config']))
    assert config['architecture']=='amd64' and config['os']=='linux'

rows=[];cli=[]
for key,v in checks['comparison'].items():
    rows.append(f"| {key} | {v['old']['seconds_per_row']*1000:.3f} | {v['new']['seconds_per_row']*1000:.3f} | {v['speedup']:.1f} 倍 |")
    c=checks['cli'][key]
    cli.append(f"| {key} | {c['after_full']['rows']:,} | {c['after_full']['wall_seconds']:.2f} 秒 | {c['before_probe']['warm_seconds_per_row']*1000:.3f} | {c['after_full']['warm_seconds_per_row']*1000:.3f} |")
report='''# v27 A/C 逐条预测性能修复验证

日期：2026-11-23。状态：完成本地修复、验证及打包；未上传、未提交、未启动新的平台试运行。

## 修复

C 的补偿模型原先对每条样本重复转换约 5.4 万个树节点，并逐棵执行 700 棵树的小数组循环。v27 缓存固定结构，单条请求同时遍历各棵树；大批量回归计算保留原累加顺序。A 同样缓存固定核参考点、矩阵和树结构，并跳过不可能改变当前类别的条件分支。B 因使用同一树组件也获得加速。

缓存限额为 32 MiB / 128 项，只保存固定元数据，不保存预测值或学习参数。模型验证前清空缓存，替换参考点时使用新条目。模型定义、权重、优化器状态、训练策略和官方 SDK 1.0.4 均保持原方案。

## 模型计算耗时

本机 Linux/amd64 容器限制为 1 CPU、4 GiB 内存，网络关闭。新旧镜像顺序运行，读取完全相同的 v26 已选检查点。每组取 128 条均匀分布的公开验证样本，排除首次预测，逐条调用模型。

| 数据集 | 修复前，毫秒/条 | 修复后，毫秒/条 | 加速 |
| --- | ---: | ---: | ---: |
'''+ '\n'.join(rows)+'''

这些数值仅统计模型计算，不包含接口传输及 JSON 处理。C 修复后的完整模型逐条计算为 13.95 秒；整批计算为 1.97 秒，原版整批为 2.85 秒。

## 实际 SDK 逐条接口

每发送一条请求，都等待并校验响应后才发送下一条。修复后跑完全部本地公开验证样本，另测逆序及重复请求。下列完整总耗时包含容器启动、传输与结果核对；单条均值排除首条启动耗时。修复前接口均值测量 128 条，修复后测量全量样本。

| 数据集 | 完整样本数 | 修复后完整总耗时 | 修复前接口毫秒/条 | 修复后接口毫秒/条 |
| --- | ---: | ---: | ---: | ---: |
'''+ '\n'.join(cli)+'''

C 原接口按采样均值推算完整评测约 27 分钟；新接口完整实测约 50 秒。旧版完整接口耗时是估算，未为此次验证运行一遍旧版完整 C 流式评测。

## 正确性与可续训性

- 85 项既有单元测试和 4 项新增数值运行测试通过。
- A/B/C 新旧模型的全量批量预测逐元素完全相等；128 条逐条抽样预测也逐元素完全相等。
- 新版实际 SDK 接口验证了全部 25,972 条样本，与旧版批量参考在 `rtol=1e-10, atol=1e-10` 内一致；均在下一条请求前返回。
- 三组各用同一组 512 条训练样本与 256 条验证样本续训两轮；新旧版本最终的所有检查点数组和元数据完全相等。继承参数确实更新，优化器状态保留，保存后重新加载一致。
- 三组独立候选包均通过嵌套路径、外部路径、默认路径预测；缺失检查点正确失败。新增运行文件已包含在候选包声明中。
- 导出镜像的 OCI 标识与已测镜像一致；修复文件哈希与容器内文件一致；归档全部内容 blob 哈希通过核对。

## 文件与限制

镜像：`artifacts/ptr-harness-fastpredict-v27-sdk104.tar`

源码与验证记录：`artifacts/ptr-harness-fastpredict-v27-sdk104-source.zip`

复现脚本：`training/fastpredict_v27_20261123/`；原始记录：`output/fastpredict_v27_20261123/`。

旧 v26 源码、镜像及检查点保留。本次修复不包含平台提交或新的隐藏集成绩。使用的是本地已选检查点，尚未取得失败运行 C 第 9 轮的检查点及退出日志，因此这些结果确认性能瓶颈已修复，不能单独证明该次平台失败的全部原因。
'''
(OUT/'验证报告.md').write_text(report)
test_report=dict(existing_unittest_count=85,numeric_runtime_unittest_count=4,passed=True)
(OUT/'unit-test-summary.json').write_text(json.dumps(test_report,indent=2)+'\n')
evidence=['验证报告.md','linux-verification.json','linux-before.json','linux-after.json','linux-verification.log',
          'continuation-equivalence.json','image-source-hashes.json','unit-tests.log','unit-test-summary.json',
          'training-before/results.json','training-after/results.json','training-before.log','training-after.log']
with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
    for folder in (SOURCE,Path(__file__).parent):
        for path in sorted(folder.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc':
                archive.write(path,path.relative_to(ROOT).as_posix())
    for name in evidence:
        path=OUT/name;archive.write(path,path.relative_to(ROOT).as_posix())
with zipfile.ZipFile(ZIP) as archive:assert archive.testzip() is None
delivery=dict(status='local_verified_not_submitted',uploaded=False,submitted=False,new_platform_trials=0,
              platform='linux/amd64',image_tag='ptr-harness:fastpredict-v27-sdk104',image_id=root_digest,
              verified_archive_blobs=verified_blobs,linux_verification_passed=True,continuation_equivalence_passed=True,
              files={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (IMAGE,ZIP)},
              report=str((OUT/'验证报告.md').relative_to(ROOT)))
(OUT/'delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(delivery,ensure_ascii=False,indent=2))
