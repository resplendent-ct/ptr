import json,hashlib,statistics,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/efficient_runtime_v79_20261130';S=R/'artifacts/contest-abc-efficient-runtime-v79';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=load(O/'round-audit.json');v=load(O/'image-verification.json');bt=load(O/'B-runtime-timing.json');ct=load(O/'C-final-runtime-timing.json');assert a['passed'] and v['passed'];assert len(a['rounds'])==20
assert 'Ran 350 tests' in (O/'regression-tests.log').read_text() and (O/'regression-tests.log').read_text().rstrip().endswith('OK')
for f,h in v['source_sha256'].items():assert sha(S/f)==h
speed={k:dict(old_cpu_ms=before,new_cpu_ms=after,reduction_percent=100*(1-after/before)) for k,before,after in [('B',bt['summary']['v77'],bt['summary']['v78']),('C',ct['summary']['v75'],ct['summary']['v79'])]}
q=dict(status='LOCAL_QUALIFIED_FORMAL_AUTHORIZED',version='efficient-runtime-v79',selected_models=dict(A='v57',B='v77',C='v75'),tests=350,full_training_rounds=20,round_audit=a,prediction_runtime=speed,actual_image_interface=v,source_hashes=v['source_sha256'],trial_requested=False,formal_authorized=True,platform_submitted=False,limitations=['Prediction speedup is not whole-run speedup; training CPU did not improve in this local measurement.','C v78/v80 confidence candidates failed the requested all-scenarios baseline criterion; their local research is saved but excluded.','Repeated public data and deterministic planning surrogate; no new hidden score or online model call.'])
(O/'qualification.json').write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n')
text=f'''# v79：B/C 等价提速与正式提交验收

本次正式包使用 A v57、B v77、C v75。B v77 的已验证噪声改进已经接入；此次新增 B/C 推理提速和 C 快速验证一致性修复。用户已授权直接正式运行，取消试运行。未采用未达到“所有检查场景回到原始基线以上”要求的 C v78/v80 研究候选。

## 已保存并实际接入的结果

- B：跳过会被既有物理路由覆盖的距离计算；正常输入提前结束不适用的修正判断；独立预测包包含已验证的原生树预测库。
- B/C：小批量有序树预测使用既有固定原生库，保持运算顺序和实时叶子权重。
- C：共享异常分析，跳过不适用的修复分支，复用固定数组；训练快速验证补齐已保存的基线保护，与正式预测保持一致。
- 没有把实验脚本的外部修正当成生产接入。实际镜像的 110 个源码文件已逐一核对，A 专属代码和原生库保持一致。A/B/C 实际逐条接口、独立打包预测入口、保存重载与逆序查询检查通过。

## 完整训练与耗时

|任务|五阶段平均 RMSE|十轮模型与原版|逐条 CPU 毫秒：旧 → 新|预测耗时下降|
|---|---:|---|---:|---:|
|B|{a['summary']['B']['stage_mean_rmse']:.6f}|10/10 文件逐字节一致|{speed['B']['old_cpu_ms']:.4f} → {speed['B']['new_cpu_ms']:.4f}|{speed['B']['reduction_percent']:.2f}%|
|C|{a['summary']['C']['stage_mean_rmse']:.6f}|10/10 文件逐字节一致|{speed['C']['old_cpu_ms']:.4f} → {speed['C']['new_cpu_ms']:.4f}|{speed['C']['reduction_percent']:.2f}%|

预测计时使用同一模型、6 类输入、每类 128 条逐条查询，交替顺序重复 5 次，汇总每类中位数；预测数值完全相同。此前一轮 B 测得下降 11.72%，本次最终测得 7.15%，说明本地时延存在波动，报告采用最终值。

完整训练 CPU 秒：B {a['summary']['B']['old_cpu_seconds']:.3f} → {a['summary']['B']['new_cpu_seconds']:.3f}；C {a['summary']['C']['old_cpu_seconds']:.3f} → {a['summary']['C']['new_cpu_seconds']:.3f}。本轮未证明整场训练提速，不能把预测下降比例套用到平台总耗时。最近平台记录中，候选提交与平台反馈环节 B 约 1187 秒、C 约 645 秒，也占据较大时间；这不是新的平台速度实测。

350 项功能检查通过；20 个轮次逐一核验参数数目、16 MiB 文件限制、保存重载和单条/批量/逆序一致性。历史阶段回访最大新增 RMSE 为 0。

## C 研究边界

v78 的保留 64 树加 32 树可信度方案在 428 场景中平均 RMSE 58.7091 → 59.3460，出现 3 个新基线失效，已排除。v80 将旧 96 树分支替换为 64 树可信度模型，已完成训练和功能检查；新种子 126 场景平均 57.0626 → 56.8654，但最大绝对 RMSE 82.8822 → 92.1655，且仍有场景低于原始基线要求。因此不能作为已解决 C 最差问题的方案提交。

本轮研究脚本、已完成训练模型和场景明细均保存在本地；正式镜像不混入未通过的候选。所有数字都是本地公开数据检查，不是隐藏评测或正式分数预测。

结构化验收：output/efficient_runtime_v79_20261130/qualification.json。正式提交收据将在提交后另存。
'''
(R/'docs/v79-BC等价提速与正式提交验收.md').write_text(text)
archive=R/'artifacts/ptr-efficient-runtime-v79-source.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in sorted(S.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name not in ('_c_fast_native.so','.DS_Store'):z.write(p,Path(S.name)/p.relative_to(S))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(O/'local-delivery.json').write_text(json.dumps(dict(image_archive='artifacts/ptr-harness-efficient-runtime-v79-sdk104.tar',image_sha256=sha(R/'artifacts/ptr-harness-efficient-runtime-v79-sdk104.tar'),image_bytes=(R/'artifacts/ptr-harness-efficient-runtime-v79-sdk104.tar').stat().st_size,source_zip=str(archive.relative_to(R)),source_sha256=sha(archive),formal_authorized=True,submitted=False),indent=2)+'\n')
print(json.dumps(dict(status=q['status'],speed=speed,model_versions=q['selected_models']),ensure_ascii=False))
