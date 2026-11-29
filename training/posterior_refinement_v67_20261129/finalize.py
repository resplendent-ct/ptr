import json,statistics,hashlib,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/posterior_refinement_v67_20261129';S=R/'artifacts/contest-abc-posterior-v67'
read=lambda f:json.loads((O/f).read_text())
versions=('runtime-reuse-v66','posterior-v67');runs={v:read(f'sdk-{v}-C-linux-release/report.json') for v in versions};metrics={}
for v,r in runs.items():
 assert len(r['rounds'])==10
 ends=[x for x in r['rounds'] if x['stage_end']];assert len(ends)==5
 metrics[v]=dict(stage_rmse=[x['after']['rmse'] for x in ends],mean_rmse=statistics.mean(x['after']['rmse'] for x in ends),noise_short_rmse=ends[2]['shortlife']['rmse'],noise_short_mae=ends[2]['shortlife']['mae'],training_wall_seconds=sum(x['training_wall_seconds'] for x in r['rounds']),training_cpu_seconds=sum(x['training_process_cpu_seconds'] for x in r['rounds']))
old,new=[runs[v]['rounds'] for v in versions];assert all(b['shortlife'][k]<=a['shortlife'][k]+1e-8 for a,b in zip(old,new) for k in ('rmse','mae'))
assert all(h['current']['rmse']<=h['anchor']['rmse']+1e-8 for r in new for h in r['historical'].values())
speed={}
for key in 'BC':
 stage={}
 for s in ('clean','shift','noise','other'):
  vals=[statistics.median(sum([read(f'serving-{v}{suffix}.json')[key][s]['repeats'] for suffix in ('','-reverse')],[])) for v in versions]
  stage[s]=dict(parent_ms=vals[0],candidate_ms=vals[1],percent_change=100*(vals[1]/vals[0]-1))
 vals=[statistics.mean(x[k] for x in stage.values()) for k in ('parent_ms','candidate_ms')]
 speed[key]=dict(stages=stage,parent_ms=vals[0],candidate_ms=vals[1],percent_change=100*(vals[1]/vals[0]-1))
assert read('image-verification.json')['passed'];assert 'Ran 336 tests' in (O/'linux-unit-tests.log').read_text() and (O/'linux-unit-tests.log').read_text().rstrip().endswith('OK')
broad=read('final-broad.json');assert broad['summary']['candidate_mean']<broad['summary']['parent_mean'];assert metrics[versions[1]]['mean_rmse']<metrics[versions[0]]['mean_rmse']
q=dict(version='posterior-v67',status='LOCAL_VALIDATED_TRIAL_READY',A_locked_to='a-path-v57',B_locked_to='runtime-reuse-v66',target_total35=28.5,target_achieved=False,platform_submitted=False,formal_runs_started=0,linux_tests=336,scope=runs[versions[1]]['scope'],C_full_ten_rounds=metrics,shortlife_all_ten_nonregression=True,historical_all_ten_nonregression=True,broad_check=broad,serving=dict(protocol='Actual native Linux images, one CPU; 128 individual queries each of 4 stages; 5 repeats per order, two reversed orders; pooled median per stage then mean. Not whole platform time.',results=speed),image_verification=read('image-verification.json'))
(O/'qualification.json').write_text(json.dumps(q,indent=2)+'\n')
a,b=[metrics[v] for v in versions];s=broad['summary'];rows='\n'.join(f'|{k}|{speed[k]["parent_ms"]:.4f}|{speed[k]["candidate_ms"]:.4f}|{speed[k]["percent_change"]:+.1f}%|' for k in 'BC')
doc=f'''# ptr v67：当前结果与一次试运行说明

本版本保留 A v57、B v66，C 加入源数据训练的 16 分量条件高斯先验，配合当前噪声数据的支持范围拟合和验证集选择。计划提交一次试运行，不启动正式评测。28.5/35 目标尚未达到或证明达到；平台结果尚未知。

## 方法与边界

C 在最初的干净训练源学习条件先验，在当前训练数据上估计噪声与适用范围。修正仅在已有噪声分支生效，逐条输入独立计算，不读取查询批次统计、不缓存跨请求样本、不使用样本 ID 或未来标签。新增先验 3,386 参数，完整最终模型有效参数 99,489，小于 99,936 限制。当前验证集选择先验温度 0.03、混合强度 0.5。B 新的温度调节方案未通过扩大保护检查，未纳入发布。

继承 v65 的保守残差与 v66 的预测复用提速；A 专用源码、原生库保持不变。镜像含运行代码、依赖及原生库，不含训练数据、拟合权重或密钥。模型从赛题提供的起始检查点继续训练。

## 完整训练对照

实际 Linux 镜像、原生库、真实 SDK；五阶段每阶段两轮，共十轮，新旧使用相同扰动种子 676101、676107。规划器使用本地确定性替代实现，没有调用在线 Qwen，也不是隐藏评测结果。

|C 指标|v66|v67|
|---|---:|---:|
|五阶段平均 RMSE|{a['mean_rmse']:.6f}|{b['mean_rmse']:.6f}|
|噪声阶段 RMSE|{a['stage_rmse'][2]:.6f}|{b['stage_rmse'][2]:.6f}|
|噪声短寿命 RMSE|{a['noise_short_rmse']:.6f}|{b['noise_short_rmse']:.6f}|
|噪声短寿命 MAE|{a['noise_short_mae']:.6f}|{b['noise_short_mae']:.6f}|
|十轮训练墙钟秒|{a['training_wall_seconds']:.3f}|{b['training_wall_seconds']:.3f}|
|十轮训练 CPU 秒|{a['training_cpu_seconds']:.3f}|{b['training_cpu_seconds']:.3f}|

十轮短寿命 RMSE/MAE 均未退步，历史阶段复核均未退步。噪声恢复阈值仍未跨过，不能宣称恢复速度得分提高。B 预测保持 v66，本轮没有重新执行 B 十轮训练。

## 扩大检查与限制

冻结完整十轮模型后，在既有公开验证人群的 23,049 条样本上，进行 51 个清洁/增益/偏移/高斯噪声/稀疏/重尾/丢失场景检查。平均 RMSE {s['parent_mean']:.6f} → {s['candidate_mean']:.6f}；最差 {s['parent_worst']:.6f} → {s['candidate_worst']:.6f}。5 个场景出现小幅 RMSE 上升，最大 +{s['largest_regression']:.6f}；短寿命 RMSE 最大相对上升 {100*s['short_max_relative']:.4f}%。因此仅确认平均改善，不能宣称所有扰动均不退步。新扰动种子不等于新的隐藏人群。

## 逐条预测耗时

单核实际 Linux 镜像，四阶段各 128 条查询，交换运行顺序各重复五次，合并十次取阶段中位数再平均。

|任务|v66 毫秒/条|v67 毫秒/条|变化|
|---|---:|---:|---:|
{rows}

C 噪声分支 {speed['C']['stages']['noise']['parent_ms']:.4f} → {speed['C']['stages']['noise']['candidate_ms']:.4f} 毫秒/条；新增先验增加计算成本。本版本为精度与耗时的取舍，并非整体提速版本。B 实现相同，计时变化属于测量差异。此耗时不能换算为平台资源效率得分。

## 验收和复现

336 项 Linux 回归检查通过；A/B/C 实际镜像逐条响应、重复与乱序查询、保存重载、独立候选运行检查通过。源码哈希与镜像匹配，A 专用源码和原生库与锁定版本一致。

运行源码：`artifacts/contest-abc-posterior-v67`。研究脚本：`training/posterior_refinement_v67_20261129`。验收与所有限制：`output/posterior_refinement_v67_20261129/qualification.json`。训练明细：同目录 `sdk-posterior-v67-C-linux-release/report.json` 与 v66 对照。完整扰动逐场景结果：`final-broad.json`。
'''
(R/'docs/v67-C条件先验与试运行说明.md').write_text(doc)
status=json.loads((S/'RESEARCH_STATUS.json').read_text());status.update(status=q['status'],tests='336 Linux regression tests; actual-image isolated A/B/C serving and reload checks',final_scope='One trial authorized; A locked v57, B locked v66, C conditional prior improvement; no formal run',new_rmse_improvement=True);(S/'RESEARCH_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
files={str(f.relative_to(S)):hashlib.sha256(f.read_bytes()).hexdigest() for f in S.rglob('*') if f.is_file() and '__pycache__'not in f.parts and f.suffix not in ('.pyc','.so')};(O/'source-freeze.json').write_text(json.dumps(files,indent=2)+'\n')
with zipfile.ZipFile(R/'artifacts/ptr-posterior-v67-source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for rel in files:
  assert Path(rel).suffix not in ('.npz','.npy','.pkl','.jsonl','.tar','.zip');z.write(S/rel,'contest-abc-posterior-v67/'+rel)
 z.write(R/'docs/v67-C条件先验与试运行说明.md','v67-C条件先验与试运行说明.md')
print(json.dumps(dict(metrics=metrics,speed=speed),indent=2))
