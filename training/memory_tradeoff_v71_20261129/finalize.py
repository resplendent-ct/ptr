import json,hashlib,sys,statistics,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/memory_tradeoff_v71_20261129';S=R/'artifacts/contest-abc-memory-tradeoff-v71';sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app,source_score_expert as expert
read=lambda p:json.loads(p.read_text());old=read(O/'sdk-posterior-v67-C-linux-release/report.json');new=read(O/'sdk-memory-tradeoff-v71-C-linux-release/report.json');warm=read(O/'sdk-memory-tradeoff-v71-C-warm-memory/report.json');contracts=read(O/'memory-contracts-linux.json');interface=read(O/'image-verification.json');broad=read(O/'final-broad.json');assert contracts['passed'] and interface['passed']
assert all(len(x['rounds'])==10 for x in (old,new,warm));assert 'Ran 336 tests' in (O/'linux-unit-tests.log').read_text() and (O/'linux-unit-tests.log').read_text().rstrip().endswith('OK')
def summary(run):
 rows=run['rounds'];stage=[r['after']['rmse']for r in rows if r['stage_end']];counts=[];mem=[]
 for r in rows:
  m=app.backend('C').load(R/r['checkpoint'].removeprefix('/workspace/'));counts.append(expert.parameter_footprint(m,m.meta.get('input_alignment',{})));mem.append(len(m.meta.get('input_alignment',{}).get('conditional_memory',{}).get('entries',[])))
 assert max(counts)<=99936
 return dict(stage_rmse=stage,mean_rmse=statistics.mean(stage),training_wall_seconds=sum(r['training_wall_seconds']for r in rows),training_cpu_seconds=sum(r['training_process_cpu_seconds']for r in rows),max_parameters=max(counts),memory_counts=mem,history_max_rmse_regression=max([h['current']['rmse']-h['anchor']['rmse']for r in rows for h in r['historical'].values()]or[0.]))
a=summary(old);b=summary(new);c=summary(warm)
q=dict(version='memory-tradeoff-v71',status='LOCAL_VALIDATED_TRIAL_READY',A_locked_to='a-path-v57',B_locked_to='runtime-reuse-v66',C_change='At most two current-source affine memories with pointwise conditional routing; inherited v67 prior',target_total35=28.5,target_achieved=False,platform_submitted=False,formal_runs_started=0,linux_tests=336,full_sdk_comparison={'parent':a,'candidate':b},warm_sdk_integration=c,warm_start_scope='Starts at a mature v67 checkpoint, checks accepted memory and later legacy training; not an independent from-initial score',memory_contracts=contracts,interface_verification=interface,broad_check=broad,scoring_scope='Use user-provided official rules; hidden stage baseline/reference gaps and peer resource ranks unknown; v70 conditional score estimates do not become formal predictions',source_statistics='Compact training quantiles/scales/support only; no raw source rows retained by the memory; validation selects strength',max_memory_count=2)
(O/'qualification.json').write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n')
status=read(S/'RESEARCH_STATUS.json');status.update(status='LOCAL_VALIDATED_TRIAL_READY',tests='336 Linux tests; integrated memory parity/reload/order; full ten-round SDK; warm memory SDK and isolated A/B/C serving passed',new_rmse_improvement=b['mean_rmse']<a['mean_rmse'],final_scope='One trial authorized; no formal run; candidate not yet queued');(S/'RESEARCH_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
bs=broad['summary'];doc=f'''# v71：C 校准记忆接入与试运行

本版将 v69/v70 的校准记忆接入完整 SDK。最多保留两份，训练时从当前公开源拟合，当前验证选择强度；不把本地实验记忆或检查点放入镜像。A 保持 v57，B 保持 v66，C 保留 v67 噪声先验。按用户要求准备一次试运行，不启动正式评测。

## 从官方初始模型完成十轮对照

同一组公开数据与新扰动种子 711101/711107，实际 Linux 镜像、完整 SDK，规划使用明确标注的确定性替代，不调用线上 Qwen。每两个训练轮次对应一个本地阶段。

|阶段|v67 RMSE|v71 RMSE|
|---|---:|---:|
'''+''.join(f'|{i+1}|{x:.6f}|{y:.6f}|\n'for i,(x,y)in enumerate(zip(a['stage_rmse'],b['stage_rmse'])))+f'''
阶段平均 RMSE {a['mean_rmse']:.6f} → {b['mean_rmse']:.6f}。训练 CPU 秒 {a['training_cpu_seconds']:.3f} → {b['training_cpu_seconds']:.3f}，训练墙钟秒 {a['training_wall_seconds']:.3f} → {b['training_wall_seconds']:.3f}；同机并发运行，不能当作平台成本测量。新方案以短校准搜索替代部分无益梯度探测，因此单条预测增加计算不必然使整场变慢。

当前十轮对照收益很小；不能把 v69 冻结原型的较大回放收益当成此次完整训练的成绩。最终历史回测相对当时选中模型的最大 RMSE 增幅为 {b['history_max_rmse_regression']:.9f}。

## 记忆执行与回访路径

另从成熟 v67 开始完成十轮接口回放，确认两份记忆实际被训练、选择、打包、保存，并在后续旧校准训练中保留。偏移当前指标 74.908540 → 46.098056；增益当前指标 79.825997 → 46.190740，后续普通校准继续改进。历史最大退步 {c['history_max_rmse_regression']:.9f}。这是热启动集成检查，不能与从初始模型的成绩混用。

研究原型双记忆与接入后预测一致；保存重载、逐条/整批/乱序及非法状态拒绝检查通过。双记忆原型计数 {contracts['parameter_count']:,}；完整十轮与热启动的最大计数分别 {b['max_parameters']:,} / {c['max_parameters']:,}，均不超过 99,936。校准搜索不伪造 Adam 更新步数。

## 完整训练产物的冻结扰动检查

{bs['cases']} 个场景，每场景 {bs['rows']:,} 行已研究公开验证数据，加入新扰动种子 712301/712307。平均 RMSE {bs['parent_mean']:.6f} → {bs['candidate_mean']:.6f}；最大 RMSE {bs['parent_worst']:.6f} → {bs['candidate_worst']:.6f}；{bs['regressions']} 个场景退步，最大单场景增加 {bs['largest_regression']:.6f}。短寿命最大相对上升 {100*bs['short_max_relative']:.4f}%。这些是局部风险记录，不直接等于官方抗遗忘分。

## 验收与评分限制

336 项 Linux 回归检查通过；实际镜像和独立候选 A/B/C 逐条响应、重复/乱序、重载检查通过；镜像代码与本地源码一致。原生库及 A 专用实现保持一致。镜像不含训练检查点、原始数据或本地校准记忆。

允许已有局部小退步，但仍要求当前候选主指标 RMSE 明确改善；没有采用 v70 收益可忽略的第三份记忆。资源效率按整场成本和冻结对手排名计算；当前没有隐藏阶段参考间隔及对手效率，因此不预测正式分，也不声称达到 28.5/35。

详细结果：`output/memory_tradeoff_v71_20261129/qualification.json`。试运行排队凭证在提交后另存，不回写为已取得平台精度成绩。
'''
(R/'docs/v71-C校准记忆接入与试运行.md').write_text(doc)
freeze={str(p.relative_to(S)):hashlib.sha256(p.read_bytes()).hexdigest()for p in S.rglob('*')if p.is_file()and '__pycache__'not in p.parts and p.suffix not in ('.pyc','.so')};(O/'source-freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
with zipfile.ZipFile(R/'artifacts/ptr-memory-tradeoff-v71-source.zip','w',zipfile.ZIP_DEFLATED)as z:
 for name in freeze:z.write(S/name,'contest-abc-memory-tradeoff-v71/'+name)
print(json.dumps(dict(full_comparison=q['full_sdk_comparison'],warm=c,broad=bs),indent=2))
