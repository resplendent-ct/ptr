import json,hashlib,zipfile,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/source_envelope_v42_20261126';SRC=ROOT/'artifacts/contest-abc-source-envelope-v42'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
freeze=read(OUT/'confirmation-freeze.json');assert all(sha(SRC/n)==h for n,h in freeze['source'].items())
for n in ('tests-final-native.log','tests-final-linux.log'):
 s=(OUT/n).read_text();assert 'Ran 179 tests' in s and s.strip().endswith('OK')
image=read(OUT/'image-verification.json');anchors=read(OUT/'anchor-image-verification.json');assert image['passed'] and anchors['passed']
s=read(OUT/'summary.json');assert s['average_error_reduction_percent']>=2 and read(OUT/'guard-verification.json')['passed']
a=s['baseline_aggregate'];b=s['candidate_aggregate'];s['worst_error_reduction_percent']=100*(1-b['worst_mae']/a['worst_mae']);s['training_cpu_increase_percent']=100*(b['process_cpu_seconds']/a['process_cpu_seconds']-1)
sdk={}
for version,folder in [('v41','average_recovery_v41_20261126/sdk-average-recovery-v41-B-anchor-final'),('v42','source_envelope_v42_20261126/sdk-source-envelope-v42-B-anchor-final')]:
 r=read(ROOT/'output'/folder/'report.json');rows=r['rounds'];assert len(rows)==10;vals=[x['after']['mae'] for x in rows]
 sdk[version]=dict(mean_mae=sum(vals)/10,worst_mae=max(vals),final_mae=vals[-1],by_round=[dict(round=x['round'],stage=x['stage'],mae=x['after']['mae'],family=x['family']) for x in rows],process_cpu_seconds=sum(x['training_process_cpu_seconds'] for x in rows),scope=r['scope'])
s.update(status='local_complete_not_submitted',tests=dict(native=179,linux=179,passed=True),sdk_comparison=sdk,actual_model_calls=0,platform_submissions=0,trial_runs_started=0,formal_runs_started=0,
 submission_hold='User rejected 0.35% average gain and declined file-upload authorization. No upload, push or platform run. Fresh submission requires renewed authorization.',
 limitations=['All accuracy results use public validation rows; unseen transform seeds are not unseen examples or hidden test data.',
 'Training is real, but route decisions use an explicit deterministic surrogate rather than new Qwen calls.',
 'Six confirmation pairs compare the same final v41/v42 source and common parent on new seeds 32143/37951; do not subtract metrics from the earlier v41 confirmation using other seeds.',
 'The recovery threshold is the common mature parent MAE divided by 0.9, a local reciprocal-error proxy, not the platform recovery score.',
 'The separate 10-round real-SDK replay improved average/worst, but the other regime MAE rose from 100.5881 to 101.4219. Improvement is not uniform at every individual stage.',
 'B training CPU increased by about 5.8% in paired confirmation. No overall efficiency or official score gain claimed.',
 'A/C algorithms are unchanged; current and historical calibration memories remain bounded.'])
(OUT/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
lines=['# v42 平均性能与恢复本地验证','','状态：仅本地完成，未上传、未推送源码、未提交试运行。此前 v41 的平均改善只有 0.35%，用户认为收益不足，并拒绝了镜像上传授权。现将更强候选保留本地供复核。','','## 结果与对照口径','',f"冻结最终代码后，在两组未参与本轮调参的漂移参数上完成六个配对场景，共 136 轮。B 阶段平均 MAE **{a['mean_mae']:.6f} → {b['mean_mae']:.6f}**，下降 **{s['average_error_reduction_percent']:.2f}%**；最差 MAE **{a['worst_mae']:.6f} → {b['worst_mae']:.6f}**，下降 **{s['worst_error_reduction_percent']:.2f}%**。",'',f"达到恢复代理阈值的阶段由 **{a['recovered']}/{a['total_episodes']} → {b['recovered']}/{b['total_episodes']}**。阈值统一使用已有成熟父模型的 MAE / 0.9。它只衡量本地漂移恢复，不是平台恢复分。",'','| 新漂移场景 | v41 平均 MAE | v42 平均 MAE | v41 最差 MAE | v42 最差 MAE | 恢复阶段 v41 → v42 |','|---|---:|---:|---:|---:|---|']
for p in s['confirmation']:
 x=p['baseline'];y=p['candidate'];lines.append(f"| {p['scenario']} / {p['flow']} | {x['mean_mae']:.4f} | {y['mean_mae']:.4f} | {x['worst_mae']:.4f} | {y['worst_mae']:.4f} | {x['recovered_episodes']}/{x['total_episodes']} → {y['recovered_episodes']}/{y['total_episodes']} |")
x=sdk['v41'];y=sdk['v42'];lines+=['','六个确认场景的平均与最差误差均改善。新种子为 32143（幅度 0.25）、37951（幅度 0.35），涵盖突变、渐变、工况复现；数据行仍来自同一公开验证集，不是独立隐藏测试。这里 v41 的平均数与上一轮不同，是因为对照场景换了新种子，不能跨轮直接相减。','','## 官方 SDK 路径补充检查','',f"从同一个已有父检查点（v33 研究检查点）进行独立的 10 轮真实 SDK 训练重放：平均 MAE {x['mean_mae']:.4f} → {y['mean_mae']:.4f}，最差 {x['worst_mae']:.4f} → {y['worst_mae']:.4f}。规划器仍是确定性替身。",'', '这组补充重放并非每一阶段都改善：other 工况 MAE 100.5881 → 101.4219（约增加 0.83%）；其余收益使总平均和最差值下降。此差异如实保留，不宣称所有未来工况均改善。','','## 实现','', '在继承的 B 模型后增加紧凑的来源数据风险分支：用 14 项对数频谱特征，预测寿命低于固定 1500 阈值的概率。只有超过 95% 置信阈值、当前预测又高于来源该组的下四分位数时，才向训练数据得到的目标逐步修正。100 棵小树只用当前训练数据拟合，最多 1300 个节点；最大修正比例 0.75，分 8 次真实继承训练推进，验证选择可接受的中间结果。','', '引入时输出零变化，父权重、Adam、缩放器和既有分支完整继承。校准前拟合，校准后冻结；继续使用 v41/v40 的单条查询路由、历史参照和有界回退。预测不使用行标识、设备标识、时间顺序、阶段编号或查询批次统计。A/C 训练及预测算法不变。','','## 验证与成本','', '- 本机与 Linux 各 179 项检查通过。','- 原整体 MAE/RMSE、短寿命 MAE/RMSE 3% 保护和历史误差 5% 检查通过。','- 20 个研究检查点验证：改进后的清洁输入预测在阶段切换过程中逐位保留。','- 镜像逐条预测、混合工况、乱序、重复查询、独立候选包与多层历史保护参照均通过。A/C 与原镜像预测一致。',f"- B 最大有效参数（另含新增森林阈值及缩放器的保守计数）{s['guard_checks']['max_parameters']:,}；检查点 {s['guard_checks']['max_checkpoint_bytes']/1e6:.3f} MB，展开 {s['guard_checks']['max_expanded_bytes']/1e6:.3f} MB，均低于限制。",f"- 新旧配对训练 CPU {a['process_cpu_seconds']:.3f} → {b['process_cpu_seconds']:.3f} 秒，增加 {s['training_cpu_increase_percent']:.2f}%。这是性能收益的代价，不声称效率改善。",'- 官方 SDK 1.0.4 与基础 Qwen/Qwen3.8-27B 保持不变；无新增真实 Qwen 调用、平台上传或试运行。','','## 交付与限制','', '源码：`artifacts/contest-abc-source-envelope-v42`；复现实验：`training/source_envelope_v42_20261126`；完整结果：`output/source_envelope_v42_20261126/summary.json`。', '', '公开数据已经反复用于开发。新变换参数复验能排除部分场景过拟合，但不能替代新样本验证、真实 Qwen 决策或平台评测。当前结果只支持“本地 B 平均与最差表现有更明确改善”，不预测正式总分。']
doc=ROOT/'docs/v42平均性能与恢复本地验证.md';doc.write_text('\n'.join(lines)+'\n')
archive=ROOT/'artifacts/ptr-source-envelope-v42-source.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(SRC.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name!='.DS_Store':z.write(p,str(p.relative_to(ROOT)))
 for p in sorted((ROOT/'training/source_envelope_v42_20261126').glob('*')):
  if p.is_file():z.write(p,str(p.relative_to(ROOT)))
 z.write(doc,str(doc.relative_to(ROOT)))
 for name in ('summary.json','confirmation-freeze.json','guard-verification.json','image-verification.json','anchor-image-verification.json','tests-final-native.log','tests-final-linux.log'):
  p=OUT/name;z.write(p,str(p.relative_to(ROOT)))
 for p in sorted((OUT/'delivery-evidence').glob('*.json')):z.write(p,str(p.relative_to(ROOT)))
 with_name=OUT/'sdk-source-envelope-v42-B-anchor-final/report.json';z.write(with_name,str(with_name.relative_to(ROOT)))
assert all(sha(SRC/n)==h for n,h in freeze['source'].items())
receipt=dict(status='local_complete_not_submitted',source_archive=str(archive.relative_to(ROOT)),source_archive_sha256=sha(archive),documentation=str(doc.relative_to(ROOT)),image=image['image'],image_id=image['image_id'],source_unchanged=True,tests_passed=179,platform_submissions=0,source_pushed=False,image_uploaded=False,created_at=datetime.datetime.now().isoformat())
(OUT/'delivery.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');print(json.dumps(receipt,ensure_ascii=False,indent=2))
