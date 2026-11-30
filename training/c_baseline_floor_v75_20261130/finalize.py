from pathlib import Path
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/c_baseline_floor_v75_20261130';SRC=ROOT/'artifacts/contest-abc-c-baseline-floor-v75'
read=lambda p:json.loads(p.read_text())
checks=read(OUT/'final-main.json');assert len(checks['cases'])==175 and checks['save_reload_single_order_parity']
assert checks['summary']['all']['baseline_violations']==0
run=read(OUT/'sdk-c-baseline-floor-v75-C-main/report.json');assert len(run['rounds'])==10
serve=read(OUT/'c-baseline-floor-v75-serve.json');assert serve['C']['passed']
assert 'Ran 342 tests' in (OUT/'tests.log').read_text() and '\nOK\n' in (OUT/'tests.log').read_text()
old=read(ROOT/'output/worst_repair_v74_20261130/C-rmse-broad.json')
oldrun=read(ROOT/'output/worst_repair_v74_20261130/sdk-worst-repair-v74-C-rmse/report.json')
case=next(r for r in checks['cases'] if r['kind']=='gain' and r['seed']==737301 and r['magnitude']==.01)
oldcase=next(r for r in old['cases'] if r['kind']=='gain' and r['seed']==737301 and r['magnitude']==.01)
ends=lambda d:[r['after']['rmse'] for r in d['rounds'] if r['stage_end']]
report=dict(status='LOCAL_BASELINE_FLOOR_PASSED' if checks['summary']['all']['minimum_improvement']>0 else 'BASELINE_FLOOR_NOT_MET',objective='C worst per-scenario RMSE relative to the unchanged initial C baseline; B untouched',checks=checks,regression_tests=342,serve=serve,recorded_failure=dict(baseline_rmse=case['baseline_rmse'],v74_rmse=oldcase['candidate']['rmse'],v75_rmse=case['candidate_rmse']),tradeoff=dict(v74_development=old['summary']['candidate'],v75_development=checks['summary']['development'],v74_ten_round_mean=sum(ends(oldrun))/5,v75_ten_round_mean=sum(ends(run))/5),max_parameters=max(r['parameters'] for r in checks['audit']),platform_submitted=False,new_trial_count=0,source_sha256={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.c','.sh','.md')})
old_by_case={(r['kind'],r['seed'],r['magnitude']):r for r in old['cases']}
paired=[(r,old_by_case[(r['kind'],r['seed'],r['magnitude'])]) for r in checks['cases'] if (r['kind'],r['seed'],r['magnitude']) in old_by_case]
report['tradeoff']['v74_development_baseline_violations']=sum(oldr['candidate']['rmse']>r['baseline_rmse']+1e-8 for r,oldr in paired)
report['tradeoff']['v74_development_minimum_improvement']=min(r['baseline_rmse']-oldr['candidate']['rmse'] for r,oldr in paired)
report['training']=dict(rounds=10,stage_end_rmse=ends(run),v74_stage_end_rmse=ends(oldrun),process_cpu_seconds=sum(r['training_process_cpu_seconds'] for r in run['rounds']),historical_max_rmse_increase=max(v['current']['rmse']-v['anchor']['rmse'] for r in run['rounds'] for v in r['historical'].values()),checkpoint_path=run['rounds'][-1]['checkpoint'],checkpoint_sha256=run['rounds'][-1]['sha256'])
report['scope']='Actual local training and official SDK; deterministic planner surrogate. Public validation reused. Fresh perturbation settings are not independent devices and some settings may generate identical inputs.'
oldsrc=ROOT/'artifacts/contest-abc-worst-repair-v74'
report['files_changed_from_v74']=[str(p.relative_to(SRC)) for p in sorted(SRC.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and (not (oldsrc/p.relative_to(SRC)).exists() or p.read_bytes()!=(oldsrc/p.relative_to(SRC)).read_bytes())]
assert set(report['files_changed_from_v74'])<=set(('README.md','RESEARCH_STATUS.json','build-image.sh','c_rmse_consistency.py','contest_submission.py','harness_c_v6/model.py','test_c_baseline_floor.py'))
(OUT/'qualification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
s=checks['summary'];dev=s['development'];fresh=s['confirmation'];allcases=s['all'];oldb=old['summary']['candidate']
doc=f'''# v75：C 最差场景相对原始基线的保护

本次只优化 C，B 维持 v74。目标为同一场景下 C 的 RMSE 不高于原始初始模型；不再用平均误差改善抵消负收益场景。所有结论限于本地公开数据检查，不是隐藏评测保证。

## 主要瓶颈与改动

原方案在部分轻度传感器增益变化下过度修正原始预测：已知场景 seed 737301、幅度 0.01，基线 RMSE 为 {case['baseline_rmse']:.6f}，v74 为 {oldcase['candidate']['rmse']:.6f}。增加训练轮次不能直接解决修正可信度判断错误。

新方案利用源训练数据中已拟合的恒定传感器和工况均值，逐条估计偏移程度。弱偏移下将不确定修正收缩到原始预测附近，强偏移下保留恢复能力。强度配置为 scale=0.01、power=4、floor=0.1；在开发场景上选定后固定，再检查新种子。模型不读取推理标签、行标识或当前批次统计。

修正规则加入真实完成训练的第一轮模型；后续参考快照保留该配置。干净数据预测不变。校准器继续真实拟合当前训练数据。

## 完整训练后的结果

从公开初始模型完成十轮，五阶段各两轮。最终模型检查 175 个场景：49 个开发场景，以及三组新种子的 126 个确认场景。最后一组 seed 755113 此前未用于候选选择或初步检查。

| 检查 | 场景数 | 高于基线 RMSE 的场景数 | 最小 RMSE 优势（基线减候选） |
|---|---:|---:|---:|
| 开发场景 | {dev['cases']} | {dev['baseline_violations']} | {dev['minimum_improvement']:.6f} |
| 新种子确认 | {fresh['cases']} | {fresh['baseline_violations']} | {fresh['minimum_improvement']:.6f} |
| 合计 | {allcases['cases']} | {allcases['baseline_violations']} | {allcases['minimum_improvement']:.6f} |

已知失败场景由 v74 的 {oldcase['candidate']['rmse']:.6f} 降至 **{case['candidate_rmse']:.6f}**，原始基线为 {case['baseline_rmse']:.6f}。

## 代价与边界

这里优先优化的是“最差场景相对基线的收益”。49 个开发场景的平均 RMSE 从 v74 的 {oldb['mean']:.6f} 变为 {dev['mean_rmse']:.6f}，最大绝对 RMSE 从 {oldb['worst']:.6f} 变为 {dev['worst_rmse']:.6f}。保护基线会放弃一部分激进修正收益，不能宣称所有绝对误差都下降。

十轮五阶段平均 RMSE：v74 {report['tradeoff']['v74_ten_round_mean']:.6f} → v75 {report['tradeoff']['v75_ten_round_mean']:.6f}。该平均值不是本轮优先目标。

342 项功能检查通过；十个轮次的模型均满足参数与文件大小限制，最大完整参数计数 {report['max_parameters']}。175 场景逐条/批量/逆序预测及保存重载一致性通过；真实 C 预测入口完成 48 次交互请求。没有消耗新的平台试运行次数。

公开验证集已被多次用于研发；新扰动种子不等于新的设备级独立测试集，部分不同幅度设置可能生成相同输入。本轮使用本地真实训练和确定性决策替代器，未调用线上 Qwen，也未执行隐藏评测。有限场景通过不能保证任意未知扰动都不退步。新镜像未构建，源码未发布。

完整数据：output/c_baseline_floor_v75_20261130/qualification.json。
'''
(ROOT/'docs/v75-C最差场景基线保护.md').write_text(doc)
print(json.dumps(dict(status=report['status'],summary=s,recorded_failure=report['recorded_failure'],tradeoff=report['tradeoff']),indent=2))
