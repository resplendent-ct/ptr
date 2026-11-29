import json,sys,statistics,math
from pathlib import Path
from official_scoring import clip,recovery,stability
R=Path(__file__).resolve().parents[2];O=R/'output/score_tradeoff_v70_20261129';P=R/'output/promising_validation_v69_20261129';read=lambda p:json.loads(p.read_text())
strict=[read(P/n)['protocols']['raw_only']for n in ('C-sequential-conditional.json','C-sequential-fresh.json')];relaxed=[read(O/n)['protocols']['raw_only']for n in ('C-sequential-conditional.json','C-sequential-fresh.json')];stress=read(P/'C-frozen-memory-second-linux.json');runtime=read(P/'C-memory-contract-linux.json')['mean_of_stage_median_ms'];anchor=dict(A=.491841,B=.721337,C=.655808);gain_sum=sum(anchor.values());report=dict(scope='Conditional score sensitivity from user-provided 2026-11-29 rules; missing hidden baseline/reference gaps and frozen peer efficiencies are NOT estimated as known.',formal_gain_anchor=anchor,resource_points_known=False,official_total_prediction=None,assumptions=['A/B unchanged','Historical formal C gain used ONLY for illustrative clipping','Uniform per-stage baseline-minus-reference gap D used ONLY for sensitivity','Each synthetic regime transition is a drift event in LOCAL replay calculations; official event map unknown'])
replays=[]
for old,new in zip(strict,relaxed):
 rows=old['rounds'];events=list(range(1,len(rows)));parents=[r['parent']['rmse']for r in rows];candidates=[r['candidate']['rmse']for r in rows];history=[(h['anchor']['rmse'],h['current']['rmse'])for h in rows[-1]['historical']];replays.append(dict(stages=len(rows),rmse_gain=statistics.mean(parents)-statistics.mean(candidates),recovery_parent=recovery('C',parents,events),recovery_candidate=recovery('C',candidates,events),stability=stability('C',history),relaxed_extra_rmse_gain=old['summary']['candidate_mean']-new['summary']['candidate_mean'],strict_updates=old['accepted_updates'],relaxed_updates=new['accepted_updates'],relaxed_fit_cpu_seconds=sum(r['fit_cpu_seconds']for r in new['rounds'])))
report['replays']=replays
regmax=stress['summary']['largest_regression'];delta=stress['summary']['parent_mean']-stress['summary']['candidate_mean'];report['observed_small_regressions']=dict(max_absolute_rmse=regmax,max_relative_rmse=max(c['candidate']['rmse']/c['parent']['rmse']-1 for c in stress['cases']),short_max_relative=stress['summary']['short_max_relative'],stability_full_score_rmse_increase=1/.95-1,short_life_is_separate_public_scoring_component=False)
sensitivity=[]
for D in (10.,20.,40.):
 for name,improvement in [('sequence1',replays[0]['rmse_gain']),('sequence2',replays[1]['rmse_gain']),('frozen43',delta)]:
  dg=improvement/D;performance=5*(clip(anchor['C']+dg)-clip(anchor['C']));worst_loss_bound=(5/3)*regmax/D
  sensitivity.append(dict(D=D,case=name,rmse_gain=improvement,delta_raw_mean_G_C=dg,performance_delta_with_anchor=performance,worst_loss_bound=worst_loss_bound,conservative_delta_without_resources=performance-worst_loss_bound,delta_if_resource_loses_one=performance-worst_loss_bound-1,delta_if_resource_loses_two=performance-worst_loss_bound-2,resource_benefit_relative_increase=dg/gain_sum))
report['sensitivity']=sensitivity
known=[c for c in stress['cases']if c['name']in ('known-gain-second','known-offset-second')];other=[c for c in stress['cases']if c not in known];benefit=statistics.mean(c['parent']['rmse']-c['candidate']['rmse']for c in known);harm=statistics.mean(c['candidate']['rmse']-c['parent']['rmse']for c in other)
report['frequency_break_even']=dict(known_event_average_rmse_gain=benefit,other_event_average_rmse_loss=harm,at_D20_no_resource_loss=(harm+regmax/3)/(benefit+harm),at_D20_one_resource_point_loss=(harm+20/5+regmax/3)/(benefit+harm),note='Illustrative linear mixture and unchanged worst/recovery/stability, with conservative observed worst loss; not a forecast of hidden event frequencies. Two resource points cannot be recovered from performance alone under the chosen clipped formal anchor.')
cpu=2006.873142+1096.884263+1994.753481;tokens=36910;cost_floor=cpu/3600+tokens/1e6;extra_cpu=(runtime['two']-runtime['parent'])/1000*9687;report['historical_scale_example']=dict(historical_cpu_seconds=cpu,historical_tokens=tokens,unknown_released_labels=True,cost_ignoring_labels=cost_floor,assumed_C_prediction_count=9687,extra_prediction_cpu_seconds=extra_cpu,relative_cost_increase_prediction_only_upper_bound_if_costs_comparable=extra_cpu/3600/cost_floor,extra_calibration_cpu_local=replays[1]['relaxed_fit_cpu_seconds'],note='Historical counts and local timings are a scale example, not a measured v69 platform cost; extra fitting/SDK CPU, all billed predictions, labels, tokens and hardware differences remain unknown.')
ratio=runtime['two']/runtime['parent']-1;report['resource_efficiency_threshold']=[dict(case=r['case'],maximum_C_serving_share_of_total_cost=r['resource_benefit_relative_increase']/ratio,assumption='D=20 and illustrative formal raw gains; ignores extra fitting/other costs; efficiency does not worsen if total relative cost growth remains below relative raw-benefit growth.')for r in sensitivity if r['D']==20]
assert all(r['recovery_parent']['points']==r['recovery_candidate']['points']for r in replays);assert all(r['stability']['points']==5 for r in replays)
(O/'score-analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
rows=[r for r in sensitivity if r['D']==20];table='\n'.join(f"|{r['case']}|{r['performance_delta_with_anchor']:+.4f}|{r['worst_loss_bound']:.4f}|{r['conservative_delta_without_resources']:+.4f}|{r['delta_if_resource_loses_one']:+.4f}|{r['delta_if_resource_loses_two']:+.4f}|"for r in rows)
freq=report['frequency_break_even'];small=report['observed_small_regressions'];extra=replays[1]['relaxed_extra_rmse_gain']
doc=f'''# v70：允许小幅退步后的评分取舍

结论：按公布的评分方式，v69 两份 C 校准记忆值得保留为研究候选；不能仅因 8 个小退步场景而否定。当前更重要的风险是适用漂移出现频率、资源效率排名，以及完整 SDK 中是否保持收益。尚不能确认上线必然增加正式分，也未修改提交版或启动试运行。

## 计分依据

采用用户在 2026-11-29 提供的组委会完整公告，原文保存在 `provided-scoring-rules.txt`。评分实现的 6 项既有公式测试全部通过。

只改变 C、A/B 不变时，平均性能项对总分的变化是：

`ΔP = 5 × [clip(平均G_C新) − clip(平均G_C旧)]`

每阶段 `ΔG = (旧RMSE − 新RMSE) / D_s`，其中 `D_s = 静态基线RMSE − 重训参考RMSE`。不是直接用 RMSE 百分比乘 15。真实隐藏阶段的 D_s、当前原始平均 G 和冻结对手效率未知，本报告不编造正式总分。

最差项看各阶段归一化 G 的最小值，而非简单最大 RMSE；C 原始最差 G 若仍为负，clip 后保持 0，小退步未必额外扣分。不能只因最大 RMSE 未变就断言最差项未变。

历史批次保持率是旧 RMSE / 最终 RMSE，保持率≥0.95即满分。因此旧批次整体 RMSE 上升至约 5.2632% 以内仍可满分。短寿命 RMSE/MAE 不是公告中的独立评分分项，但仍是风险诊断；不可把短寿命变化直接代入抗遗忘公式。

## 现有候选的小退步有多大

双记忆冻结检查中最大单场景 RMSE 上升 {regmax:.6f}；最大相对整体 RMSE 上升 {100*small['max_relative_rmse']:.4f}%，短寿命最大相对上升 {100*small['short_max_relative']:.4f}%。这些新扰动不是历史批次，不能直接当作抗遗忘数据。两条实际回放的最终历史回测按公式均为 C 包 5/5。

两条回放把每次模拟工况切换视为一次本地漂移事件，恢复项分别为旧/新 3.125/3.125、2.857143/2.857143，即没有新增恢复分。虽然 RMSE 下降，尚未跨过规则规定的恢复门槛。这些本地事件不等于平台冻结事件。

## 条件分值测算

下表仅作敏感性示例：假设每阶段 D=20，借用第四次正式运行 C 原始平均 G=0.655808 作为截断演示起点；A/B 不变，恢复与抗遗忘无增量，不计可能的最差项改善，并扣除由已观察小退步给出的保守最差损失上界。不是正式分预测，也不是当前原型的严格得分下界。

|样本方案|平均性能增分|最差项损失上界|资源分不变时净变化|资源掉1分|资源掉2分|
|---|---:|---:|---:|---:|---:|
{table}

sequence1/2 分别是含漂移回访的 9/8 阶段回放。frozen43 是偏重未学习扰动的 43 个冻结场景，真正已学漂移仅 2 个。三行代表不同场景构成，不能混作同一条隐藏流的分数。

公式中的截断必须保留：按示例起点，C 平均性能项最多再增加 `5×(1−0.655808)=1.72096` 分。若恢复、抗遗忘和最差项都没有新增分，资源掉 2 分便无法仅靠平均项补回；这是条件结论，不是对所有未来版本的普遍结论。

D=10/20/40 的完整敏感性表在 `score-analysis.json`。最差项损失上界为 `(5/3)×0.0524698/D_min`，只有真实各阶段 D_s≥指定 D_min 时才成立。参考间隔未知时不能把 0.0044 当作确定损失。

## 资源：预测慢 48% 不等于整场成本增加 48%

资源分按“收益/总成本”的冻结队伍排名分档；不是速度下降多少就扣多少分。总成本还包括所有 CPU 核秒、已结算 Token 和已释放标签。其他队伍效率与排名边界未知。

历史第四次正式运行报告 CPU 合计 {cpu:.6f} 秒、Token {tokens:,}，C 显示预测样本 9,687。仅作规模示例：将本地双记忆每条新增耗时套到这 9,687 条，约增加 {extra_cpu:.3f} CPU 秒；在忽略标签成本的历史成本分母下，仅预测部分约增加 {100*extra_cpu/3600/cost_floor:.4f}%。这未计新增拟合/验证、其他计费预测、SDK 开销或硬件差异，不能当作新版本平台成本实测。

新实验还记录了纯拟合及当前开发验证 CPU：两条放宽回放分别约 {replays[0]['relaxed_fit_cpu_seconds']:.3f}、{replays[1]['relaxed_fit_cpu_seconds']:.3f} 本机 CPU 秒，排除了历史回测与一致性检查。它们仅用于后续集成预算，不能直接与历史云端核秒相加后声称准确排名。

固定示例 D=20、沿用上述三包原始平均 G 时：第一/第二回放允许总成本分别增加约 {100*rows[0]['resource_benefit_relative_increase']:.2f}% / {100*rows[1]['resource_benefit_relative_increase']:.2f}% 而不降低原始效率；frozen43 场景构成只允许约 {100*rows[2]['resource_benefit_relative_increase']:.2f}%。这里资源收益使用未截断的 G，不能套用平均性能分的 clip。

## 出现频率的盈亏边界

现有两种已学漂移的平均 RMSE 收益约 {benefit:.4f}；其余场景平均损失约 {harm:.6f}。采用同样的 D=20 与线性混合假设：

- 资源分不变、并扣除上述保守最差损失，已学/适用漂移阶段占比约超过 {100*freq['at_D20_no_resource_loss']:.2f}% 即可抵消这些小退步。
- 若资源分掉 1 分，需要该占比约超过 {100*freq['at_D20_one_resource_point_loss']:.1f}%。

这是用当前两类收益构造的敏感性边界，不是隐藏流中漂移频率的估计。适用范围越窄，资源开销越需要压低。

## 放宽保护后的实际尝试

本轮把辅助 MAE、短寿命 RMSE/MAE 的开发集限制由零退步放宽到最多 0.5%，仍要求当前主指标 RMSE 明确降低。0.5% 是小规模探索阈值，不是官方规则。

第一条回放没有变化。第二条多接受 1 次更新，平均 RMSE 仅额外下降 {extra:.8f}；假设 D=20、平均项未封顶，最多约增加 {5*extra/20:.8f} 总分，封顶后可能为 0。第三份记忆需要额外判别与存储，未见值得承担的增量收益，所以不保留该额外更新，也不据此启动发布。

当前决定：接受双记忆已有小幅退步作为研究取舍，继续保留 C 校准方向；B 校准及 C 小头整体平均误差变差，不能因允许局部退步而变成合格候选。进入提交前仍需完整 SDK 的阶段得分输入、实测总成本与资源档位风险。
'''
(R/'docs/v70-小幅退步与评分收益取舍.md').write_text(doc)
print(json.dumps(dict(sensitivity_D20=rows,frequency=freq,historical_example=report['historical_scale_example'],relaxed_extra=extra),indent=2))
