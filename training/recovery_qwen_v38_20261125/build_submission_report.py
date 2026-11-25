import json
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';r=json.loads((OUT/'summary.json').read_text());g=json.loads((OUT/'guard-verification.json').read_text());v=json.loads((OUT/'linux-verification.json').read_text());assert g['passed'] and v['passed'] and r['final_source_unchanged']
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',21,29,12),('h',12,18,8),('body',9.5,14,7),('small',8,11,5),('cell',8.5,13,0)]};story=[]
def p(t,s='body'):story.append(Paragraph(t,styles[s]))
def table(rows,widths):
 t=Table([[Paragraph(str(x),styles['cell']) for x in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.extend([t,Spacer(1,10)])
p('v38 正式评测提交说明','title');p('2026-11-25 · 真实 Qwen 规划修复','h')
p('最终版保留 v37 的预测与续训核心，明确切换到官方基础模型 Qwen/Qwen3.8-27B，并补清传感器校准路线的实际作用。额外的短寿命预测下限未通过渐变确认，已剔除。本文为本地证据，不是本次正式成绩。')
p('真实调用暴露并修复的问题','h')
table([['相同 B 路线请求','历史微调 Sampler','基础 Qwen'],['完成状态','重复输出直到截断','正常 JSON'],['输入 / 输出 Token','855 / 384','855 / 44'],['总 Token','1239','899']],[175,160,160])
p('相同请求的总 Token 减少 27.4%，输出减少 88.5%；不推算全任务费用。微调模型两次采样均截断；基础模型五次路线回答正常。切换是经实测后的显式版本变更，没有自动模型回退，也没有重新微调。')
p('基础模型原先把校准当作极小学习率的普通训练，连续选择 risk_continue、energy_continue，B MAE 留在 511.267。新增说明明确：校准修改来源统计估计的输入尺度，微小学习率仅作用于继承网络；同时建议优先探测该路线。候选集合、训练参数与验证保护不变，不强制替换模型决策。')
live=r['live_recovery'];table([['说明修复后，实际 SDK 训练','更新前','更新后'],['B MAE',f"{live['before']['mae']:.5f}",f"{live['after']['mae']:.5f}"],['B RMSE',f"{live['before']['rmse']:.5f}",f"{live['after']['rmse']:.5f}"],['0-30 分钟 MAE',f"{live['short_before']['mae']:.5f}",f"{live['short_after']['mae']:.5f}"],['0-30 分钟 RMSE',f"{live['short_before']['rmse']:.5f}",f"{live['short_after']['rmse']:.5f}"]],[235,130,130])
p('Qwen 正确选中 sensor_recalibration 后，实际更新继承网络并通过原短寿命 3% 门槛。训练重放仅使用逐字匹配请求的已保存真实回答，没有新增付费请求。改善来自有效路线被选中，不宣称预测算法比 v37 更准。强变化 MAE130.285 仍未恢复至原输入109.771。','small')
q=r['qwen'];p(f"本轮共 {q['actual_sampling_requests']} 次真实采样，输入 {q['input_tokens']}、输出 {q['output_tokens']} Token；另一次本地分词类型错误发生在发送前。保守预留 {q['reserved_cny']:.4f} 元，不是实际账单。调用关联标识属于本地适配器，不是赛事平台回执。",'small')
story.append(PageBreak());p('验证、资源与研究边界','title')
p('失败研究如实保留','h')
p('额外下限候选在开发场景中改善误差，但冻结后两组新变换参数、三种工况的确认中失败：B 第二组渐变最差 MAE137.339→303.071。新旧共240轮离线真实续训结果全部保留，按预先设定的无回退规则剔除整个候选。最终 stage_recovery.py 与 v37 字节相同。')
p('最终版本验收','h')
p('本机与 Linux/amd64 各161项测试通过。三任务各从官方初始检查点完成10轮真实 SDK 训练回放；逐轮指标、最终权重、Adam、缩放器与元数据均与 v37 相同。以上使用明确标识的第一可执行路线规划替身，用于隔离训练实现，不冒充真实 Qwen 效果。')
p('原分布25,972条及混合工况25,972条逐条预测通过；另验证重排、重复、独立候选包路径和缺失检查点拒绝。容器断网、只读、1 CPU。原分布预测逐位一致；历史工况均在5%保护内，未声称保持率处处精确100%。最大有效参数 A34,418、B76,650、C94,610，含冻结副本；文件及展开大小均低于16 MiB。官方SDK1.0.4未修改。')
p('最终 v38 与 v37 顺序配对资源测量','h')
table([['每任务10轮','CPU 秒：v37 → v38','上传 MB：v37 → v38']]+[[k,f"{x['old']['cpu_seconds']:.2f} → {x['new']['cpu_seconds']:.2f}",f"{x['old']['uploaded_bytes']/1e6:.3f} → {x['new']['uploaded_bytes']/1e6:.3f}"] for k,x in r['resource'].items()],[95,200,200])
p('相同数据、工况和模拟规划器，逐轮精度一致；MB 为十进制累计上传字节。预测训练核心不变，不把小幅耗时波动解释为加速；上下文与包体变化已计入测量。真实模型延迟、Token 和正式资源分另行计算。','small')
p('已知限制与提交绑定','h')
p('真实 Qwen 实验只覆盖 B 上下文，五条有效基础模型回答不保证所有未来 A/B/C 决策。公开数据反复用于开发，新变换不是独立测试集。历史校准最多三个加当前分支，强 B 完整恢复仍未达标。没有官方全标签重训上界与评分映射，不估算35分成绩。')
p('正式模型：Qwen/Qwen3.8-27B（官方基础模型）<br/>镜像：ptr-harness:recovery-qwen-v38-sdk104<br/>源码：artifacts/contest-abc-recovery-qwen-v38<br/>证据：output/recovery_qwen_v38_20261125<br/>本次仅授权一次正式运行；实际运行 ID 和状态以提交回执为准。','small')
def footer(c,d):
 c.setFont('CJK',8);c.setFillColor(colors.HexColor('#6B7D8B'));c.drawString(50,25,'v38 · 真实 Qwen 规划修复 · 本地证据不等于正式成绩');c.drawRightString(545,25,str(d.page))
dest=ROOT/'output/pdf/ptr-v38-submission.pdf';SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer);print(dest)
