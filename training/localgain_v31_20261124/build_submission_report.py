"""Generate a factual two-page formal-submission document from verified evidence."""
import json
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/localgain_v31_20261124'
v=json.loads((OUT/'linux-verification.json').read_text());assert v['passed']
assert json.loads((ROOT/'output/adaptive_v30_20261124/c-continuation-equivalence.json').read_text())['passed']
assert json.loads((ROOT/'output/adaptive_v30_20261124/replay/report.json').read_text())['passed']
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',21,29,12),('h',12,18,8),('body',9.5,14,7),('small',8,11,5),('cell',8.5,13,0)]}
story=[]
def p(t,s='body'):story.append(Paragraph(t,styles[s]))
def table(rows,widths):
 t=Table([[Paragraph(str(x),styles['cell']) for x in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.extend([t,Spacer(1,12)])
p('v31 正式评测提交说明','title')
p('2026-11-24 · 本地精度改善与自主实验反馈','h')
p('本版在同一公开开发集上确认 A、B 精度改善，C 保留原检查点及 v30 的计算加速。A、B 各使用训练种子 42／43／44 复验。目标仍是 A 准确率 90%、B MAE 100 分钟、C MAE 约 32 循环；B 尚未达到 100，v31 尚无平台隐藏成绩。')
p('同一父模型、同一验证集的本地结果','h')
table([['任务','原参考','选定结果'],['A 准确率／Macro-F1','97.5884%／0.955562','97.7492%／0.958149'],['B MAE／RMSE，分钟','123.9559／172.7352','119.2647／164.6135'],['C MAE／RMSE，循环','32.3266／46.3503','完全不变'],['C NASA 分数','6.7337×10^9','完全不变']],[115,190,190])
p('以上来自已重复使用的公开开发数据，不能等同赛事隐藏集。A 三个种子的准确率均为 97.7492%；B 的 MAE 为 119.26463 至 119.26465。选定 seed42 作为统一复现参考，不按微小种子差异择优。','small')
p('A：避免过早停止有用的续训','h')
p('引入有界 18 轮的锚定续训路线，保留既有混合分支日程，网络与 Adam 继续更新。原六轮耐心值会让两个种子在改善出现前停止；18 轮窗口下，三个种子都改善准确率及 Macro-F1。历史已披露 Batch10 的准确率从 91.58% 升至 91.72% 至 91.75%，仅作为额外诊断，不作为独立测试成绩。')
p('B：小型源数据能量校正分支','h')
p('使用六个固定数值统计特征的对数二次项，共 28 个系数；仅在当前源数据中拟合长寿命样本。新分支以零影响状态迁入，每轮既更新继承网络，也进行有监督的阻尼岭回归更新。影响逐步增加至最多 25%，通过整体 MAE／RMSE 及短寿命保护才推广。三个训练种子的改善一致。')
p('C：不放宽三项指标保护','h')
p('本轮试过续训学习率、鲁棒损失、补偿日程、核残差和树残差等方案。即使 MAE 降到 32.11，因 RMSE 上升约 0.054%，也按用户要求拒绝。最终本地 C 检查点与既有参考逐字节相同；新 C 优化必须同时保护 MAE、RMSE、NASA。既有初始参考复现阶段的明确规则延续原版。')
story.append(PageBreak())
p('Harness 闭环与运行验证','title')
p('诊断、方案选择、反馈与保留父模型','h')
p('每轮测量公开训练／验证特征分布变化，将诊断、父模型误差和各路线的收益／耗时交给绑定 Qwen 规划。按实测失败率和单位时间收益排序；同父模型、数据和方案的已完成实验不重复，两次失败的部分探测暂缓，输入变化后重新开放。候选在当前同一公开投影上比较，保存并重新加载核验，不通过则沿用父模型。')
p('成熟 C 的单次训练分配上限 120 秒，失败后可降至 90 秒；计时覆盖准备和迁移。单次准备操作和单个训练轮次不能中途抢占，因此是软预算。规划上下文只保留紧凑证据，去掉嵌套回执及原始样本。本次改进的是策略记忆与资源分配，没有再次训练 Qwen 权重。')
p('C 提速保持数值与训练状态','h')
p('大批量树计算使用固定版本数值遍历，保持原累加顺序；冻结补偿分支使用最多两组、8 MiB 的内容缓存，几何缓存上限 32 MiB。网络主干输出、可训练权重与补偿强度实时计算，单条推理不依赖历史查询。C 同一完整公开数据续训两轮，本机剖析耗时 33.73→7.53 秒，所有参数、Adam 数组及元数据完全相等。')
p('最终容器接口验收','h')
table([['任务','公开验证样本数','完整逐条接口耗时']]+[[k,f"{q['full']['rows']:,}",f"{q['full']['wall_seconds']:.2f} 秒"] for k,q in v['cli'].items()],[55,210,230])
p('Linux/amd64，限制 1 CPU／4 GiB、禁用网络；每发送一条请求就核验返回结果，再发送下一条。覆盖全部 25,972 条样本、逆序与重复请求、独立候选包的不同路径，以及缺失检查点的正确失败。98 项单元测试在本机和比赛容器中均通过。训练提速与接口耗时测试环境不同，不能直接推算赛事总耗时。','small')
p('复现与数据边界','h')
p('源码：artifacts/contest-abc-localgain-v31<br/>研究脚本：training/localgain_v31_20261124<br/>本地证据：output/localgain_v31_20261124<br/>镜像：ptr-harness:localgain-v31-sdk104，单一 Linux/amd64 归档。源码固定到 Git 提交；归档与源码摘要另记交付清单。','small')
p('官方 SDK 1.0.4 未改动。镜像不含数据、研究权重、凭据或标签表；每轮从平台指定父模型续训，本地选定检查点只用于验收。推理仅使用当前数值输入，不使用样本 ID、设备编号、次序或查询群体统计。A、B 新路线均保留继承网络、归一化及优化器状态。')
p('沿用 Sampler：trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118。本次提交一次正式评测，实际隐藏成绩、总耗时及 Token 消耗以平台报告为准。','small')
def footer(c,d):
 c.setFont('CJK',8);c.setFillColor(colors.HexColor('#6B7D8B'));c.drawString(50,25,'v31 · 本地 A/B 改善与 C 等价提速 · 正式成绩以平台报告为准');c.drawRightString(545,25,str(d.page))
dest=ROOT/'output/pdf/ptr-v31-submission.pdf'
SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
print(dest)
