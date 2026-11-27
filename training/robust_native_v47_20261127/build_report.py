import json
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_native_v47_20261127';s=json.loads((OUT/'summary.json').read_text());assert s['accuracy_ready'] and s['resource_ready']
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',21,29,12),('h',12,18,8),('body',9.5,14,7),('small',8,11,5),('cell',8.5,13,0)]};story=[]
def p(text,style='body'):story.append(Paragraph(text,styles[style]))
def table(rows,widths):
 t=Table([[Paragraph(str(v),styles['cell']) for v in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.extend([t,Spacer(1,10)])
p('v47 试运行提交说明','title');p('2026-11-27 · C 原始基线保护与恢复效率','h')
p('本轮针对 C 最差阶段落后于原始基线的问题进行修复，并保留此前漂移综合性能和资源优化。已完成公开数据准确性验证、真实 SDK 训练回放和容器检查。本文是本地验证证据，不是本次试运行或正式评测成绩。')
p('逐阶段对照原始基线','h');table([['验证集合','漂移平均 RMSE：v45 → v47','漂移最差 RMSE：v45 → v47','落后原始基线']]+[[label,f"{g['aggregate']['v45']['mean_rmse']:.4f} → {g['aggregate']['v47']['mean_rmse']:.4f}",f"{g['aggregate']['v45']['worst_rmse']:.4f} → {g['aggregate']['v47']['worst_rmse']:.4f}",f"0 / {g['cases']}"] for label,g in [('开发场景',s['evaluation']['linux-development-results.json']),('预设方向确认',s['evaluation']['linux-confirmation-results.json']),('最终新方向',s['evaluation']['portable-fresh-results.json'])]],[85,160,160,90])
p('共 437 个开发、181 个预设确认、121 个最终新方向场景，含 733 个漂移和 6 条正常工况检查。平均数仅统计漂移。新增方向使用 211073、223081、227087 三个种子，并包含按来源传感器精度取整的变体。最终新种子为 251117、257123。所有结果绑定同一 Linux 实际训练检查点 SHA-256。','small')
g=s['evaluation']['linux-development-results.json']['aggregate'];table([['正常工况','原始基线','v45','v47']]+[[label,f"{g['baseline']['clean'][key]:.4f}",f"{g['v45']['clean'][key]:.4f}",f"{g['v47']['clean'][key]:.4f}"] for label,key in [('RMSE','rmse'),('MAE','mae')]]+[['NASA 惩罚分',f"{g['baseline']['clean']['nasa_score']:.3g}",f"{g['v45']['clean']['nasa_score']:.3g}",f"{g['v47']['clean']['nasa_score']:.3g}"]],[110,128,128,129])
p('两组漂移的平均 NASA 惩罚分均下降；逐场景硬门槛是 RMSE 不劣于原始基线，不声称每个场景的每项指标都改善。较早一次确认误载旧候选的结果已剔除，最终检查点重新完成全部验证。','small')
p('修复机制','h');p('以来源训练数据和固定扰动课程拟合残差森林，覆盖原有支持域内的稀疏异常；强异常仍使用原始基线锚点及受约束残差。辅助输出使用来源目标分位数上限，控制极高预测的风险。新分支逐步启用，替代旧的两个补偿森林，继承神经网络和 Adam 状态继续真实更新。派生特征在训练和预测时统一保留九位小数，避免跨平台末位误差触发树分界跳变。')
p('预测只读取当前数值输入及固定模型，不使用样本 ID、设备 ID、阶段序号、时间顺序或查询批次统计。A/B 算法不变。参赛规划模型仍为 Qwen/Qwen3.8-27B，本轮未重新训练 Qwen，也没有新增付费模型调用。','small')
story.append(PageBreak());p('恢复、资源和交付验证','title');p('相同初始模型及漂移序列的 10 轮对照','h')
a=s['sdk']['resource-recovery-v45'];b=s['sdk']['robust-native-v47'];changes=s['sdk_changes_percent']
table([['指标','v45','v47','变化']]+[[label,f"{a[key]/scale:.3f}",f"{b[key]/scale:.3f}",f"{changes[key]:+.2f}%"] for label,key,scale in [('阶段平均 RMSE','mean_rmse',1),('最差 RMSE','worst_rmse',1),('训练 CPU / 秒','training_cpu',1),('两次恢复 CPU / 秒','recovery_cpu',1),('状态累计 / MB','state_bytes',1e6),('候选累计 / MB','candidate_bytes',1e6),('回放峰值内存 / MiB','peak_rss',1024**2)]],[185,105,105,100])
p('两次漂移都在首个适应轮恢复，轮数与上一版相同。首次初始化 CPU 略增；完整十轮 CPU、恢复 CPU、状态字节和峰值内存下降。规划器使用明确标记的确定性替身；计时为本地顺序对照，包含本地环境波动，不能换算为官方资源分。','small')
p('固定预测复用与验收','h');p('沿用 v45 的紧凑状态保存、B 保护网格和训练固定变换复用。新增缓存只复用固定辅助分支，按输入、固定权重和几何完整内容指纹区分，限制为 8 个视图 / 8 MiB。逐条服务不缓存。强异常跳过不会采用的预测分支。')
p('最终版本通过缓存与非缓存真实训练等价检查；另完成 Linux 十轮实际 SDK 训练回放。Mac 与 Linux 计时未混用。本机与 Linux 各 211 项测试通过，覆盖继承状态、真实更新、缓存失效、乱序与重复查询、模型重载和完整候选包声明。最终 Linux/amd64 镜像及独立候选包另行检查，确认 A/B 与原镜像一致。')
image=json.loads((OUT/'image-verification.json').read_text());guard=image['resource_guard'];p(f"C 含冻结和历史副本的有效权重数最大 {b['max_effective_parameters']:,}；额外保守计入唯一数字几何后最大 {guard['max_conservative_total']:,}，低于 100,000。检查点最大 {b['max_checkpoint_bytes']/1024**2:.3f} MiB，低于 16 MiB。镜像内不包含数据集、预存检查点或 API 密钥。",'small')
p('验证边界与提交绑定','h');p('公开验证样本已经反复参与开发。新扰动方向不是全新的带标签样本，也不能替代隐藏平台评测。本地通过仅说明这些场景未退化，不是对所有未来漂移的数学保证；不预测正式总分。')
p('模型：Qwen/Qwen3.8-27B · SDK：1.0.4<br/>镜像：ptr-harness:robust-native-v47-sdk104<br/>源码：artifacts/contest-abc-robust-native-v47<br/>证据：output/robust_native_v47_20261127<br/>授权范围：一次试运行；不启动正式评测。','small')
def footer(c,d):
 c.setFont('CJK',8);c.setFillColor(colors.HexColor('#6B7D8B'));c.drawString(50,25,'v47 · C 基线保护与恢复效率 · 本地证据不等于平台成绩');c.drawRightString(545,25,str(d.page))
dest=ROOT/'output/pdf/ptr-v47-trial-submission.pdf';SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer);print(dest)
