import json
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
R=Path(__file__).resolve().parents[2];q=json.loads((R/'output/c_speed_v49_20261127/qualification.json').read_text())
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
st={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',20,27,10),('h',11.5,17,6),('body',9.2,13.5,6),('small',8,11,5),('cell',8.5,12,0)]};story=[]
def p(t,k='body'):story.append(Paragraph(t,st[k]))
def table(rows,widths):
 t=Table([[Paragraph(str(v),st['cell']) for v in row] for row in rows],colWidths=widths,repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([t,Spacer(1,8)])
p('v49 试运行作品说明','title');p('2026-11-28 · C 训练提速与来源残差精炼','h')
p('本次提交保留 A/B 既有算法，优化 C 的训练、存储和逐条预测。目标是在 v47 汇总质量指标不退化的前提下，达到 v38 的训练速度。以下为公开数据本地证据，不是本次平台成绩。规划模型绑定 Qwen/Qwen3.8-27B，协议 SDK 1.0.4。')
p('实现与真实训练','h');p('C 使用 192 棵残差树及 23 轮继承神经网络训练，并在来源训练样本上进行两遍叶值残差精炼。验证集只决定是否接收更新，不用于拟合叶值。网络继续真实更新，继承权重、Adam 与归一化状态。共享相同特征直方图、原地样本置换、编译 Adam 和树计算、受限临时数组及纯数值检查点共同减少资源消耗。')
p('预测仅使用当前数值输入和固定模型，不使用样本 ID、设备 ID、阶段序号、时间顺序或查询批次统计。镜像不包含预存模型、数据集或 API 密钥。','small')
p('同机十轮实际 SDK 回放','h');a=q['native_training']['v38'];b=q['native_training']['candidate']
table([['指标','v38','v49']]+[[label,f'{a[key]:.3f}',f'{b[key]:.3f}'] for label,key in [('首轮训练 CPU / 秒','first_cpu_seconds'),('十轮训练 CPU / 秒','total_cpu_seconds'),('十轮总耗时 / 秒','total_wall_seconds')]], [225,135,135])
p('十轮 CPU 降低 32.4%，总耗时降低 35.3%。最终观测峰值内存 1.973 GB，低于 v47 对照的 1.995 GB；候选传输、状态、上下文字节、参数与检查点大小均不超过该对照。连续预测的均值、中位数及 p95 均更快。首轮冷启动中位数增加约 1.8 毫秒，此差异已获用户接受。计时为本机结果，不能换算为官方资源分。','small')
p('质量、可移植性与边界','h');p('本机与 Linux 各十轮回放中，正常、漂移、历史和短寿命指标均不差于 v47。739 个已检查公开扰动场景均满足原始基线 RMSE 门槛，三项指标均值改善、最坏值持平。另有预先固定的 144 个新扰动场景，两种运行环境下 RMSE、MAE、NASA 的均值和最坏值也均不差于 v47。')
p('不声称逐场景全面优于 v47：144 个新场景中有 12 个 RMSE 更高，其中 4 个稀疏偏移场景不及原始基线；v47 同样在这 4 个场景失败。新扰动仍基于公开样本，不能代替隐藏评测。本地规划器为明确标记的确定性替身，本轮优化未新增付费规划调用。','small')
p('本机、Linux 各 239 项测试通过；隔离候选包、乱序和重复请求、独立指定检查点均通过。A/B 与原版输出一致。保守计入几何与历史副本后的参数总数为 58,742，低于 100,000。')
p('提交绑定','h');p('镜像：ptr-harness:c-speed-v49-sdk104<br/>源码：artifacts/contest-abc-c-speed-v49<br/>完整证据：output/c_speed_v49_20261127/qualification.json<br/>本次授权：一次试运行；不启动正式评测。','small')
def footer(c,d):
 c.setFont('CJK',8);c.setFillColor(colors.HexColor('#6B7D8B'));c.drawString(50,24,'v49 · 本地验证记录 · 平台结果另行核对');c.drawRightString(545,24,str(d.page))
dest=R/'output/pdf/ptr-v49-trial-submission.pdf';SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=38,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer);print(dest)
