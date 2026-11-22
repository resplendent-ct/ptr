from common import *
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
s=read(OUT/'submission-selection.json');verification=read(OUT/'linux-verification.json');assert verification['passed']
dest=ROOT/'output/pdf/ptr-v26-submission.pdf';pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',21,29,12),('h',12,18,8),('body',9.5,15,8),('small',8,12,6),('cell',8.5,13,0)]};story=[]
def p(t,style='body'):story.append(Paragraph(t,styles[style]))
def table(rows,widths):
 t=Table([[Paragraph(str(v),styles['cell']) for v in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.extend([t,Spacer(1,12)])
p('v26 试运行提交说明','title');p('2026-11-22 · A / B / C 工业模型真实续训','h')
p('本次提交采用三次复验通过的 A、B 改进与已确认的 C 补偿方案。用户已授权按当前成果发起一次试运行。下列数字来自本地开发数据；本文件不宣称获得了新的平台隐藏成绩。')
a=s['selected']['A']['report'];b=s['selected']['B']['report']['overall'];c=s['selected']['C']['report']['overall']
table([['任务 / 指标','前一版本 v25','本次选中结果'],['A / Batch10 准确率','85.3056%',f"{a['batch10']['accuracy']*100:.4f}%"],['A / 累计验证准确率','98.2190%',f"{a['validation']['accuracy']*100:.4f}%"],['B / MAE（分钟）','147.475479',f"{b['mae']:.6f}"],['B / RMSE（分钟）','188.073115',f"{b['rmse']:.6f}"],['C / RMSE（循环）','46.350287',f"{c['rmse']:.6f}（保留）"],['C / MAE（循环）','32.326585',f"{c['mae']:.6f}（保留）"]],[190,145,160])
p('选择依据与未采用结果','h')
p('A：在类别专属的源数据残差特征上训练五组两类判别器，并按源数据数值域交叉拟合。新分支初始影响为零，经过 8 个继承训练周期渐进启用。42、43、44 三个种子的 Batch10 准确率均为 91.5833%，累计验证准确率和 Macro-F1 均未退步。')
p('B：加入源数据核回归和高频能量专家，保留已有分位树的混合强度。三个种子的 MAE 为 123.9559、123.9887、123.9973；RMSE 为约 172.7。整体误差与短寿命保护条件均通过。更低的样条／支持域初筛结果未完成同等级复验，本次不采用。')
p('C：沿用 v25 的有限幅度残差／分位数补偿。新的分组原型方案依赖平台未提供的设备分组；匿名原型方案至少一个随机种子未通过原有保护条件，故不激活。不能把这些研究数字作为本次提交效果。')
p('泛化边界','h')
p('A 的 Batch10 已多次用于开发比较，不再是独立留出集；所有拟合仍排除其数据。B 只有 3 根验证轴承，C 的已确认增益很小。平台提供的数据投影与本地模拟不同，因此三种子复验不能保证隐藏集复现。A 隐藏准确率 90% 与 B 隐藏 MAE 100 的目标仍未验证。')
p('最新已核实的平台结果仍为 v22：A 准确率 80.2702%；B MAE 135.869334、RMSE 176.7292 分钟；C MAE 37.756109、RMSE 54.037804 循环。','small')
story.append(PageBreak())
p('运行约束与提交证据','title')
p('保留官方父检查点的真实续训','h')
p('新增分支在不改变父模型预测的状态下迁入。原网络参数、Adam 一阶／二阶状态和归一化参数均保留；每轮仍发生原网络参数更新。候选仅在同一当前验证投影上优于父模型时晋级，失败时保留父模型。')
table([['任务','实际 Linux 训练路线','训练 / 选中周期','参数量']]+[[k,verification['training'][k]['route'],f"{verification['training'][k]['epochs']} / {verification['training'][k]['best_epoch']}",f"{s['selected'][k]['parameters']:,}"] for k in ['A','B','C']],[40,265,95,95])
p('十轮内的训练安排','h')
p('A 保留扩容、两类适配和分类边界阶段，在源数据达到 2,800 条且每类至少 24 条时进入新判别器训练。B 保留前四轮受控路线，再依次进入分位树与新能量融合。C 沿用已确认的工况建模与补偿路线。所有新头仅拟合当轮平台源数据。')
p('核验结果','h')
p('85 项自动化测试通过，覆盖零影响迁移、父参数与优化器继承、保存恢复、无效状态拒绝、混合梯度及单条／乱序预测一致性。A、B、C 均通过真实 Linux/amd64 SDK 训练入口；选中指标与本地参考一致，并验证了旧网络的实际参数更新。')
p('三类独立文件布局均通过预测检查，缺失声明文件时按约定失败。测试容器禁止外网、只读运行，预测仅读取声明产物。规划模型回执为本地模拟，本地检查不消耗平台试运行或付费模型调用。')
p('源码、镜像与数据范围','h')
p('采用原官方 SDK 1.0.4 与 workspace-v2 协议，Linux/amd64 镜像。镜像仅包含代码、固定依赖和 SDK，不包含原始训练数据、本地研究权重、凭据或答案表。推理只读取当前样本数值，不使用样本身份、设备编号、查询历史、输入顺序或其他查询样本。')
p('源码归档保留已采用与未采用实验的证据。选中检查点、直接父检查点和原始数据不随提交源码上传；本地复核材料单独保存。镜像、源码和文档的 SHA-256 以及平台回执将写入交付清单。')
p('提交范围：一个新作品版本、一次试运行。不会选择正式版本或启动正式评测。','h')
def footer(canvas,doc):
 canvas.setFont('CJK',8);canvas.setFillColor(colors.HexColor('#6B7D8B'));canvas.drawString(50,25,'v26 · 本地开发结果与提交说明 · 隐藏成绩以平台报告为准');canvas.drawRightString(545,25,str(doc.page))
SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
print(dest)
