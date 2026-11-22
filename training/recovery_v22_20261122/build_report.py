"""Chinese comparison report built only from recorded experiment outcomes."""
from pathlib import Path
import json
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Drawing,Line,Rect,String
from reportlab.graphics import renderPDF

R=Path(__file__).resolve().parents[2];O=R/'output/recovery_v22_20261122';P=R/'output/pdf/ptr-v22-comparison-report.pdf';P.parent.mkdir(exist_ok=True)
D=json.loads((O/'report-data.json').read_text());B=D['comparisons']['B'];A=D['comparisons']['A-damped'];C=D['comparisons']['C']
font='/System/Library/Fonts/Supplemental/Arial Unicode.ttf';pdfmetrics.registerFont(TTFont('CJK',font))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=s,leading=l,textColor=colors.HexColor('#203347'),spaceAfter=gap,wordWrap='CJK') for k,s,l,gap in [('title',22,29,15),('h',13,20,9),('body',9.5,15,9),('small',8,12,6),('cell',8,11,0)]}
story=[]
def p(t,k='body'):story.append(Paragraph(t,styles[k]))
def table(rows,widths,small=False):
    data=[[Paragraph(str(v),styles['cell']) for v in row] for row in rows]
    t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eef5')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#54769a')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d5dce3')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),4 if small else 7),('BOTTOMPADDING',(0,0),(-1,-1),4 if small else 7)]))
    story.append(t);story.append(Spacer(1,10))
def page():story.append(PageBreak())
def pct(x):return f'{100*x:.2f}%'
def n(x):return f'{x:.3f}'
best=A['confirmation'][0];base=A['parent'];agg=B['aggregate']

arms=['B0','B4_10','B4_20'];means=[agg[a]['means']['rmse'] for a in arms];sd=[agg[a]['stds']['rmse'] for a in arms]
chart=Drawing(495,175);left=65;scale=330/270
chart.add(String(0,161,'B：三种子均值与样本标准差',fontName='CJK',fontSize=10,fillColor=colors.HexColor('#203347')))
for tick in range(0,251,50):
    x=left+tick*scale;chart.add(Line(x,35,x,143,strokeColor=colors.HexColor('#e4eaf0'),strokeWidth=.5));chart.add(String(x,22,str(tick),fontName='CJK',fontSize=8,textAnchor='middle'))
for i,(arm,value,std) in enumerate(zip(arms,means,sd)):
    y=125-i*35;chart.add(String(0,y-3,arm,fontName='CJK',fontSize=10))
    chart.add(Rect(left,y-9,value*scale,18,fillColor=colors.HexColor(['#BBC5D0','#84A4BE','#2A7D72'][i]),strokeColor=None))
    lo=left+(value-std)*scale;hi=left+(value+std)*scale
    chart.add(Line(lo,y,hi,y,strokeColor=colors.HexColor('#203347'),strokeWidth=1))
    for x in [lo,hi]:chart.add(Line(x,y-4,x,y+4,strokeColor=colors.HexColor('#203347'),strokeWidth=1))
    chart.add(String(hi+6,y-3,f'{value:.2f} ± {std:.2f}',fontName='CJK',fontSize=8))
chart.add(String(230,3,'RMSE（分钟）',fontName='CJK',fontSize=9,textAnchor='middle'))
renderPDF.drawToFile(chart,str(O/'B-seed-comparison.pdf'))

p('A / B / C 训练对比报告','title')
p('2026-11-22　v22　源数据训练与本地验证','h')
p('B 五组对照及三种子复核已完成。A 获得小幅开发集改进，C 的八组新方案没有通过联合门槛。<b>A 隐藏集准确率 ≥90% 尚未达成验收，本轮没有新增隐藏评测。</b>')
table([['任务与口径','原结果','本轮结果','结论'],
 ['B 三种子 RMSE / 分钟',n(agg['B0']['means']['rmse']),n(agg['B4_20']['means']['rmse']),'相对旧路线 B0 下降 12.18%'],
 ['B 三种子 MAE / 分钟',n(agg['B0']['means']['mae']),n(agg['B4_20']['means']['mae']),'相对 B0 下降 10.45%'],
 ['A Batch3-6 开发准确率',pct(base['temporal']['accuracy']),pct(best['metrics']['temporal']['accuracy']),'研究候选增加 0.45 个百分点'],
 ['A 10轮流程开发准确率',pct(base['temporal']['accuracy']),pct(D['replays']['A']['local_temporal_development']['accuracy']),'流程选中不同候选，不能混用'],
 ['C 本地 RMSE / 循环',n(C['parent']['overall']['rmse']),n(C['parent']['overall']['rmse']),'保留父模型']],[160,80,80,175])
story.append(chart);story.append(Spacer(1,10))
p('完成量与范围','h')
p('研究实验共 62 条训练记录、2,026 个实际 epoch：A 为 24 条 / 752 epoch；B 为 30 个阶段 / 1,162 epoch；C 为 8 条 / 112 epoch。另做 A/B/C 各 10 轮流程复现，共 536 epoch；最终容器训练检查另计 189 epoch。所有研究训练均保存参数更新证据。')
p('最近一次平台隐藏成绩仍为 A 准确率 80.0655%、B RMSE 197.631。旧平台 B RMSE 132.380 的恢复目标也未得到新隐藏集验证。图表里的本地 B0 是旧路线控制组，不能把其分数等同于旧平台隐藏分数。','small')
page()

p('1　B：总体误差与局部损害','title')
p('使用同一官方起点、同一前两阶段和固定验证划分。7,032 条训练来自 9 根轴承；1,679 条验证来自另外 3 根轴承，设备完全隔离。这是一个固定的分组留出划分，不是多折交叉验证。')
table([['组别','改动','RMSE','MAE','0-30 分钟 RMSE','等权轴承 RMSE']]+[[r['arm'],{'B0':'旧路线，无新增残差','B1':'最新路线，复现 L2 回落','B2':'固定残差 L2 与学习率','B3':'B2 加 3% 短寿命保护','B4_10':'10 特征 + 120 分钟限幅','B4_20':'20 特征 + 120 分钟限幅'}[r['arm']],n(r['metrics']['overall']['rmse']),n(r['metrics']['overall']['mae']),n(r['metrics']['life_ranges'][0]['rmse']),n(r['metrics']['macro_group_rmse'])] for r in B['screen']],[58,151,65,65,78,78],True)
p('以上是 seed 42，误差单位均为分钟。B2 的整体 RMSE 最低，但它把 Bearing2_4 的 RMSE 从 B1 的 24.559 增至 150.425。按全部样本加权的总分会掩盖这类变化，因此没有直接采用 B2。')
table([['组别','Bearing1_4 (122 条)','Bearing2_4 (42 条)','Bearing3_4 (1,515 条)']]+[[r['arm']]+[n(v['rmse']) for v in r['metrics']['by_group'].values()] for r in B['screen']],[75,140,140,140],True)
table([['三种子方案','RMSE 均值 ± 标准差','MAE 均值 ± 标准差','等权轴承 RMSE']]+[[a,f"{agg[a]['means']['rmse']:.3f} ± {agg[a]['stds']['rmse']:.3f}",f"{agg[a]['means']['mae']:.3f} ± {agg[a]['stds']['mae']:.3f}",n(agg[a]['macro_group_rmse'])] for a in arms],[90,150,150,105],True)
p('选择 B4_20。相对最新路线 B1，seed 42 的整体 RMSE 仅从 198.786 降至 198.707，收益主要体现在短寿命段及设备间更均衡的误差。它不是所有指标都最好：最大单点高估为 1,048.073 分钟，高于 B1 的 851.120 分钟。')
p('B4 的 10/20 特征使用相同限幅，可比较容量差异；B4 相对 B3 同时改变容量和限幅，因此不能把收益全部归因于某一个因素。三种子标准差只反映训练随机性，不是隐藏分布的置信区间。','small')
page()

p('2　A：小幅改进，仍有弱批次','title')
p('先完成 6 组固定终点/早停续训，再完成 8 组分类分支结构对照、6 组温和更新及 4 次额外种子复核。全部拟合只使用 Batch1 的 445 条；Batch2 的 1,244 条和 Batch3-6 的 4,244 条已反复参与开发选择。Batch7-10 未评测。')
rows=[['方案（seed 42）','Batch2 准确率','Batch3-6 准确率','Batch3-6 F1','保留']]
for group in ['A-structural','A-damped']:
 for r in D['comparisons'][group]['screen']:
    rows.append([r['id'],pct(r['metrics']['old']['accuracy']),pct(r['metrics']['temporal']['accuracy']),f"{r['metrics']['temporal']['macro_f1']:.6f}",'通过' if r['passed'] else '未通过'])
table(rows,[145,92,98,95,65],True)
p('6 组常规续训均未晋升，保留 90.57% 的父模型。结构方案 C=100 的开发准确率达到 91.89%，但旧公开集多错 1 条、Macro-F1 退步，因此未采用。温和 C=100、4 epoch 的候选达到 91.02%，比父模型多判对 19 条；三个种子均通过本地保留条件。')
table([['批次','父模型准确率','研究候选准确率','候选 Macro-F1']]+[[b,pct(base['by_batch'][b]['accuracy']),pct(m['accuracy']),f"{m['macro_f1']:.6f}"] for b,m in best['metrics']['by_batch'].items()],[80,135,140,140],True)
p('Batch5 从 77.66% 降至 75.63%，其中 20 条氨气全部判断错误；Batch6 的 29 条乙醛只判对 5 条。整体达到开发集 91% 不表示每批、每类都可靠。分批 F1 固定包含全部 6 类，因此没有该类样本的批次也可能有较低的宏平均 F1。','small')
p('实际 10 轮流程需要公开验证指标改善。C=100、4 epoch 与父模型公开指标相同，不能晋升；流程改用 C=50 路线，最终开发准确率为 90.76%、Macro-F1 0.882237。研究候选 91.02% 和流程结果 90.76% 必须分别报告。','small')
page()

p('3　C：记录失败，保留参考模型','title')
p('113,089 条训练和 23,049 条验证按发动机隔离。新增对照测试稳定的非对称 Huber 损失、工况均衡、更小学习率及去掉噪声/dropout。只要 RMSE、MAE、原始 NASA 总分未同时满足门槛，就不替换父模型。')
table([['方案','最佳尝试 epoch','尝试 RMSE','对应 MAE','对应 NASA 总分']]+[[r['id'],r['best_attempt']['epoch'],n(r['best_attempt']['metrics']['rmse']),n(r['best_attempt']['metrics']['mae']),f"{r['best_attempt']['metrics']['nasa_score']:.3e}"] for r in D['c_results']],[155,85,80,80,95],True)
table([['最终保留模型','RMSE / 循环','MAE / 循环','NASA 总分'],['v21 参考父模型',n(C['parent']['overall']['rmse']),n(C['parent']['overall']['mae']),f"{C['parent']['overall']['nasa_score']:.3e}"]],[155,110,110,120],True)
p('C2 的后期端点虽然降低了 NASA 总分，但 RMSE 增大；其他方案中也出现 MAE 下降、RMSE 或 NASA 上升的取舍。全部八组均未获得晋升，不能宣称 C 本轮取得净改进。')
source=C['screen'][0]
table([['验证子集','样本数','参考 RMSE','参考 MAE','参考 NASA 总分']]+[[name,m['overall']['rows'],n(m['overall']['rmse']),n(m['overall']['mae']),f"{m['overall']['nasa_score']:.3e}"] for name,m in source['by_subset'].items()],[80,80,100,100,135],True)
p('NASA 指标的执行阶段','h')
p('测试发现：如果从官方原始起点就强制 NASA 不退步，会改选 RMSE 46.697、MAE 32.982 的模型，虽然 NASA 更低，却损害已建立参考模型的 RMSE/MAE。因此最终流程先按 v21 原规则复现参考模型，再对后续新优化执行 NASA 保护。这个参考重建阶段有显式记录，不算本轮新增改进。')
p('NASA 评测仍使用原始指数公式：预测偏高的误差按 exp(error/10)-1，预测偏低按 exp(-error/13)-1，逐样本求和。只在训练损失中使用有界导数，未裁剪评测分数。不同样本数上的 NASA 总分不能直接横向比较。','small')
page()

p('4　代码、验证与后续验收','title')
table([['实现项','本轮行为'],['B 分支配置','残差学习率固定 0.003、L2 固定 0.003；20 个基础特征形成 231 项；平滑限幅 120 分钟。'],['B 路线与晋升','前四轮固定为 log_physics、clean_polish、physical_residual、log_physics。残差路线的 0-30 分钟 RMSE 不得比当轮父模型恶化超过 3%。'],['A 候选选择','准确率优先；Macro-F1 不得退步，准确率相同时用 Macro-F1 区分。字典扩充仅使用当前训练输入，新增系数从零开始。'],['C 保护','建立已有参考后，后续候选必须改善 RMSE，同时保持 MAE 与原始 NASA 总分不退步。'],['数据边界','保留旧参数与 Adam 状态；所有新增预处理仅拟合训练侧；无匿名 ID 设备推断；未读取封存批次。']],[120,375])
table([['验证','结果'],['新增数值梯度、限幅、续训、路线测试','6 项通过'],['父模型、候选产物、分组、回执与策略回归','26 项通过'],['正式 SDK 训练入口','A 64、B 64、C 61 个真实 epoch；宿主与模型响应均模拟'],['最终产物独立预测','三种路径布局通过；缺失检查点拒绝；逐行请求及时输出'],['资源条件','Linux/amd64；2 CPU、4 GiB；无网络、只读根目录'],['Excel','8 个工作表，2,026 行研究 epoch；均值公式修改输入后更新、还原与重新计算通过']],[200,295],True)
p('追踪与材料','h')
for key in 'ABC':
    rp=O/'swanlab'/key/'receipt.json';vp=O/'swanlab'/key/'verification.json'
    if rp.exists():
        r=json.loads(rp.read_text());p(f"{key} SwanLab：{r['url']}"+('（已回读核验）' if vp.exists() else '（上传完成，核验状态见最终回执）'),'small')
p('表格包含 B 六个对照子组、全部种子记录、A/C 所有实验、设备与批次分项、训练轨迹和完整参数。源代码位于 artifacts/contest-abc-recovery-v22；驱动与证据分别位于 training/recovery_v22_20261122 和 output/recovery_v22_20261122。','small')
p('仍未完成的目标','h')
p('A 平台隐藏准确率至少 90%，以及 B 隐藏误差恢复到 RMSE ≤132.38、MAE ≤100.80，均需固定候选后的新平台盲评才能确认。本轮没有新增试运行，也没有额外付费 Qwen 调用。现有开发集被多次使用，不能用其分数替代隐藏评测。')

def footer(canvas,doc):
    canvas.setFont('CJK',8);canvas.setFillColor(colors.HexColor('#6C7F91'));canvas.drawString(50,27,'ptr / v22 / 本地实验与平台隐藏成绩分别报告');canvas.drawRightString(545,27,str(doc.page))
SimpleDocTemplate(str(P),pagesize=(595,842),leftMargin=50,rightMargin=50,topMargin=44,bottomMargin=48,title='A B C 五组对照与优化结果',author='ptr').build(story,onFirstPage=footer,onLaterPages=footer)
print(P)
