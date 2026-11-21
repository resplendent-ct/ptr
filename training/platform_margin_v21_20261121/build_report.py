"""Build a concise, auditable Chinese submission report, using actual saved metrics."""
from pathlib import Path
import json
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
R=Path(__file__).resolve().parents[2];O=R/'output/platform_margin_v21_20261121';P=R/'output/pdf/ptr-v21-harness-report.pdf';P.parent.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
q=read(O/'live-qwen-round/result.json');a=read(O/'replay-A.json');b=read(O/'replay-B.json');c=read(O/'replay-C.json');parts=read(O/'A-by-batch.json');linux=read(O/'linux-verification.json')
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=s,leading=l,textColor=colors.HexColor('#203347'),spaceAfter=gap,wordWrap='CJK') for k,s,l,gap in [('title',24,32,18),('h',15,22,12),('body',10,17,10),('small',8,13,7)]}
story=[]
def p(t,k='body'):story.append(Paragraph(t,styles[k]))
def table(rows,widths):
 data=[[Paragraph(str(v),styles['small']) for v in row] for row in rows];t=Table(data,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eef5')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),1,colors.HexColor('#54769a')),('LINEBELOW',(0,1),(-1,-1),.4,colors.HexColor('#d5dce3')),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]));story.append(t);story.append(Spacer(1,15))
def page():story.append(PageBreak())
def pct(v):return f'{v*100:.2f}%'
p('工业模型自进化','title');p('v21 · Harness / Qwen 真实续训与提交说明','h');p('ptr · 2026-11-21 · 技术报告 / 设计说明 / 来源声明')
p('结论：Batch 3-6 的合并开发准确率已达到 90% 目标。实际一次 Qwen 调用完成 16 epoch 续训；端点未胜过父模型，最终保留准确率 90.57% 的父模型。平台隐藏集成绩尚未知。')
table([['版本与评测范围','准确率','Macro-F1'],['v17 本地 / Batch 3-6','60.49%','0.531076'],['v20 本地最优 / Batch 3-6','90.95%','0.885941'],['v21 官方起点重放 / Batch 3-6',pct(q['selected_metrics']['accuracy']),f"{q['selected_metrics']['macro_f1']:.6f}"],['本次 Qwen 续训端点 / Batch 3-6',pct(q['trained_endpoint_metrics']['accuracy']),f"{q['trained_endpoint_metrics']['macro_f1']:.6f}"]],[265,100,110])
p('成绩边界','h');p('Batch 1（445 行）用于训练。Batch 2（1,244 行）与 Batch 3-6（4,244 行）均反复参与方案比较，属于开发集，不能再当独立泛化测试。Batch 7-10 保持封存，未读取或评分。90% 指合并样本准确率，不表示每批或每类均达 90%。')
p('旧开发集存在取舍：v17 的 Batch 2 准确率 98.79%、Macro-F1 0.972373；v20 为 98.23% / 0.947583；v21 官方起点重放为 98.07% / 0.935421。本方案没有实现旧指标完全不退步。')
p('正式评测未启动。本报告提交前的回放、接口测试和真实 Qwen 实验均为本地执行，所有模拟宿主回执均明确标记。','small');page()
p('1 / 数据审计与分项结果','title')
table([['批次','样本数','准确率','Macro-F1']]+[[k,v['rows'],pct(v['accuracy']),f"{v['macro_f1']:.6f}"] for k,v in parts.items()],[90,100,140,145])
p('数据与标签来源','h');p('使用 UCI Gas Sensor Array Drift Dataset 的 128 维特征。官方 Batch 1/2 特征与原始文件逐行比对，保留赛事提供的类别映射；论文中的气体编号映射与赛事标签不一致，因此不照抄论文编号。Batch 3-6 的训练重叠检查未发现与 Batch 1/2 完全相同的特征行。')
p('全部缩放统计量、类内协方差、核中心、SVM 权重与源分布支持度阈值由 Batch 1 拟合。Batch 3-6 的标签只用于本地评分和方案选择，没有进入梯度、核拟合、统计量拟合或伪标签学习。反复选择仍可能带来开发集过拟合。')
p('本地数据许可与平台规则','h');p('用户已授权这些公开批次用于本地评测。赛事规则要求仅使用允许的数据，但现有材料未明确确认 Batch 3-6 可用于提交方案的模型选择；本报告如实披露其开发用途，最终以赛事方合规审查为准。提交镜像不包含外部原始数据、封存批次或本地已训练权重，平台训练只读取宿主提供的训练投影。')
p('来源：https://archive.ics.uci.edu/dataset/224/gas','small');page()
p('2 / A 训练与保留策略','title')
p('原问题与调整','h');p('旧二分类专家在漂移样本上以较低概率覆盖已有的甲苯后验，导致部分本来正确的分类被反转。v19 改为低源支持度区域的有界先验修正；v20 增加稳态与动态两个最大间隔分支，v21 将其接入从官方父检查点开始的分阶段续训。')
p('源数据统计与模型结构','h');p('稳态分支使用每个传感器的静态特征，先按源数据标准化，再以收缩系数 0.1 的类内协方差构造度量。动态分支使用上升/下降三点组内中心化特征。两个分支采用六个一对其余类别的平衡核 SVM；NumPy SMO 的输出已与参考 SVC 做数值对照。')
p('低源支持度样本的融合权重为父模型 0.25、稳态分支 0.50、动态分支 0.25。新增分支从零输出和零融合强度开始，迁移时保持父函数；随后真实训练父骨干，继承 Adam 状态，并逐 epoch 校验 steps、epochs 与继承参数变化。该方法借鉴多分支和漂移稳健建模思路，不宣称复现所引论文。')
p('平台路由顺序','h');p('容量扩展至 64 → shape/pair 特征续训 → margin_features 固定 64 epoch → 三种小学习率各 16 epoch。模型选择受父模型相对 Macro-F1 和准确率门槛约束。若相同父模型与相同数据的可用路线已经测完，保留父模型并记录原因；不会为了轮数伪造参数更新。')
p('变化投影的兼容','h');p('支持训练样本重排、数量改变和类别缺失；大投影限制核中心数量。缺失类别的对应分支保持已有状态。B 只有完整物理设备分组可用时才启用分组/时间配对路线，不再把每个样本伪装成独立物理组。')
p('参考思路：https://arxiv.org/abs/2110.07509；https://www.nature.com/articles/s41598-023-39246-8。使用目标域无标签分布的自适应论文与本实验数据约束不同，未把其成绩作为可直接比较基线。','small');page()
p('3 / Qwen 与接口验证','title')
p('一次真实模型调用','h');p('Harness 通过正式 SDK 的 Round.model 发出请求，由本地宿主适配器调用 Qwen3.8-27B 微调 Sampler。仅一次真实采样请求，输入 1,993 token、输出 21 token；返回 fusion_lr2e-06。call_id 为本地关联真实服务响应的标识，不是官方平台运行编号。')
p('Sampler：trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118','small')
p('父模型 step 440 → 续训端点 step 504，epoch 110 → 126；每一轮 w1、b1、w2、b2 都有真实变化。端点准确率 90.48%，低于父模型 90.57%，因此没有晋升。实验保存完整响应、训练轨迹、门槛决策与检查点摘要，不保存 API Key。')
p('最终容器验证','h');p('Linux/amd64，SDK 1.0.4，NumPy 2.3.5。最终镜像在无网络、只读根目录、2 CPU、4 GiB 内存下运行正式 CLI；A/B/C 均验证训练入口、独立产物、逐行预测输出、缺失路径拒绝。A 的 margin 阶段在容器内真实完成 64 epoch，开发准确率再次超过 90%。')
table([['检查','结果'],['新增投影回归','3 项通过'],['父检查点/更新/分组/回执等回归','23 项通过'],['容器中 A/B/C 预测路径','nested / outside / default 均通过'],['真实 CLI 训练','A/B/C 均通过；宿主/模型响应明确模拟'],['原预测挂载问题','以选定 artifact/checkpoint 解析，不误认 /model 等于 artifact 根']],[220,255])
p('精确脚本和 JSON 证据见源码仓库 training/platform_margin_v21_20261121 与 output/platform_margin_v21_20261121。API Key、原始数据和本地权重不进入发布源码或镜像。','small');page()
p('4 / B、C 与复现材料','title')
table([['数据集 / 来源','RMSE','MAE'],['B 本次官方起点重放',f"{b['rounds'][-1]['metrics']['rmse']:.6f}",f"{b['rounds'][-1]['metrics']['mae']:.6f}"],['B 历史本地模型（保留）','172.582808','136.706307'],['C 本次官方起点重放',f"{c['rounds'][-1]['metrics']['rmse']:.6f}",f"{c['rounds'][-1]['metrics']['mae']:.6f}"],['C 历史本地模型（保留）','45.995903','32.040085']],[265,105,105])
p('B/C 本轮没有改变算法路线，历史最优权重均保留。本次官方起点重放与历史本地模型的训练链不同，不能说本次 B/C 已超过历史最优。B 的物理分组缺失限制已显式处理；没有以样本 ID 冒充设备编号，也不使用预测批次顺序。')
p('材料与复现入口','h')
p('源码： https://github.com/resplendent-ct/ptr/tree/main/artifacts/contest-abc-platform-v21<br/>实验与报告： https://github.com/resplendent-ct/ptr/tree/main/output/platform_margin_v21_20261121<br/>演示视频： https://github.com/resplendent-ct/ptr/blob/main/output/platform_margin_v21_20261121/demo.mp4','small')
for kind in ['replay-A','replay-B','replay-C','qwen']:
 receipt=read(O/'swanlab'/kind/'receipt.json');p(kind+'： '+receipt['url'],'small')
p('v20 研究最优： https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/sga1u4wp','small')
p('模型微调来源：保留既有 Qwen Sampler 身份与其原始训练记录，不把本次工业模型续训当作重新进行大模型微调。演示视频为离线 Harness 工作流与真实实验记录讲解，不伪装成平台隐藏运行录像。')
p('来源声明','h');p('官方 baseline/SDK 及训练投影由赛事提供；本地时间批次来自 UCI，论文仅作方法动机。实现使用 Python、NumPy，研究诊断使用 scikit-learn，记录使用 SwanLab。AI 助手参与代码修改、实验组织和报告编写；成绩均来自保留的实际结果文件。')
def footer(canvas,doc):
 canvas.setFont('CJK',8);canvas.setFillColor(colors.HexColor('#6c7f91'));canvas.drawString(60,29,'ptr / v21 / 本地证据与平台成绩严格区分');canvas.drawRightString(535,29,str(doc.page))
SimpleDocTemplate(str(P),pagesize=(595,842),rightMargin=60,leftMargin=60,topMargin=48,bottomMargin=52,title='ptr v21 Harness 真实 Qwen 与验证报告',author='ptr').build(story,onFirstPage=footer,onLaterPages=footer)
print(P)
