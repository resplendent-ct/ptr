import json
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/worst_efficiency_v35_20261125';s=json.loads((OUT/'summary.json').read_text());v=json.loads((OUT/'linux-verification.json').read_text());assert v['passed'];assert s['confirmation_algorithm_unchanged']
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',21,29,12),('h',12,18,8),('body',9.5,14,7),('small',8,11,5),('cell',8.5,13,0)]}
story=[]
def p(t,s='body'):story.append(Paragraph(t,styles[s]))
def table(rows,widths):
 t=Table([[Paragraph(str(x),styles['cell']) for x in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.extend([t,Spacer(1,10)])
p('v35 正式评测提交说明','title');p('2026-11-25 · 最差阶段恢复与资源效率','h')
p('本版针对 A 强变化与 B 第二组变化改进恢复策略，保留短寿命保护及 A/C 原分布精度。B 的最难场景已显著改善，但尚未达到完整恢复标准。本文件为正式提交前的本地证据，不能代替平台隐藏成绩。')
table([['已知强变化场景','v34','v35'],['A 训练后最差准确率','95.9807%','97.9100%'],['A 恢复所需训练轮数','4 轮内未恢复','1 轮'],['B 训练后最差 MAE','511.2670','135.5635'],['C 训练后最差 RMSE','46.350331','46.350331']],[215,140,140])
p('阶段协议：原分布 2 轮、变化 4 轮、返回 4 轮；seed 2903，幅度 0.3。恢复门槛保持 A 下降不超过 1 个百分点、B/C 不超过原误差 103%。B 完整恢复门槛为 113.0641，仍未达到。切换瞬间的冲击没有消除，表中为训练后最差表现。','small')
p('保护约束与新增参数复核','h')
p('B 的 0–30 分钟分段 MAE 14.33407→14.41614，RMSE 20.72476→21.11505，均满足原有 3% 上限，后续变化轮次没有累积放宽。三个任务所有选中压力测试检查点在完整原分布验证集上的预测均与参考逐位相同。A 原准确率 97.9100%、C MAE 32.32658 / RMSE 46.35029 / NASA 6.7337×10^9 保持。')
p('源码冻结后，另用两组新变化参数（3889/0.25、4909/0.35）执行两版各三任务十轮，共 120 轮。新版 A 首次训练后准确率分别 97.9100%、97.7492%；B MAE 分别 109.2400、109.1750，均满足原恢复门槛；C 同样通过。代码摘要与冻结时一致。')
p('这些是新变化参数，仍使用反复开发的公开数据，不是独立测试集。B 的 28 个固定配置由验证集选择，因此结果包含选择偏差。部署不读取验证标签、样本身份、设备编号、请求顺序或模拟变换参数。','small')
p('恢复机制','h')
p('仅用训练数据估计校准统计；A 保留原分布参考，变化域继续更新继承网络与 Adam。B 在两个基础预测上筛选少量区间配置，整体指标与短寿命约束同时通过才接受。高寿命预测跳过第二个参考网络；B 参考分支共享固定参数并核验摘要，仅另存约 2,500 个可变参数。')
story.append(PageBreak())
p('资源效率与容器验证','title')
p('相同数据与阶段顺序的真实 SDK 回放','h')
table([['10 轮训练流程','v34','v35','耗时减少']]+[[k,f"{s['resource'][k]['stage-recovery-v34']['train_wall_seconds']:.2f} 秒",f"{s['resource'][k]['worst-efficiency-v35']['train_wall_seconds']:.2f} 秒",f"{100*s['resource'][k]['wall_reduction_fraction']:.1f}%"] for k in 'ABC'],[110,130,130,125])
p('旧版、新版顺序执行，使用实际训练、官方 SDK、候选打包和状态往返，模型规划与平台由本地模拟替代。训练周期 A 112→38、B 46→26、C 52→26；包含测试驱动自身检查的三任务整段耗时合计减少约 34%。单次配对测量，不含真实平台网络、排队或模型等待，不能直接推算官方效率分。','small')
p('同父模型和精确数据投影下，两次已完成无收益探测累计 12 个周期后暂停普通续训，新模型或数据会重新开放。不可变原分布分支覆盖验证样本时保留父模型；精确投影相同复用统计，重复状态统计按摘要去重并在读取时校验。固定几何缓存有 32 MiB 上限，可训练参数及预测不缓存。')
p('传输代价如实保留：B 状态 18.00→3.50 MB，C 10.55→1.99 MB；A 因增加校准与原分布参考，从 8.19 增至 31.58 MB。A 新候选约 16.22 MB、B 约 4.53 MB，旧版未选中候选，C 约 7 MB 基本不变。不能声称所有任务传输开销均下降。')
p('正式镜像验收','h')
p('本机与 Linux/amd64 容器各 144 项测试通过。完整原分布 25,972 条及 A/B/C 变化域 25,972 条逐条预测验证通过；另测逆序、重复请求、独立候选包的嵌套/外部/默认路径、缺失路径拒绝。容器限制 1 CPU、4 GiB，断网与只读运行。预测与本机数值一致，逐条请求均先返回再接收下一条。')
p('冻结核心在全部新参数复核后未调参。官方 SDK 1.0.4 字节不变。镜像不含数据、研究权重或凭据；正式运行始终从平台指定父检查点继续训练，每次选中候选仍要求真实更新主网络，保留继承优化器。单轮预算为软限制，单个训练周期与准备操作无法中途抢占。')
p('模型与复现材料','h')
p('Sampler 沿用 trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118，原实验记录沿用 1dmbzq1t。本次没有重新训练规划大模型。<br/>源码：artifacts/contest-abc-worst-efficiency-v35<br/>研究脚本：training/worst_efficiency_v35_20261125<br/>完整证据：output/worst_efficiency_v35_20261125<br/>镜像：ptr-harness:worst-efficiency-v35-sdk104','small')
p('本次仅授权一次正式运行。实际最差阶段、恢复速度、资源效率及总分均以该次平台报告为准。','small')
def footer(c,d):
 c.setFont('CJK',8);c.setFillColor(colors.HexColor('#6B7D8B'));c.drawString(50,25,'v35 · 最差阶段与资源效率 · 本地证据不等于隐藏成绩');c.drawRightString(545,25,str(d.page))
dest=ROOT/'output/pdf/ptr-v35-submission.pdf';SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer);print(dest)
