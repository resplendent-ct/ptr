"""Build the reviewed two-page v27 competition submission document."""
import json
from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/fastpredict_v27_20261123'
v=json.loads((OUT/'linux-verification.json').read_text())
assert v['passed'] and json.loads((OUT/'continuation-equivalence.json').read_text())['passed']
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles={k:ParagraphStyle(k,fontName='CJK',fontSize=f,leading=l,spaceAfter=a,wordWrap='CJK',textColor=colors.HexColor('#20364A')) for k,f,l,a in [('title',21,29,12),('h',12,18,8),('body',9.5,15,8),('small',8,12,6),('cell',8.5,13,0)]}
story=[]
def p(text,style='body'):story.append(Paragraph(text,styles[style]))
def table(rows,widths):
    t=Table([[Paragraph(str(x),styles['cell']) for x in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EEF4')),('LINEBELOW',(0,0),(-1,0),.8,colors.HexColor('#385B76')),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#D7E0E8')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    story.extend([t,Spacer(1,12)])

p('v27 试运行提交说明','title')
p('2026-11-23 · 保持模型结果的逐条预测加速','h')
p('本次基于 v26 修复 A、C 逐条预测开销，B 因共享树组件同时获得加速。保留既有模型定义、数值权重、优化器状态、训练策略与官方 SDK 1.0.4；不宣称新的隐藏集精度提升。本次仅申请一次试运行。')
p('已复现的瓶颈与修复','h')
p('C 的补偿分支含 700 棵树、约 5.4 万个节点。原实现对每条请求反复转换节点并逐棵执行小数组循环。v27 缓存固定结构，在小请求中同时遍历各棵树；大批量回归继续采用原累加顺序。A 缓存固定核参考点、特征矩阵和树结构，并跳过不会改变当前类别的条件分支。')
p('Linux 单核模型计算实测','h')
table([['任务','原版：毫秒/条','v27：毫秒/条','加速']]+[[k,f"{q['old']['seconds_per_row']*1000:.3f}",f"{q['new']['seconds_per_row']*1000:.3f}",f"{q['speedup']:.1f} 倍"] for k,q in v['comparison'].items()],[55,155,155,130])
p('同一台机器、Linux/amd64 容器，限制 1 CPU / 4 GiB，禁用外网。新旧镜像顺序运行，使用相同 v26 本地已选检查点与 128 条均匀抽样验证数据；上述数值排除首次预测，尚未包含接口传输与 JSON 处理。','small')
p('完整逐条接口验证','h')
table([['任务','公开验证样本数','v27 完整接口耗时']]+[[k,f"{q['after_full']['rows']:,}",f"{q['after_full']['wall_seconds']:.2f} 秒"] for k,q in v['cli'].items()],[55,210,230])
p('每发送一条请求，都等待并核对返回结果后再发送下一条。C 全部 23,049 条约 50 秒完成；原版按 128 条接口采样均值推算约 27 分钟，旧版完整时长为估算。以上完整耗时包括启动、传输及核对，不能与上表纯模型耗时混为一谈。')
p('验证边界：本次使用本地已选检查点，尚未取得失败运行 4dac4f24 的 C 第 9 轮检查点和退出日志。已确认并修复性能瓶颈，但不能据此确定该次平台失败的全部原因。','small')

story.append(PageBreak())
p('续训保证与交付证据','title')
p('保持官方父检查点上的真实训练','h')
p('A 延续扩容、两类适配、核分类边界、条件漂移与源数据交叉拟合判别器；B 延续受控路线、分位树与核／频域能量融合；C 延续工况建模及有界残差／分位数补偿。所有新分支仅拟合当轮平台源数据，并以零影响状态迁入。原网络继续发生监督梯度更新，保留继承参数、归一化参数与 Adam 一阶／二阶状态。')
p('候选与父模型在同一当前公开投影比较；原有准确率／F1、MAE／RMSE、短寿命及 NASA 保护规则保持不变，未通过则保留父模型。未采用依赖平台缺失设备分组的原型方案，也未导入未完成复验的研究模型。')
p('等价性和运行检查','h')
p('• 85 项既有测试及 4 项新增数值运行测试通过。<br/>• A/B/C 全量批量预测逐元素完全相等；128 条逐条抽样也逐元素完全相等。<br/>• 新接口覆盖全部 25,972 条样本，另验证逆序与重复请求，与旧版批量参考在 rtol=1e-10、atol=1e-10 内一致。<br/>• 三组分别从同一检查点、同一 512 条训练样本及 256 条验证样本续训两轮；新旧版本最终所有检查点数组和元数据完全相等，保存恢复一致。<br/>• 独立候选产物通过嵌套、外部和默认路径预测；缺失检查点正确失败。新增运行文件列入产物声明。')
p('缓存与数据范围','h')
p('缓存仅保存固定几何元数据，限制 32 MiB / 128 项；不缓存样本预测、不缓存学习权重、不写入检查点。验证模型前清空缓存，替换参考点使用新条目。推理只读取当前数值输入，不使用样本 ID、设备编号、查询历史、顺序或查询群体统计。')
p('镜像仅含源码、固定依赖及官方 SDK。原始训练数据、本地研究检查点、凭据和答案表不嵌入镜像。目录为 artifacts/contest-abc-fastpredict-v27；通过本地测试的导出镜像为 ptr-harness:fastpredict-v27-sdk104。归档与已测镜像的标识、源码和所有内容 blob 哈希均已核对。')
p('规划模型与提交范围','h')
p('沿用当前已绑定的 Qwen Sampler：<br/>trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118','small')
p('源码链接指向本次发布的固定 Git 提交。作品文档、镜像 SHA-256 与平台回执另记入交付清单。原 v26 材料保留。只创建一个新作品版本并启动一次试运行；不选择正式版本、不启动正式评测。')
p('本地吞吐量与等价性验证不等于平台隐藏集成绩；新的平台结果以本次运行报告为准。','small')

def footer(canvas,doc):
    canvas.setFont('CJK',8);canvas.setFillColor(colors.HexColor('#6B7D8B'))
    canvas.drawString(50,25,'v27 · 逐条预测性能修复 · 隐藏成绩以平台报告为准')
    canvas.drawRightString(545,25,str(doc.page))

dest=ROOT/'output/pdf/ptr-v27-submission.pdf'
SimpleDocTemplate(str(dest),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
print(dest)
