"""Build the Chinese research report from frozen local evidence."""
from pathlib import Path
import json,hashlib
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_abc_v13_20261120'
PDF=ROOT/'output/pdf/ABC-泛化验证与论文训练方法-20261120.pdf';PDF.parent.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(p.read_text())
study=read(OUT/'paper-study/summary.json');ext=read(ROOT/'output/external_validation_20261120/model-evaluation/results.json')
receipts=read(OUT/'research-sync/swanlab/receipts.json')
pdfmetrics.registerFont(TTFont('CJK','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
ink=colors.HexColor('#173047');muted=colors.HexColor('#5e6b77');accent=colors.HexColor('#176f76')
styles={
 'title':ParagraphStyle('title',fontName='CJK',fontSize=23,leading=32,textColor=ink,spaceAfter=16,wordWrap='CJK'),
 'h':ParagraphStyle('h',fontName='CJK',fontSize=16,leading=23,textColor=ink,spaceAfter=12,wordWrap='CJK'),
 'body':ParagraphStyle('body',fontName='CJK',fontSize=10,leading=17,textColor=ink,spaceAfter=10,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CJK',fontSize=8.3,leading=13,textColor=muted,spaceAfter=7,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='CJK',fontSize=9,leading=14,textColor=ink,wordWrap='CJK')}
story=[]
def p(s,style='body'):story.append(Paragraph(s,styles[style]))
def link(label,url):return '<link href="'+url+'" color="#176f76">'+label+'</link>'
def table(headers,rows,widths):
 data=[[Paragraph(str(x),styles['cell']) for x in r] for r in [headers]+rows]
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eef1')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.7,accent),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#d9e1e4'))]))
 story.extend([t,Spacer(1,12)])
def page(title):story.append(PageBreak());p(title,'h')
def footer(c,d):
 c.saveState();c.setStrokeColor(colors.HexColor('#d9e1e4'));c.line(45,43,550,43);c.setFont('CJK',8);c.setFillColor(muted)
 c.drawString(45,28,'PTR | 本地研究与外部验证 | 2026-11-20');c.drawRightString(550,28,str(d.page));c.restoreState()
p('ABC 泛化验证<br/>与论文训练方法','title')
p('结论：原验证集提升，并不等于泛化提升。','h')
p('本轮停止扩展盲目参数搜索，完成 24 个预注册固定终点实验，并对 B/C 进行一次冻结模型后的外部验证。没有论文方法通过预设的父模型双指标保留条件。B/C 新候选的外部误差反而扩大，因此只归档为研究结果，不将其描述为可泛化的历史最佳，也不提交比赛平台。')
table(['任务','当前源域研究结果','历史最佳参照','结论'],[
 ['A','Macro-F1 0.971672\nAccuracy 0.987138','0.971672 / 0.987138','保持原检查点'],
 ['B','RMSE 177.9669\nMAE 138.5716','170.6614 / 133.2492','仍未达到历史最佳'],
 ['C','RMSE 45.9959\nMAE 32.0401','45.5157 / 31.7528','仍未达到历史最佳']], [45,160,152,148])
p('B 的误差单位为分钟，C 为循环；A 两项指标越高越好，B/C 两项误差越低越好。上表均是反复使用过的原公开开发验证集，不能当作新测试集。历史 B/C 模型包含不同的后续分支或集成，数字只作参照。','small')
p('外部验证的关键反例','h')
table(['模型','外部 RMSE','外部 MAE'],[
 ['B v12 原候选 / FEMTO','549.12','339.03'],['B 新源域候选 / FEMTO','804.74','641.72'],
 ['C 官方父模型 / PHM08','85.12','66.18'],['C 新源域候选 / PHM08','110.11','85.23']],[285,110,110])
p('FEMTO 与 XJTU 的采样窗口不同，PHM08 含原训练范围外的工况。上述结果足以否定“源域分数更高便可认定更稳健”，但不能单独证明所有退步都由过拟合造成。未根据外部结果再次调参或挑选另一个候选。','small')
page('01 / 论文方法与固定对照')
p('SAM 同时考虑当前参数附近的损失；Group DRO 强调训练中较差的组，并需要正则化避免把最差组也过拟合。本项目只做与现有续训兼容的改造，论文实验中的提升不是本项目性能保证。 '+link('SAM 原文','https://arxiv.org/abs/2010.01412')+' · '+link('Group DRO 原文','https://arxiv.org/abs/1911.08731'))
p('方案在训练开始前保存摘要。每个任务同父检查点、同 Adam 状态、同轮数，种子为 42/43/44。A 每个方案 32 epoch；B 32 epoch；C 16 epoch。训练过程中不读取开发验证集，结束并保存终点后再评分。SAM 每批计算两次梯度，所以此处控制更新次数，不声称控制了相同 FLOPs。')
rows=[]
for key in 'ABC':
 for arm,r in study['tasks'][key]['arms'].items():
  fields=('macro_f1','accuracy') if key=='A' else ('rmse','mae')
  fmt=lambda f:('%.6f ± %.6f' if key=='A' else '%.4f ± %.4f')%(r['metrics'][f]['mean'],r['metrics'][f]['std'])
  rows.append([key+' / '+arm,fmt(fields[0]),fmt(fields[1])])
table(['任务 / 方法','主指标：均值 ± 样本标准差','次指标：均值 ± 样本标准差'],rows,[135,185,185])
p('A 的类别判定指标相同，不代表参数更新相同；SAM 的真实梯度、Adam 计数与保存恢复已通过测试。C 的 Group DRO 优于同期 ERM，但其 RMSE 46.3310、MAE 32.0964 仍未同时超过父检查点的 45.9959、32.0401。所有实验均保留，没有挑出最佳种子冒充稳定提升。','small')
p('实现范围：A 仅对继承的分类骨干应用 SAM（rho=0.05），已有专家分支照常训练。B/C 的 Group DRO 每个完整源训练 epoch 更新一次设备权重，以 25% 组风险混合 75% 样本平均风险；eta=0.01，等设备权重对照 eta=0。这是论文思想的适配版本，不是原论文完整复现。','small')
p('局限：仅 3 种子，且从已在开发集选过的强父检查点继续训练；负结果不能推导为“这些方法普遍无效”。遵循 DomainBed 提醒，方法比较必须包含清楚的模型选择规则。 '+link('DomainBed 论文','https://arxiv.org/abs/2007.01434'),'small')
page('02 / 新验证集：来源、标签与隔离')
table(['任务 / 数据','验证集','保留审计集','格式和标签'],[
 ['B / FEMTO PRONOSTIA','360 条\n3 台轴承','360 条\n3 台轴承','34 特征；RUL 分钟'],
 ['C / NASA PHM08','13,361 条\n62 台发动机','32,557 条\n156 台发动机','3 工况 + 21 传感器；RUL 循环'],
 ['A / 尚未找到兼容独立集','无','无','不能声称完成外部验证']],[120,95,105,185])
p('B：来自完整 Learning_set 的 6 条寿命轨迹，每台轴承在评分前固定抽取 120 个等间隔快照。25.6 kHz、每 10 秒一个 0.1 秒窗口；将两个振动通道按现有定义提取 34 个特征。标签为 (完整轨迹快照数 - 当前序号) × 10 / 60 分钟，即到最后观测快照的剩余时间，不冒充未知的精确故障瞬间。')
p('B 的特征提取器已与 4 个官方 XJTU 原始快照对齐，34 维全部通过 1e-10 容差检查。FEMTO 的短窗口与 XJTU 的 1.28 秒窗口会改变部分频谱特征统计含义，这是必须保留的分布偏移说明。使用固定提交的公开镜像下载 720 个原始 CSV，每个文件都校验 Git blob 摘要。')
p(link('NASA 官方数据目录','https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/')+' · '+link('FEMTO 原始说明 / 论文','https://publiweb.femto-st.fr/tntnet/entries/1528/documents/author/data'),'small')
p('C：使用 PHM08 完整失效训练轨迹，而非没有可用测试标签的挑战赛测试集。标签由每台发动机的最终循环减当前循环计算，不设置人为 RUL 上限。24 维输入与现有接口一致；与本地 8 个 C-MAPSS train/test 文件的精确输入交集为 0。NASA 下载端点连接失败，已明确记录改用研究镜像，并校验文件 SHA-256 与 Git blob。')
p('PHM08 验证集中约 54.49% 样本的第三工况值超出原训练范围 [60,100]；没有将 0 擅自替换为训练均值。 '+link('NASA PHM08 页面','https://data.nasa.gov/dataset/phm-2008-challenge')+' · '+link('实际下载镜像','https://github.com/LahiruJayasinghe/RUL-Net/tree/master/PHM08'),'small')
p('A：UCI 270 是现有 13,910 条观测的带浓度元数据版本，不能作为独立新集；其他已查气体数据存在类别、传感器数量或特征定义不兼容。没有补零或改标签拼出伪验证集。 '+link('UCI 270','https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations'),'small')
p('隔离规则：按整台设备划分，外部数据不参与训练、校准、早停或候选选择。审计集尚未评分；这是操作流程上的保留，不是加密封存，拥有者仍可访问标签。已评分的验证集今后应视为已知诊断数据，不能继续当作未见测试集。','small')
page('03 / 接口修复与本地验证')
p('B 平台指出的问题已修复：有完整 meta.bearing 时按真实轴承归组；C 使用 source_subset + unit 避免不同数据子集的发动机编号碰撞。缺少或仅有部分元数据时明确回退到普通样本训练，不从行号、匿名 ID 或标签伪造设备身份。训练/验证的重复样本 ID 和已知同设备交叉也会被拒绝。')
p('推理仍只读取当前样本的 inputs，不依赖 bearing、unit、真实 RUL 或历史序列。此前的 CONTEST_ARTIFACT_PATH 与 /model 路径契约修复、父清单摘要检查、模型请求回执和逐 epoch 骨干更新防护继续保留。')
table(['检查','结果 / 范围'],[
 ['本地单元测试','49 项通过，含分组、SAM 与 Group DRO 保存恢复'],
 ['真实更新 / 故障注入','15 条正常路线；110 个非法更新场景拒绝；3 项保留父模型'],
 ['Linux 独立预测','18 个父模型布局；30 个候选布局；12 个非法路径拒绝'],
 ['Linux 父检查点接口','9 次真实训练；9 个选择边界；33 个非法父产物拒绝'],
 ['官方 SDK','核心与契约/传输回归共 18 项通过'],
 ['执行环境','Linux/amd64，2 CPU，4 GiB，禁网，只读根目录']],[155,350])
p('SDK 宿主与模型规划回复在本地测试中明确模拟，工业模型的梯度训练真实执行；这些测试不是平台合规裁定，也不是隐藏集成绩。测试曾暴露旧 C 断言仍要求检查点与旧版完全相同；在确认训练数值轨迹一致后，已改为校验本次明确采用的“主指标排序、次指标对父模型守护”，并完成重跑。','small')
p('交付状态','h')
p('源码包含分组修复、研究方法和可复现实验脚本；SAM / Group DRO 没有加入默认生产路由。较长的源域历史对齐实验保留在研究脚本中，不将其离线最优数值冒充默认十轮平台成绩。生产提交包不包含外部数据或本地研究权重；GitHub 研究目录保留独立证据。')
p('本次新增付费模型调用：0；比赛平台提交 / 试运行 / 正式评测：0。共享预算仍沿用原有 50 元，不重置。SwanLab 记录区分源域候选、固定终点论文实验、外部诊断三种语义。')
p('下一轮应先在源训练数据内按设备做嵌套划分和留设备验证，再预注册新的方法；不根据本次 FEMTO/PHM08 数值反向挑学习率或训练轮数。A 需要真正独立且相同测量定义的新数据，才能支持跨域结论。','small')
page('04 / 论文筛选与证据入口')
papers=[
 ('SAM / Foret et al., ICLR 2021','https://arxiv.org/abs/2010.01412','已实现骨干双梯度更新；本轮未获得可采纳提升。'),
 ('Group DRO / Sagawa et al., ICLR 2020','https://arxiv.org/abs/1911.08731','已实现源设备组风险加权适配；需要正则化，不能仅优化训练最差组。'),
 ('DomainBed / Gulrajani & Lopez-Paz, ICLR 2021','https://arxiv.org/abs/2007.01434','用于实验设计：公平 ERM 对照、明确选择准则，不能只比较最优点。'),
 ('SWAD / Cha et al., NeurIPS 2021','https://proceedings.neurips.cc/paper/2021/hash/bcb41ccdc4363c6848a1d760f26c28a0-Abstract.html','已阅读，未实现；密集权重平均值得后续检验，但需先定义与父 Adam 状态兼容的续训方式。'),
 ('STA-HPINN / Jiang et al., 2024 预印本','https://arxiv.org/abs/2405.12377','已筛选，未实现；使用时空注意力和退化物理约束。当前单样本接口不提供推理序列，不能直接照搬。'),
 ('CPI-GAN / Xiong et al., MSSP 2023','https://arxiv.org/abs/2304.11702','已筛选，未实现；生成符合退化约束的寿命轨迹。未来可研究源训练内增强，但不能把合成样本当作独立验证集。')]
for title,url,note in papers:p(link(title,url)+'<br/>'+note,'small')
p('实验记录（均已上传并回读核验）','h')
for name,r in receipts.items():
 label=name.replace('-20261120','');p(link(label,r['url']),'small')
p('可复现证据','h')
p('GitHub 研究交付：'+link('resplendent-ct/ptr / research-20261120-v13','https://github.com/resplendent-ct/ptr/tree/main/research-20261120-v13')+'。预注册、完整终点结果、分组误差、数据源清单、摘要、源码快照与测试记录保留在仓库对应目录。','small')
p('预注册 SHA-256：5874abdb75cce1920d55f687420c886dffca3f8965d92e59652bd3e0eaa3f983<br/>外部冻结模型清单 SHA-256：eec32c22c2cad888e40e63a0e7c52559b08d23ee5012a1fd3adb92f716a53d32','small')
SimpleDocTemplate(str(PDF),pagesize=(595.28,841.89),leftMargin=45,rightMargin=45,topMargin=45,bottomMargin=57,title='ABC 泛化验证与论文训练方法',author='PTR research').build(story,onFirstPage=footer,onLaterPages=footer)
print(PDF)
