import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const root='/Users/a1234/Documents/ChatGPT/ptr';
const out=path.join(root,'outputs/recovery-v22-20261122');
await fs.mkdir(out,{recursive:true});
const d=JSON.parse(await fs.readFile(path.join(root,'output/recovery_v22_20261122/report-data.json'),'utf8'));
const wb=Workbook.create();
const names=['结果汇总','B对照','B种子','A实验','C实验','分组指标','训练轨迹','实验方案'];
const sheets=Object.fromEntries(names.map(n=>[n,wb.worksheets.add(n)]));
const navy='#203B59',ink='#24394D',light='#EAF0F6';
function col(n){let s='';for(n++;n;n=Math.floor((n-1)/26))s=String.fromCharCode(65+(n-1)%26)+s;return s;}
function init(s,title,note,cols,rows){
 s.showGridLines=false;
 s.getRangeByIndexes(0,0,rows,cols).format={font:{name:'Arial',size:10,color:ink},rowHeight:23,verticalAlignment:'center'};
 s.getRange('A2').values=[[title]];s.getRange('A2').format.font={name:'Arial',size:15,bold:true,color:navy};
 s.getRange('A3').values=[[note]];s.getRange('A3').format.font={name:'Arial',size:10,italic:true,color:'#64748B'};
 s.getRangeByIndexes(3,0,1,cols).format.borders={bottom:{style:'thin',color:'#A8B8C8'}};
}
function table(s,headers,rows,widths,name){
 const last=rows.length+5;s.getRangeByIndexes(4,0,rows.length+1,headers.length).values=[headers,...rows.map(r=>r.map(x=>x===undefined?null:x))];
 const t=s.tables.add(`A5:${col(headers.length-1)}${last}`,true,name);t.style='TableStyleLight9';
 s.getRangeByIndexes(4,0,1,headers.length).format={fill:navy,font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},rowHeight:38,wrapText:true,horizontalAlignment:'center'};
 widths.forEach((w,c)=>s.getRangeByIndexes(0,c,last,1).format.columnWidthPx=w);
 if(rows.length>20)s.freezePanes.freezeRows(5);
 return last;
}
const B=d.comparisons.B;
let rows=B.screen.map(r=>{const m=r.metrics;return [r.arm,m.overall.rmse,m.overall.mae,m.life_ranges[0].rmse,m.macro_group_rmse,...Object.values(m.by_group).map(x=>x.rmse),m.overall.bias,m.overall.max_over,r.stages.reduce((s,x)=>s+x.epochs,0)];});
init(sheets.B对照,'B 五组对照','同一起点与前两阶段；seed 42；误差单位：分钟；B4 分为 10/20 特征两个子组。',11,18);
table(sheets.B对照,['组别','整体 RMSE','整体 MAE','0–30 RMSE','等权轴承 RMSE','Bearing1_4 RMSE','Bearing2_4 RMSE','Bearing3_4 RMSE','整体偏差','最大高估','后两阶段 epoch'],rows,[105,110,110,115,130,135,135,135,110,110,130],'BControls');
sheets.B对照.getRange('B6:J11').setNumberFormat('0.000');
const unique=new Map([...B.screen,...B.confirmation].map(r=>[r.arm+':'+r.seed,r]));
const br=[...unique.values()].sort((a,b)=>a.arm.localeCompare(b.arm)||a.seed-b.seed);
init(sheets.B种子,'B 三种子复核','B0、B4_10、B4_20 有三个种子；其余组仅作首轮筛选。',8,25);
table(sheets.B种子,['组别','种子','RMSE 分钟','MAE 分钟','0–30 RMSE 分钟','等权轴承 RMSE','Bearing1_4 RMSE','Bearing2_4 RMSE'],br.map(r=>[r.arm,r.seed,r.metrics.overall.rmse,r.metrics.overall.mae,r.metrics.life_ranges[0].rmse,r.metrics.macro_group_rmse,r.metrics.by_group.Bearing1_4.rmse,r.metrics.by_group.Bearing2_4.rmse]),[110,70,120,120,145,145,145,145],'BSeeds');
sheets.B种子.getRange(`C6:H${br.length+5}`).setNumberFormat('0.000');
init(sheets.A实验,'A 全部实验','准确率为 0–1 数值；Batch 3–6 已用于反复开发选择，不代表隐藏成绩。',10,40);
table(sheets.A实验,['实验系列','方案','种子','Batch2 准确率','Batch2 Macro-F1','Batch3–6 准确率','Batch3–6 Macro-F1','保留条件通过','结果口径','Batch3–6 增益'],d.a_results.map(r=>[r.group,r.id,r.seed,r.metrics.old.accuracy,r.metrics.old.macro_f1,r.metrics.temporal.accuracy,r.metrics.temporal.macro_f1,r.passed?'是':'否',r.group==='A'?'门槛选择后的结果':'固定训练端点',null]),[140,175,70,130,145,145,160,120,170,145],'AExperiments');
sheets.A实验.getRange(`D6:D${d.a_results.length+5}`).setNumberFormat('0.00%');sheets.A实验.getRange(`F6:F${d.a_results.length+5}`).setNumberFormat('0.00%');
sheets.A实验.getRange(`E6:E${d.a_results.length+5}`).setNumberFormat('0.000000');sheets.A实验.getRange(`G6:G${d.a_results.length+5}`).setNumberFormat('0.000000');
const aBase=d.comparisons.A.parent.temporal.accuracy;
d.a_results.forEach((r,i)=>sheets.A实验.getRange(`J${i+6}`).formulas=[[`=(F${i+6}-'结果汇总'!B6)*100`]]);
sheets.A实验.getRange(`J6:J${d.a_results.length+5}`).setNumberFormat('0.00" 个百分点"');
init(sheets.C实验,'C 全部实验','列出每次训练 RMSE 最低的尝试；所有方案均未通过 RMSE、MAE、NASA 联合门槛。',10,20);
table(sheets.C实验,['方案','种子','尝试最佳 epoch','尝试 RMSE 循环','对应 MAE 循环','对应 NASA 总分','保留模型 RMSE','保留模型 MAE','通过','训练 epoch'],d.c_results.map(r=>[r.id,r.seed,r.best_attempt.epoch,r.best_attempt.metrics.rmse,r.best_attempt.metrics.mae,r.best_attempt.metrics.nasa_score,r.metrics.overall.rmse,r.metrics.overall.mae,r.passed?'是':'否',d.jobs.find(j=>j.id===r.group+'/'+r.id+'-seed'+r.seed).epoch_count]),[190,70,120,140,140,165,150,150,70,120],'CExperiments');
sheets.C实验.getRange('D6:E13').setNumberFormat('0.000');sheets.C实验.getRange('F6:F13').setNumberFormat('0.000E+00');sheets.C实验.getRange('G6:H13').setNumberFormat('0.000');
let groups=[];
for(const r of br){for(const [name,m] of Object.entries(r.metrics.by_group))groups.push(['B',r.arm,r.seed,'轴承',name,m.rows,null,null,m.rmse,m.mae,m.bias]);for(const m of r.metrics.life_ranges)groups.push(['B',r.arm,r.seed,'寿命段',`${m.lower}–${m.upper??'以上'}`,m.samples,null,null,m.rmse,m.mae,m.bias]);}
for(const r of d.a_results)for(const [name,m] of Object.entries(r.metrics.by_batch))groups.push(['A',r.id,r.seed,'批次',name,m.diagnostics.support.reduce((a,b)=>a+b,0),m.accuracy,m.macro_f1,null,null,null]);
for(const [name,m] of Object.entries(d.comparisons.C.parent.by_group))groups.push(['C','保留父模型',42,'发动机',name,m.rows,null,null,m.rmse,m.mae,m.bias]);
init(sheets.分组指标,'各设备、寿命段与批次','B 单位分钟，C 单位循环；A 准确率和 Macro-F1 无量纲。',11,groups.length+8);
table(sheets.分组指标,['任务','方案','种子','分组类型','分组','样本数','准确率','Macro-F1','RMSE','MAE','偏差'],groups,[70,180,70,100,160,90,110,120,110,110,110],'GroupedMetrics');
sheets.分组指标.getRange(`G6:G${groups.length+5}`).setNumberFormat('0.00%');sheets.分组指标.getRange(`H6:K${groups.length+5}`).setNumberFormat('0.000000');
init(sheets.训练轨迹,'全部研究训练轨迹','每行一个实际训练 epoch；不含另行运行的接口复现；空白表示该 epoch 未评该指标。',13,d.epochs.length+8);
table(sheets.训练轨迹,['任务','训练记录','种子','epoch','训练损失','更新前 steps','更新后 steps','RMSE','MAE','NASA 总分','准确率','Macro-F1','短寿命约束'],d.epochs.map(e=>[e.task,e.job,e.seed,e.epoch,e.loss,e.update?.steps_before,e.update?.steps_after,e.metrics?.rmse,e.metrics?.mae,e.metrics?.nasa_score,e.metrics?.accuracy,e.metrics?.macro_f1,e.task!=='B'?null:!e.range_guard_applied?'未启用':!e.life_ranges?'整体门槛未通过':e.range_allowed?'通过':'拒绝']),[70,330,65,70,120,120,120,110,110,145,110,120,160],'EpochLog');
sheets.训练轨迹.getRange(`E6:E${d.epochs.length+5}`).setNumberFormat('0.000000');sheets.训练轨迹.getRange(`H6:I${d.epochs.length+5}`).setNumberFormat('0.000');sheets.训练轨迹.getRange(`J6:J${d.epochs.length+5}`).setNumberFormat('0.000E+00');sheets.训练轨迹.getRange(`K6:K${d.epochs.length+5}`).setNumberFormat('0.00%');sheets.训练轨迹.getRange(`L6:L${d.epochs.length+5}`).setNumberFormat('0.000000');
const protocols=[];
function flatten(x,p='',group){if(x&&typeof x==='object'){for(const [k,v] of Object.entries(x))flatten(v,p?p+'.'+k:k,group);}else protocols.push([group,p,x]);}
for(const name of ['B','A','A-structural','A-damped','C','C-small-step'])flatten(JSON.parse(await fs.readFile(path.join(root,'output/recovery_v22_20261122',name,'protocol.json'),'utf8')),'',name);
init(sheets.实验方案,'实验方案与边界','来源：本轮预先写入的方案文件与实际训练记录；完整 JSON 随本地实验归档保留。',3,protocols.length+8);
table(sheets.实验方案,['实验系列','字段','值'],protocols,[160,400,760],'Protocols');
sheets.实验方案.getRange(`C6:C${protocols.length+5}`).format.wrapText=true;sheets.实验方案.getRange(`A6:C${protocols.length+5}`).format.autofitRows();
const s=sheets.结果汇总;init(s,'A / B / C 本轮训练对比','2026-11-22；本轮新增隐藏评测：无。A 的隐藏集 90% 目标尚未验收。',8,38);s.tabColor=navy;
const aw=d.comparisons['A-damped'];const winner=aw.confirmation.find(x=>x.seed===42);
const summary=[['A 时间开发集',aBase,winner.metrics.temporal.accuracy,null,'准确率','研究候选，非隐藏集'],['A 完整流程',aBase,d.replays.A.local_temporal_development.accuracy,null,'准确率','同公开成绩不能自动晋升，最终流程采用 C50'],['B 三种子',B.aggregate.B0.means.rmse,B.aggregate.B4_20.means.rmse,null,'RMSE 分钟','B4_20 全部种子通过'],['B 三种子',B.aggregate.B0.means.mae,B.aggregate.B4_20.means.mae,null,'MAE 分钟','与旧路线同起点对照'],['C 保留父模型',d.comparisons.C.parent.overall.rmse,d.comparisons['C-small-step'].parent.overall.rmse,null,'RMSE 循环','8 组候选均未通过'],['A 平台隐藏集',.800655,null,null,'准确率','最近成绩 80.07%；目标 90%，尚未新增评测']];
table(s,['任务 / 口径','原结果','本轮结果','变化','指标','结论'],summary,[165,135,135,130,140,440],'Summary');
for(let row=6;row<=10;row++)s.getRange(`D${row}`).formulas=[[row<=7?`=(C${row}-B${row})*100`:`=C${row}/B${row}-1`]];
s.getRange('B6:C7').setNumberFormat('0.00%');s.getRange('B8:C10').setNumberFormat('0.000');s.getRange('B11').setNumberFormat('0.00%');s.getRange('D6:D10').setNumberFormat('0.00%');
s.getRange('D6:D7').setNumberFormat('0.00" 个百分点"');
s.getRange('A14').values=[['B 三种子均值与样本标准差']];s.getRange('A14').format.font={bold:true,color:navy,size:12};
s.getRange('A15:E15').values=[['组别','RMSE 均值','RMSE 标准差','MAE 均值','MAE 标准差']];s.getRange('A15:E15').format={fill:light,font:{bold:true,color:ink}};
for(const [i,arm] of ['B0','B4_10','B4_20'].entries()){
 const indexes=br.map((r,i)=>r.arm===arm?i+6:null).filter(x=>x!==null);const lo=Math.min(...indexes),hi=Math.max(...indexes),row=16+i;
 s.getRange(`A${row}`).values=[[arm]];s.getRange(`B${row}:E${row}`).formulas=[[`=AVERAGE('B种子'!C${lo}:C${hi})`,`=STDEV('B种子'!C${lo}:C${hi})`,`=AVERAGE('B种子'!D${lo}:D${hi})`,`=STDEV('B种子'!D${lo}:D${hi})`]];
}
s.getRange('B16:E18').setNumberFormat('0.000');
s.getRange('A21').values=[['完成的实际训练']];s.getRange('A21').format.font={bold:true,color:navy,size:12};
s.getRange('A22:D25').values=[['任务','研究训练记录','实际 epoch','备注'],...['A','B','C'].map(k=>[k,d.research_job_counts[k],d.training_epoch_counts[k],k==='B'?'包含共享前两阶段与各分支训练':'包括未通过方案与复核'])];
s.getRange('A22:D22').format.fill=light;s.getRange('D23:D25').format.columnWidthPx=280;
s.getRange('A28').values=[['B：7,032 条训练、1,679 条验证，9 根 / 3 根轴承完全隔离；这是一次固定划分，不是多折交叉验证。']];
s.getRange('A30').values=[['A：仅 Batch1 拟合；Batch2、Batch3–6 均为开发集；Batch7–10 未读取评测。']];
s.getRange('A32').values=[['C：113,089 条训练、23,049 条验证；新增优化同时守住 RMSE、MAE 与原始 NASA 总分。']];
s.getRange('A34').values=[['三种子标准差描述训练波动，不代表跨设备或隐藏分布的不确定性；未新增平台提交或付费 Qwen 调用。']];
wb.recalculate();
const bmean=s.getRange('B18').values[0][0];if(Math.abs(bmean-B.aggregate.B4_20.means.rmse)>1e-9)throw new Error('Mean formula differs');
// Change-input/recalculate/restore check on a dependent mean.
const ix=br.findIndex(r=>r.arm==='B4_20')+6,cell=sheets.B种子.getRange(`C${ix}`),original=cell.values[0][0];cell.values=[[original+3]];wb.recalculate();if(Math.abs(s.getRange('B18').values[0][0]-bmean-1)>1e-9)throw new Error('Formula propagation failed');cell.values=[[original]];wb.recalculate();
for(const name of names){const range=name==='结果汇总'?'A1:F35':name==='实验方案'?'A1:C12':name==='训练轨迹'?'A1:M12':name==='B种子'?'A1:H18':name==='A实验'?'A1:J30':`A1:${col(Math.min(9,sheets[name].getUsedRange().values[4].length-1))}14`;const preview=await wb.render({sheetName:name,range,scale:1,format:'png'});await fs.writeFile(path.join(out,name+'.png'),new Uint8Array(await preview.arrayBuffer()));}
const file=await SpreadsheetFile.exportXlsx(wb);await file.save(path.join(out,'ABC五组对照与优化结果.xlsx'));
await fs.writeFile(path.join(out,'workbook-verification.json'),JSON.stringify({sheets:names,epochs:d.epochs.length,formula_propagation_passed:true,b4_mean:bmean},null,2));
console.log('EXPORTED',path.join(out,'ABC五组对照与优化结果.xlsx'));
