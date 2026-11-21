"""Create a 90-second evidence-based offline Harness walkthrough, no invented UI."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess,textwrap
R=Path(__file__).resolve().parents[2];O=R/'output/platform_margin_v21_20261121';D=O/'demo-frames';D.mkdir(exist_ok=True)
q=json.loads((O/'live-qwen-round/result.json').read_text());v=json.loads((O/'linux-verification.json').read_text())
slides=[('01  从官方父检查点继续训练',['Harness v21 / 本地工作流演示 / 2026-11-21','训练仅使用 Batch 1：445 行','Batch 3-6：4244 行，反复使用的开发集','Batch 7-10：封存，未读取和评分']),('02  分阶段续训',['capacity64 → shape_pair → margin_features','新增分支从零输出开始，父函数迁移差异 0','margin_features：固定 64 epoch','继承骨干参数和 Adam 状态，逐 epoch 校验变化']),('03  一次真实 Qwen 决策',['实际 SDK Round.model → 本地适配器 → PyTRIO Sampler','真实请求数：1；输入 token：1993；输出 token：21','Qwen 选择：fusion_lr2e-06','真实服务响应已保存；call_id 为本地关联编号']),('04  真实训练与保留',['完成 16 epoch；step 440 → 504；epoch 110 → 126','每个 epoch 的 w1 / b1 / w2 / b2 都发生变化','训练端点：90.48% accuracy / 0.875241 Macro-F1','保留父模型：90.57% accuracy / 0.876448 Macro-F1']),('05  最终 Linux 镜像接口',['Linux/amd64 · SDK 1.0.4 · 无网络 · 只读 · 2 CPU / 4 GiB','A/B/C 实际 CLI 训练与独立预测均通过','nested / outside / default 挂载路径均通过','按输入逐行 flush；缺失检查点不输出预测']),('06  结果与限制',['Batch 3 / 4 / 5 / 6：94.14% / 86.34% / 77.66% / 89.52%','90% 目标为合并准确率，不表示每批均达到 90%','旧 Batch 2 有退步；B/C 历史本地权重保留','此视频展示本地证据；平台隐藏成绩尚未知'])]
font='/System/Library/Fonts/Supplemental/Arial Unicode.ttf';ft=ImageFont.truetype(font,42);fb=ImageFont.truetype(font,27);fs=ImageFont.truetype(font,19)
for i,(title,lines) in enumerate(slides,1):
 im=Image.new('RGB',(1280,720),'#f5f7fa');d=ImageDraw.Draw(im);d.rectangle((0,0,22,720),fill='#416b92');d.text((68,65),title,font=ft,fill='#203347')
 for j,line in enumerate(lines):d.text((72,175+j*93),line,font=fb,fill='#243d55')
 d.line((70,620,1210,620),fill='#bac8d5',width=2);d.text((72,648),'ptr / v21 · 离线 Harness 演示，含一次真实 Qwen 调用证据',font=fs,fill='#60778c');d.text((1160,648),f'{i}/6',font=fs,fill='#60778c');im.save(D/f'{i:02}.png')
ffmpeg=subprocess.check_output([str(R/'.venv/bin/python'),'-c','import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True).strip()
subprocess.run([ffmpeg,'-y','-framerate','1/15','-i',str(D/'%02d.png'),'-vf','fps=24,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','23','-movflags','+faststart',str(O/'demo.mp4')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
print('Demo created: 6 slides, 90 seconds')
