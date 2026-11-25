from pathlib import Path
import subprocess,sys,time,json
root=Path(__file__).resolve().parents[2];out=root/'output/recovery_qwen_v38_20261125';p=Path(__file__).parent
for name in ('linux-verification.json','guard-verification.json'):
 assert json.loads((out/name).read_text())['passed'],name
subprocess.run([sys.executable,str(p/'run_resources.py')],cwd=root,check=True)
