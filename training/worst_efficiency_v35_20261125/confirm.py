import sys,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/worst_efficiency_v35_20261125';SRC=ROOT/'artifacts/contest-abc-worst-efficiency-v35'
manifest=json.loads((OUT/'confirmation-freeze.json').read_text())
for name,digest in manifest['source'].items():assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest
for scenario in ('confirm1','confirm2'):
 for version in ('stage-recovery-v34','worst-efficiency-v35'):
  with (OUT/f'{version}-{sys.argv[1]}-{scenario}.log').open('w') as f:
   subprocess.run([sys.executable,str(Path(__file__).parent/'replay.py'),version,sys.argv[1],'--scenario',scenario],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
print('CONFIRM COMPLETE',sys.argv[1],flush=True)
