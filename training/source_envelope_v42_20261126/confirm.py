import sys,json,subprocess,hashlib,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;OUT=ROOT/'output/source_envelope_v42_20261126';SRC=ROOT/'artifacts/contest-abc-source-envelope-v42'
freeze=json.loads((OUT/'confirmation-freeze.json').read_text())
def run(job):
 scenario,flow=job
 for version in ('average-recovery-v41','source-envelope-v42'):
  assert all(hashlib.sha256((SRC/n).read_bytes()).hexdigest()==h for n,h in freeze['source'].items())
  with (OUT/(version+'-B-'+scenario+'-'+flow+'-final.log')).open('w') as f:
   subprocess.run([sys.executable,str(HERE/'replay.py'),version,'B','--scenario',scenario,'--flow',flow,'--tag=-final'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 return scenario+' '+flow
jobs=[(s,f) for s in ('confirm1','confirm2') for f in ('abrupt','gradual','recurring')]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 for result in pool.map(run,jobs):print('COMPLETE',result,flush=True)
