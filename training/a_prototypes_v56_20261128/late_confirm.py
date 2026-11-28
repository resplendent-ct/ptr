from pathlib import Path
import subprocess,json,os,sys,hashlib
R=Path(__file__).resolve().parents[2];O=R/'output/a_prototypes_v56_20261128';sources={'baseline':R/'artifacts/contest-abc-conditional-recovery-v55','candidate':R/'artifacts/contest-abc-a-residual-v56'}
protocol=dict(seeds=[733591,739597],batches=list(range(3,11)),scope='Predeclared new partitions of known public labels; actual inherited-model continuation; not independent hidden/platform data',source_hashes={tag:{str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in src.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_')} for tag,src in sources.items()},acceptance='Current and final historical mean and worst F1/accuracy must not regress versus locked v55; parameter and file budgets retained')
(O/'late-fresh-protocol.json').write_text(json.dumps(protocol,indent=2))
for i,seed in enumerate(protocol['seeds']):
 for tag in (['baseline','candidate'] if i==0 else ['candidate','baseline']):
  env=dict(os.environ,A_RESEARCH_SOURCE=str(sources[tag]));log=O/f'fresh-{seed}-{tag}.log'
  with log.open('w') as f:subprocess.run([sys.executable,str(Path(__file__).with_name('actual_replay.py')),str(seed),tag],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  print(seed,tag,'complete',flush=True)
