import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';SRC=ROOT/'artifacts/contest-abc-recovery-qwen-v38';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import stream_contract as v
import test_prediction_contract as contract
report=dict(image=v.NEW,image_id=v.identity(v.NEW),cpu_limit=1,network='none',frozen={},adapted={},isolated={})
for key,pack in v.PACKAGES.items():
 cp=ROOT/f'outputs/efficiency-v33-20261124/selected-{key}/checkpoint.npz';m=app.backend(key).load(cp);rows=contract.rows(ROOT/pack/'public/validation.jsonl');data=app.rows_data(rows,m);expected=m.predict(data['x']);ids=np.linspace(0,len(rows)-1,128,dtype=int).tolist()
 report['frozen'][key]=v.stream(v.NEW,key,rows,list(range(len(rows))),expected)
 flow='recurring' if key=='A' else 'gradual';scenario='confirm1' if key=='A' else 'confirm2';r=json.loads((OUT/f'score-aligned-v37-{key}-{scenario}-{flow}/report.json').read_text());adapted=ROOT/r['rounds'][-1]['checkpoint'];model=app.backend(key).load(adapted);paths=[json.loads(p) for p in model.meta.get('raw_paths',model.meta['paths'])]
 with (ROOT/pack/'public/train.jsonl').open() as f:train=app.rows_data((json.loads(s) for s in f),m)
 mixed=copy.deepcopy(rows);d=data['x'].shape[1];xx=data['x'].copy()
 for j,level in enumerate((0.,.25,.5,.75,1.)):
  rng=np.random.default_rng(19031 if key=='A' else 21001);mag=(.25 if key=='A' else .35)*level;g=np.ones(d);b=np.zeros(d)
  if key=='A':g=np.repeat(np.exp(rng.uniform(-mag,mag,16)),8);g[np.arange(16)*8+1]=1.
  elif key=='B':g=np.exp(rng.uniform(-mag,mag,d))
  else:
   b=rng.uniform(-mag,mag,d)*train['x'].std(0)
   for i,path in enumerate(paths):
    if path[0][1]=='settings':b[i]=0
  xx[j::5]=xx[j::5]*g+b
 for row,x in zip(mixed,xx):
  for path,value in zip(paths,x):
   obj=row['inputs']
   for _,token in path[:-1]:obj=obj[token]
   obj[path[-1][1]]=float(value)
 sd=app.rows_data(mixed,model)
 report['adapted'][key]=dict(checkpoint=str(adapted.relative_to(ROOT)),memories=len(model.meta.get('input_alignment',{}).get('memories',[])),mixed=v.stream(v.NEW,key,mixed,list(range(len(mixed))),model.predict(sd['x']),adapted.parent),clean_reordered=v.stream(v.NEW,key,rows,ids[::-1]+ids[:8]*2,model.predict(data['x']),adapted.parent))
 for label,checkpoint,input_rows,model in [('frozen',cp,rows,m),('adapted',adapted,mixed,model)]:
  folder=OUT/'isolated'/key/label;folder.mkdir(parents=True);candidate=folder/'candidate';descriptor=app.package_candidate(key,checkpoint,candidate);checked={}
  for case in ('nested','outside','unset'):
   mounts,selected=contract.layout(folder/case,checkpoint,case,artifact=candidate);checked[case]=contract.stream(contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,[input_rows[i] for i in ids[:24]],model)
  mounts,selected=contract.layout(folder/'missing',checkpoint,'missing',artifact=candidate);checked['missing']=contract.failure(contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),input_rows[0],model.meta['task'])
  report['isolated'][key+'-'+label]=dict(files=1+len(descriptor['code_paths']),cases=checked)
 (OUT/'linux-verification.json').write_text(json.dumps(report,indent=2));print('PASSED',key,flush=True)
report['passed']=True;(OUT/'linux-verification.json').write_text(json.dumps(report,indent=2));print('LINUX VERIFIED',flush=True)
