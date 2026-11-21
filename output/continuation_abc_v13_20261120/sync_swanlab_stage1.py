import argparse,json,hashlib,importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'training'))
from swanlab_profiles import canonical_config

def read(p):return json.loads(p.read_text())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def upload(payload):
 import swanlab
 swanlab.login(save=False);folder=OUT/'swanlab';receipts=read(folder/'receipts.json') if (folder/'receipts.json').exists() else {}
 for e in payload['experiments']:
  name=e['name'];fingerprint=digest(e)
  if name in receipts:assert receipts[name]['payload_sha256']==fingerprint;continue
  active=folder/(name+'.active.json')
  if active.exists():raise RuntimeError('Reconcile pending upload: '+name)
  run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=name,mode='online',logdir=str(folder/'logs'),config=canonical_config(e['config']),description=e['description'],tags=['v13','20261120','local-validation','no-platform-submit'])
  receipt=dict(run_id=run.id,url=run.url,profile=e['config']['profile'],payload_sha256=fingerprint);save(active,receipt)
  for p in e['points']:swanlab.log(p['values'],step=p['step'])
  swanlab.finish();receipts[name]=receipt;save(folder/'receipts.json',receipts);print('UPLOADED',name,receipt['url'],flush=True)

def verify(payload):
 spec=importlib.util.spec_from_file_location('verified_transport',ROOT/'training/qwen_lora_20261118/sync_swanlab.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.OUT=OUT;mod.verify(payload)


def build():
 experiments=[]
 for key in 'BC':
  points=[];catalog=[]
  folders=([OUT/'C-start'] if key=='C' else [])+sorted((OUT/(key+'-mlp')).glob('*'))+(sorted((OUT/'B-capacity').glob('*')) if key=='B' else [])
  for folder in folders:
   p=folder/'training.json'
   if not p.exists():continue
   r=read(p);catalog.append(dict(candidate=folder.name,parent=r['parent'],selected=r['selected'],best_epoch=r['best_epoch'],epochs=r['epochs'],evidence_sha256=sha(p)))
   for e in r['trace']:
    points.append(dict(step=len(points)+1,values={'validation/rmse':e['metrics']['rmse'],'validation/mae':e['metrics']['mae'],'train/loss':e['loss'],'train/backbone_steps':e['steps'],'candidate':len(catalog),'candidate_epoch':e['epoch']}))
  experiments.append(dict(name=key+'-v13-continuation-probes-stage1-20261120',description='真实父检查点续训候选，包括未采纳方案；每 step 为一个真实训练 epoch。新外部验证集尚未用于评估或选型。',config=dict(profile=key+'-Tuning',point_semantics='one actual epoch per step across explicitly catalogued candidate continuations',candidate_catalog=catalog,source_fit='official public training only',development_validation='original official public validation repeatedly used for selection',external_validation_used=False,platform_submitted=False,paid_model_calls=0,not_final=True),points=points))
 return dict(experiments=experiments)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--upload',action='store_true');ap.add_argument('--verify',action='store_true');a=ap.parse_args();payload=build();p=OUT/'swanlab/payload.json'
 if not a.upload and not a.verify:save(p,payload);print([(e['name'],len(e['points'])) for e in payload['experiments']])
 else:
  assert read(p)==payload
  if a.upload:upload(payload)
  if a.verify:verify(payload)
