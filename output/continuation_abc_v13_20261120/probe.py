import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;PKG=ROOT/'artifacts/contest-abc-historical-v13'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
import numpy as np
PACK={'B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
def setup(key):
 path=(ROOT/'output/continuation_a_v12_20261120/final-rounds/B/round-3/candidate/checkpoint.npz') if key=='B' else OUT/'C-start/checkpoint.npz'
 path=Path(os.environ.get('PROBE_PARENT',path))
 m=app.backend(key).load(path)
 data={s:app.rows_data([json.loads(l) for l in (ROOT/PACK[key]/'public'/(s+'.jsonl')).read_text().splitlines()],m) for s in ('train','validation')}
 return m,data
def mlp(key):
 m,data=setup(key);base=app.plans_for(key,m,data['train']);p=base['clean_polish'];jobs=[]
 if key=='C':
  jobs=[('clean',{}),('lr5',{'learning_rate':.0005}),('lr1',{'learning_rate':.001}),('decay',{'learning_rate':.001,'lr_decay_epochs':48,'lr_end_ratio':.1}),('mix',{'learning_rate':.001,'mixup_alpha':.1,'mixup_probability':.5}),('pairs',{'learning_rate':.0005,'pair_weight':.2,'local_cycles':40.}),('balanced',{'learning_rate':.0005,'balance_power':.25})]
 else:
  jobs=[('pair02',{'pair_weight':.2,'pair_local_minutes':120.}),('pair05',{'pair_weight':.5,'pair_local_minutes':120.}),('balanced',{'balance_power':.25}),('group_mean',{'group_mean_weight':.1}),('huber',{'huber_delta':1.,'learning_rate':.0001})]
 report=[]
 for name,changes in jobs:
  folder=OUT/(key+'-mlp')/name;folder.mkdir(parents=True,exist_ok=True)
  if (folder/'result.json').exists():continue
  plan=dict(p,**changes);r=app.execute(key,copy.deepcopy(m),data['train'],data['validation'],plan,folder,600)
  summary=dict(name=name,plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')})
  app.write_json(folder/'result.json',summary);print(json.dumps(summary),flush=True);report.append(summary)
def tree(key):
 import xgboost as xgb
 m,d=setup(key);raw={s:d[s]['x'] for s in d};pred={s:m.predict(raw[s]) for s in d}
 feat={s:np.concatenate([raw[s],m.normalized(raw[s])],axis=1).astype('float32') for s in d}
 folder=OUT/(key+'-tree-probes'+os.environ.get('PROBE_STAGE',''));folder.mkdir(exist_ok=True)
 for depth in (2,3,5):
  for balance in (0.,.25):
   name=f'd{depth}-b{balance}';path=folder/(name+'.json')
   if path.exists():continue
   _,inv,cnt=np.unique(d['train']['groups'],return_inverse=True,return_counts=True);w=cnt[inv].astype(float)**-balance;w/=w.mean()
   train=xgb.DMatrix(feat['train'],label=d['train']['y'],base_margin=pred['train'],weight=w)
   val=xgb.DMatrix(feat['validation'],label=d['validation']['y'],base_margin=pred['validation'])
   history={};start=time.monotonic()
   boost=xgb.train(dict(objective='reg:squarederror',eval_metric=['rmse','mae'],eta=.04,max_depth=depth,min_child_weight=10 if key=='B' else 20,subsample=.9,colsample_bytree=.9,reg_lambda=3.,reg_alpha=.1,seed=20261120,nthread=1,tree_method='hist',max_bin=128),train,num_boost_round=400,evals=[(val,'validation')],evals_result=history,verbose_eval=False)
   errors=np.array(history['validation']['rmse']);maes=np.array(history['validation']['mae']);limit=app.measure(key,m,d['validation'])['mae'];eligible=np.where(maes<=limit)[0];index=int(eligible[np.argmin(errors[eligible])]) if len(eligible) else -1
   best=dict(rmse=float(errors[index]),mae=float(maes[index])) if index>=0 else None
   r=dict(name=name,kind='diagnostic_source_residual_fixed_parent_not_final_continuation',best=best,trees=index+1,seconds=time.monotonic()-start,history=history)
   app.write_json(path,r);boost.save_model(folder/(name+'.ubj'));print(json.dumps({k:v for k,v in r.items() if k!='history'}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('kind');args=p.parse_args();globals()[args.kind](args.task)
