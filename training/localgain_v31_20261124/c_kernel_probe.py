"""Train-only condition-specific smooth residuals without unit/group metadata."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from scipy.linalg import cho_factor,cho_solve
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
from harness_c_v6.features import extra_features
from selection_rules import nasa_score
out=root/'output/localgain_v31_20261124/C-kernel';out.mkdir(exist_ok=True)
model=app.backend('C').load(root/'outputs/prototypes-v26-20261122/selected-C/checkpoint.npz');data=[]
for split in ('train','validation'):
 with (root/'cpu-c-guide-20261110-v1/public'/f'{split}.jsonl').open() as f:d=app.rows_data((json.loads(l) for l in f),model)
 f=extra_features(d['x'],'condition_sensors',model.meta['condition_state']);data.append((d,model.predict(d['x']),f[:,21:].argmax(1),f[:,:21]))
(tr,p,groups,x),(va,pv,vg,xv)=data;base=app.measure('C',model,va)
protocol=dict(baseline=base,fit='source residual targets and numeric source features only; no unit metadata, no validation fitting',centers=128,pca=14,bandwidth_multipliers=[.3,1.,3.],alphas=[1.,10.],caps=[10.,30.],strengths=[.25,.5,1.])
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));heads={(b,a):np.zeros(len(pv)) for b in protocol['bandwidth_multipliers'] for a in protocol['alphas']};states={k:[] for k in heads}
def dist(a,b):return np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
for group in range(6):
 mask=groups==group;use=vg==group;mean=x[mask].mean(0);scale=x[mask].std(0);scale[scale<1e-8]=1.;z=(x[mask]-mean)/scale;zv=(xv[use]-mean)/scale
 pca=PCA(n_components=14,svd_solver='full').fit(z);z=pca.transform(z);zv=pca.transform(zv);km=MiniBatchKMeans(n_clusters=128,n_init=3,random_state=42,batch_size=2048,max_iter=100).fit(z);centers=km.cluster_centers_;cc=dist(centers,centers);band=float(np.median(cc[cc>0]));ds=dist(z,centers);dv=dist(zv,centers);target=(tr['y'][mask]-p[mask])/model.meta['target_scale']
 for b,a in heads:
  bandwidth=band*b;phi=np.exp(-ds/bandwidth);q=np.exp(-dv/bandwidth);kernel=np.exp(-cc/bandwidth);coef=cho_solve(cho_factor(phi.T@phi+a*kernel+np.eye(128)*1e-6),phi.T@target)
  heads[b,a][use]=(q@coef)*model.meta['target_scale'];states[b,a].append(dict(mean=mean.tolist(),scale=scale.tolist(),pca_mean=pca.mean_.tolist(),matrix=pca.components_.T.tolist(),centers=centers.tolist(),bandwidth=bandwidth,coef=coef.tolist()))
 print('group',group,'done',flush=True)
results=[]
for (b,a),prediction in heads.items():
 for cap in protocol['caps']:
  for strength in protocol['strengths']:
   q=np.maximum(0,pv+strength*cap*np.tanh(prediction/cap));e=q-va['y'];s=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),nasa_score=nasa_score(q,va['y']));results.append(dict(bandwidth=b,alpha=a,cap=cap,strength=strength,metrics=s,passes=app.improves('C',s,base)))
 (out/f'state-{b}-{a}.json').write_text(json.dumps(states[b,a]));np.savez_compressed(out/f'pred-{b}-{a}.npz',residual=prediction,parent=pv)
passed=sorted([r for r in results if r['passes']],key=lambda r:r['metrics']['mae'])
(out/'results.json').write_text(json.dumps(dict(protocol=protocol,results=results,passed=passed),indent=2));print(json.dumps(dict(best=passed[:5],best_mae=sorted(results,key=lambda r:r['metrics']['mae'])[:2])),flush=True)
