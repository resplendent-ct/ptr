from common import *
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import stage_recovery as sr,source_denoising as dn
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);_,_,b,data=load('B');tr=data['train'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser')
def read(suffix,split):return app.rows_data([json.loads(l) for l in (P/f'sdk-supported-adaptation-v62-B-{suffix}'/'noise'/f'{split}.jsonl').read_text().splitlines()],m)
def features(x):return np.c_[np.sign(x)*np.log1p(abs(x)),np.log(np.maximum(abs(x),1e-10)),no.predict(x),ref._predict_native(x)]
train=read('linux-final','train');f=features(train['x']);cached=[]
for suffix in ('linux-development6','linux-final'):
 d=read(suffix,'validation');x=d['x'];y=d['y'];raw=ref._predict_native(x);p=m.predict(x);inactive=sr.route_indices(m,x)<0;cached.append((suffix,y,p,raw,features(x),inactive))
results=[]
for count in (32,64,96):
 for short_weight in (1.,5.,20.,100.):
  forest=json.loads((OUT/f'B-noise-forest-{count}-{short_weight}.json').read_text());values=np.load(OUT/f'B-noise-forest-{count}-{short_weight}.npz')['values']
  for suffix,y,p,raw,ff,active in cached:
   short=y<=30;target=expert.trees.predict_values(ff,forest,values)
   for amount in (.5,1.):
    for threshold in (0.,30.,60.,120.,240.,500.):
     predicted=np.maximum(0,p+amount*(target-p));pred=np.where((p>=threshold)&active,np.where(p<=30,p,np.clip(predicted,30,p)),p);results.append(dict(config=dict(count=count,short_weight=short_weight,amount=amount,threshold=threshold),suffix=suffix,parent=metrics(y,p),candidate=metrics(y,pred),short_reference=metrics(y[short],raw[short]),short_candidate=metrics(y[short],pred[short])))
(OUT/'B-noise-forest-bounded.json').write_text(json.dumps(results,indent=2))
for suffix in ('linux-development6','linux-final'):
 good=[r for r in results if r['suffix']==suffix and all(r['short_candidate'][k]<=r['short_reference'][k] for k in ('rmse','mae'))];print('FEASIBLE',suffix,len(good),flush=True)
 for r in sorted(good,key=lambda r:r['candidate']['rmse'])[:10]:print(r,flush=True)
