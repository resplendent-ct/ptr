"""Source-fitted representation ablations; Batch 2/3-6 are development only.

These standalone head probes diagnose invariant features, not submission-ready
models. Final candidates must be zero-initialized extensions of the live parent
with real inherited-backbone continuation. Batch 7-10 is never read.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,copy
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/A_generalization_v19_20261121'
PKG=ROOT/'artifacts/contest-abc-fusion-v17'
PARENT=ROOT/'output/continuation_fusion_v17_20261121/jobs/A-fusion-anchor-lr2e-05-seed42/last.npz'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
import gas_experts,gas_pair
FAMILIES=['log','normalized','shape','kinetics','sensor_centered','double_centered','steady_centered','kinetics_normalized']

def read(p):return json.loads(p.read_text())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
    model=app.backend('A').load(PARENT);data={}
    files={'source':ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl','old':ROOT/'cpu-a-guide-20261110-v1/public/validation.jsonl','new':ROOT/'data/local-temporal-validation-20261121/validation.jsonl'}
    for k,p in files.items():
        rows=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        data[k]=app.rows_data(rows,model)
        data[k]['batches']=np.asarray([r['meta']['source_batch'] for r in rows])
    assert set(data['source']['batches'])=={1} and set(data['old']['batches'])=={2} and set(data['new']['batches'])=={3,4,5,6}
    return model,data,files

def transform(x,kind):
    log=np.log(np.maximum(np.abs(x),1e-6)).reshape(-1,16,8)
    kinetics=log[:,:,2:]-log[:,:,2:].mean(2,keepdims=True)
    if kind=='log':return log.reshape(-1,128)
    if kind=='normalized':return log[:,:,1]
    if kind=='shape':return (log[:,:,2:]-log[:,:,:1]).reshape(-1,96)
    if kind=='kinetics':return kinetics.reshape(-1,96)
    if kind=='sensor_centered':return (log-log.mean(1,keepdims=True)).reshape(-1,128)
    if kind=='double_centered':return (log-log.mean(1,keepdims=True)-log.mean(2,keepdims=True)+log.mean((1,2),keepdims=True)).reshape(-1,128)
    if kind=='steady_centered':
        value=log[:,:,:2];return (value-value.mean(1,keepdims=True)).reshape(-1,32)
    if kind=='kinetics_normalized':return np.concatenate([kinetics.reshape(-1,96),log[:,:,1]],1)
    raise ValueError(kind)

def score(y,p):
    pred=p.argmax(1);conf=np.zeros((6,6),int);np.add.at(conf,(y,pred),1)
    tp=np.diag(conf);support=conf.sum(1);den=support+conf.sum(0)
    f1=np.divide(2.*tp,den,out=np.zeros(6),where=den>0)
    return dict(macro_f1=float(f1.mean()),accuracy=float((pred==y).mean()),recall=np.divide(tp,support,out=np.zeros(6),where=support>0).tolist(),confusion=conf.tolist())

def kernel(x,c,gamma):
    d=np.maximum((x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T,0.)
    return np.exp(-gamma*d)

def run():
    if (OUT/'diagnostic-results.json').exists():raise FileExistsError('Do not overwrite evidence')
    model,d,files=load();OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'diagnostic-protocol.json',dict(created_at=datetime.now(timezone.utc).isoformat(),parent_sha256=sha(PARENT),data={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in files.items()},
        source_only_fit=True,families=FAMILIES,gamma_multipliers=[.5,2.],ridge_alpha=[.1,1.],blend_weights=[.25,.5,.75],
        purpose='Representation diagnostic and development-only model selection; all failed arms retained. Not an independent generalization claim.',sealed_batches_read=False,paid_calls=0,platform_submitted=False))
    source=d['source'];baseline={k:model.predict(v['x']) for k,v in d.items()};records=[];arrays={}
    ablation={}
    for name in ['full','backbone','without_shape','without_toluene','without_pair']:
        m=copy.deepcopy(model)
        if name=='backbone':m.meta.pop('gas_experts',None);m.meta.pop('gas_pair',None)
        elif name=='without_shape':m.meta['gas_experts']['shape_coef']['strength']=0.
        elif name=='without_toluene':m.meta['gas_experts']['toluene_coef']['strength']=0.
        elif name=='without_pair':m.meta['gas_pair']['strength']=0.
        ablation[name]={k:score(v['y'],m.predict(v['x'])) for k,v in d.items() if k!='source'}
    source_targets=np.eye(6)[source['y']]
    for kind in FAMILIES:
        raw=transform(source['x'],kind);mean=raw.mean(0);scale=raw.std(0);scale[scale<1e-12]=1.
        z={k:(transform(v['x'],kind)-mean)/scale for k,v in d.items()}
        for mult in (.5,2.):
            gamma=mult/raw.shape[1];gram=kernel(z['source'],z['source'],gamma)
            for alpha in (.1,1.):
                coef=np.linalg.solve(gram+alpha*np.eye(len(gram)),source_targets)
                name=f'{kind}-g{mult}-a{alpha}';pred={}
                for k in ('old','new'):
                    out=kernel(z[k],z['source'],gamma)@coef
                    p=np.maximum(out,1e-6);p/=p.sum(1,keepdims=True);pred[k]=p
                    arrays[name+'__'+k]=p
                record=dict(id=name,kind=kind,gamma_multiplier=mult,alpha=alpha,standalone={k:score(d[k]['y'],v) for k,v in pred.items()},blends={})
                for w in (.25,.5,.75):record['blends'][str(w)]={k:score(d[k]['y'],(1-w)*baseline[k]+w*pred[k]) for k in pred}
                records.append(record)
    save(OUT/'diagnostic-results.json',dict(ablation=ablation,probes=records,source_only_fitting=True,old_and_new_are_development=True,sealed_test_scored=False))
    np.savez_compressed(OUT/'diagnostic-predictions.npz',**arrays)
    print('ABLATION',json.dumps({a:{s:{k:m[k] for k in ('macro_f1','accuracy')} for s,m in v.items()} for a,v in ablation.items()}))
    ranked=[]
    for r in records:
        for label,m in [('standalone',r['standalone'])]+list(r['blends'].items()):
            ranked.append(dict(id=r['id'],mix=label,old={k:m['old'][k] for k in ('macro_f1','accuracy')},new={k:m['new'][k] for k in ('macro_f1','accuracy')}))
    print('TOP_NEW',json.dumps(sorted(ranked,key=lambda r:-r['new']['macro_f1'])[:12]))
    guarded=[r for r in ranked if r['old']['macro_f1']>=ablation['full']['old']['macro_f1']-1e-12 and r['old']['accuracy']>=ablation['full']['old']['accuracy']-1e-12]
    print('TOP_OLD_GUARDED',json.dumps(sorted(guarded,key=lambda r:-r['new']['macro_f1'])[:8]))

if __name__=='__main__':run()
