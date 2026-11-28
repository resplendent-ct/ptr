from prototypes import *
from scipy.optimize import minimize

def basis(x,state,kind):
 z=(features(x,state['geometry'])-state['mean'])/state['scale'];columns=[np.ones((len(z),1)),np.clip(z,-8,8)]
 if kind=='kernel':
  for centers,var in zip(state['centers'],state['variance']):
   distance=np.sum((z[:,None,:]-centers[None,:,:])**2/var,axis=2)/z.shape[1];columns.append(np.exp(-distance*.5))
 return np.concatenate(columns,axis=1)

def softmax(z):z=z-z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
def fit_residual(phi,p,y,ridge,mix):
 logits=np.log(np.clip(p,1e-8,1));target=(1-mix)*p+mix*np.eye(6)[y];weights=np.ones(len(y))/len(y)
 def objective(w):
  w=w.reshape(phi.shape[1],6);pred=softmax(logits+phi@w);loss=-np.sum(weights[:,None]*target*np.log(np.maximum(pred,1e-12)))+.5*ridge*np.sum(w*w);gradient=phi.T@((pred-target)*weights[:,None])+ridge*w;return float(loss),gradient.ravel()
 r=minimize(objective,np.zeros(phi.shape[1]*6),jac=True,method='L-BFGS-B',options=dict(maxiter=120,ftol=1e-10,gtol=1e-7))
 return r.x.reshape(phi.shape[1],6),dict(success=bool(r.success),iterations=int(r.nit),message=str(r.message))

seed=541331;m,tr,va,_=dataset();splits={}
for b in range(3,11):
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.;bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);splits[b]=[subset(d,v) for v in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
old=json.loads((ROOT/f'output/robust_methods_v54_20261128/frozen-{seed}-v54/report.json').read_text());results={};protocol=dict(seed=seed,kind=['kernel'],ridge=[.01],mix=[1.],strength=[.5,1.],protection=['sparse100','sparse200','inherited_specialist'],scope='Source-only residual multinomial boosting with inherited probabilities as offsets; validation/test never fits W')
(OUT/'protected-protocol.json').write_text(json.dumps(protocol,indent=2))
for row in old:
 b=row['batch'];model=app.backend('A').load(ROOT/row['checkpoint']);train=dict(x=np.concatenate([tr['x']]+[splits[j][0]['x'] for j in range(3,b+1)]),y=np.concatenate([tr['y']]+[splits[j][0]['y'] for j in range(3,b+1)]))
 tests=dict(current=splits[b][2],validation=dict(x=np.concatenate([va['x']]+[splits[j][1]['x'] for j in range(3,b+1)]),y=np.concatenate([va['y']]+[splits[j][1]['y'] for j in range(3,b+1)])))
 if b==10:tests.update({f'history-{j}':splits[j][2] for j in range(3,10)})
 parents={name:model.predict(d['x']) for name,d in tests.items()};source=model.predict(train['x']);parent_scores={name:app.measure('A',model,d,prediction=parents[name]) for name,d in tests.items()};state=fit(train['x'],train['y'],4,8)
 for kind in protocol['kind']:
  phi=basis(train['x'],state,kind);cache={name:basis(d['x'],state,kind) for name,d in tests.items()}
  for ridge in protocol['ridge']:
   for mix in protocol['mix']:
    coef,status=fit_residual(phi,source,train['y'],ridge,mix)
    for strength in protocol['strength']:
     for protection in protocol['protection']:
      protected=np.where(np.bincount(train['y'],minlength=6)<int(protection[6:]))[0] if protection.startswith('sparse') else np.array([model.meta['classes'].index('Toluene')]) if 'toluene_coef' in model.meta.get('gas_experts',{}) else np.array([],dtype=int)
      name=f'{kind}-s{strength}-{protection}';entry=results.setdefault(name,dict(spec=dict(kind=kind,ridge=ridge,mix=mix,strength=strength,protection=protection),cases=[],fit=[]));entry['fit'].append(status)
      for label,d in tests.items():
       base=parents[label];extra=softmax(np.log(np.clip(base,1e-8,1))+strength*cache[label]@coef);active=np.all(d['x'][:,state['positive']]>0,axis=1)&~np.isin(base.argmax(1),protected)&~np.isin(extra.argmax(1),protected);pred=np.where(active[:,None],extra,base);entry['cases'].append(dict(batch=b,split=label,protected=protected.tolist(),parent=parent_scores[label],candidate=app.measure('A',model,d,prediction=pred)))
 (OUT/'protected-results.json').write_text(json.dumps(results,indent=2));print(b,'screened',flush=True)
summary=[]
for name,r in results.items():
 cases=[c for c in r['cases'] if c['split']=='current'];hist=[c for c in r['cases'] if c['split'].startswith('history')];validation=[c for c in r['cases'] if c['split']=='validation'];agg={w:{metric:dict(mean=float(np.mean([c[w][metric] for c in cases])),worst=float(min(c[w][metric] for c in cases))) for metric in ['macro_f1','accuracy']} for w in ['parent','candidate']}
 passed=all(agg['candidate'][k][v]>=agg['parent'][k][v]-1e-12 for k in ['macro_f1','accuracy'] for v in ['mean','worst'])
 summary.append(dict(name=name,spec=r['spec'],passed=passed,aggregate=agg,current_regressions=sum(c['candidate']['macro_f1']<c['parent']['macro_f1']-1e-12 for c in cases),historical_regressions=sum(c['candidate']['macro_f1']<c['parent']['macro_f1']-1e-12 for c in hist),validation_regressions=sum(c['candidate']['macro_f1']<c['parent']['macro_f1']-1e-12 for c in validation),all_fits_converged=all(a['success'] for a in r['fit'])))
summary.sort(key=lambda r:(r['passed'],r['aggregate']['candidate']['macro_f1']['mean']),reverse=True);(OUT/'protected-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary[:6]),flush=True)
