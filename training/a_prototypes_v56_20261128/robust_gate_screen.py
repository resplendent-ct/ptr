from common import *
import a_source_residual as ar
seed=683537;m,tr,va,_=dataset();splitsets={}
for b in range(3,11):
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.;v=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);splitsets[b]=[subset(d,v<.32),subset(d,(v>=.32)&(v<.4)),subset(d,v>=.4)]
reports={label:json.loads((OUT/f'frozen-{seed}-{label}/report.json').read_text()) for label in ('baseline','candidate')}
stress=json.loads((OUT/'a-final-stress.json').read_text())
protocol=dict(amounts=[0,.125,.25,.5,.75,1],distance_quantiles=[None,.9,.95,.99],scope='Development ablation on already observed public partitions and perturbations; thresholds fit only source geometry; not confirmation')
(OUT/'robust-gate-development-protocol.json').write_text(json.dumps(protocol,indent=2));rows=[]
for b in range(3,11):
 models={label:app.backend('A').load(ROOT/next(r['checkpoint'] for r in rs if r['batch']==b)) for label,rs in reports.items()};model=models['candidate'];source=combine([tr]+[splitsets[k][0] for k in range(3,b+1)])
 def distance(x):
  z=ar.features(model,x);c=model.params['ars_centers'].reshape(6,4,24);v=model.params['ars_variance'];return np.min(np.sum((z[:,None,None,:]-c[None,:,:,:])**2/v[None,:,None,:],axis=3)/24,axis=(1,2))
 limits={q:np.quantile(distance(source['x']),q) if q else np.inf for q in protocol['distance_quantiles']}
 cases=[('current',splitsets[b][2])]
 if b==10:cases += [(f'history-{k}',splitsets[k][2]) for k in range(3,11)]
 for row in stress['cases']:
  if row['batch']!=b:continue
  data=splitsets[b][2];x=data['x'].copy();rng=np.random.default_rng(row['seed']);mag=row['magnitude'];kind=row['kind']
  if kind.startswith('sensor_'):
   gain=np.repeat(np.exp(rng.uniform(-mag,mag,16)),8)
   if kind=='sensor_signal_gain':gain[np.arange(16)*8+1]=1.
   x*=gain
  elif kind=='relative_noise':x*=np.exp(rng.uniform(-mag,mag,x.shape))
  else:x+=rng.uniform(-mag,mag,x.shape[1])*splitsets[b][0]['x'].std(0)
  cases.append(('stress',dict(data,x=x)))
 for label,data in cases:
  old=metrics(models['baseline'],data);base=model._predict_without_source_residual(data['x']);full=ar.combine(model,data['x'],base);dist=distance(data['x'])
  for amount in protocol['amounts']:
   pred=ar.softmax((1-amount)*np.log(np.maximum(base,1e-12))+amount*np.log(np.maximum(full,1e-12)))
   for q,limit in limits.items():
    p=np.where((dist<=limit)[:,None],pred,base);rows.append(dict(batch=b,split=label,amount=amount,quantile=q,old=old,new=app.measure('A',model,data,prediction=p)))
 print(b,'done',flush=True)
summary=[]
for a in protocol['amounts']:
 for q in protocol['distance_quantiles']:
  entry=dict(amount=a,quantile=q,metrics={})
  for label in ('current','history','stress'):
   rs=[r for r in rows if r['amount']==a and r['quantile']==q and r['split'].startswith(label)];entry['metrics'][label]={}
   for metric in ('macro_f1','accuracy'):
    old=np.array([r['old'][metric] for r in rs]);new=np.array([r['new'][metric] for r in rs]);entry['metrics'][label][metric]=dict(old_mean=old.mean(),new_mean=new.mean(),old_worst=old.min(),new_worst=new.min(),regressions=int((new<old-1e-12).sum()))
  summary.append(entry)
(OUT/'robust-gate-development-summary.json').write_text(json.dumps(summary,indent=2));(OUT/'robust-gate-development-results.json').write_text(json.dumps(rows,indent=2))
for r in summary: print(r['amount'],r['quantile'],[(k,round(v['macro_f1']['new_mean'],4),round(v['macro_f1']['new_worst'],4)) for k,v in r['metrics'].items()])
