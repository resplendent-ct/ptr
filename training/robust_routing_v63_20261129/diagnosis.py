from common import *
import stage_recovery as sr,source_denoising as dn
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129'
def selected(key):
 r=json.loads((P/f"sdk-supported-adaptation-v62-{key}-linux-{'final' if key=='B' else 'release'}/report.json").read_text());return app.backend(key).load(ROOT/r['rounds'][-1]['checkpoint'])
key=sys.argv[1];m=selected(key);_,v58,b,data=load(key);tr=data['train'];v=data['validation'];y=v['y'];short=y<=30;ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);out=[]
cases=[(0,0.,'clean'),(627307,.01,'sparse'),(627301,.08,'offset'),(627301,.3,'offset'),(627301,.01,'gain'),(627307,.08,'sparse'),(627307,.08,'gain'),(627301,.08,'noise')]
for seed,mag,kind in cases:
 x=expert.perturb(key,v['x'],tr['x'],m,seed,mag,kind);pred=m.predict(x);routes=sr.route_indices(m,x)
 row=dict(seed=seed,mag=mag,kind=kind,route_fractions={str(k):float(np.mean(routes==k)) for k in np.unique(routes)},metrics={'parent':metrics(y,pred),'original':metrics(y,b.predict(x)),'identity':metrics(y,ref.predict(x))})
 if key=='C':
  info=analyze(ref,x);label,z,d,outside,strong=info;g=ref.meta['source_support_guard'];s=ref.meta['source_baseline_recovery'];vi=g['condition']['sensor_indices'];constant=np.asarray(s['constant_mask'])[label];raw=x[:,vi];lo=np.asarray(s['lower'])[label];hi=np.asarray(s['upper'])[label];pad=np.asarray(s['padding']);bad=constant&((raw<lo-pad)|(raw>hi+pad))
  row['strong_fraction']=float(strong.mean());row['bad_constant_count_quantiles']=np.quantile(bad.sum(1),[0,.5,1]).tolist()
  no_score=copy.deepcopy(ref);no_score.meta['source_score_expert']['amount']=0.;no_cons=copy.deepcopy(no_score);no_cons.meta.pop('c_rmse_consistency',None)
  row['metrics'].update(no_score=metrics(y,no_score.predict(x)),no_consistency=metrics(y,no_cons.predict(x)))
  for style in ('mid','clip'):
   fixed=x.copy();fixed[:,vi]=np.where(bad,(lo+hi)/2 if style=='mid' else np.minimum(hi,np.maximum(lo,raw)),raw)
   pr=m.predict(fixed);row['metrics']['repair_'+style]=metrics(y,pr);row['repair_'+style+'_strong']=float(analyze(ref,fixed)[-1].mean())
 else:
  for mode in ('no_denoise','legacy_route','union_route','no_shrink'):
   q=copy.deepcopy(m);orig=dn.physical_route
   if mode=='no_denoise':q.meta['input_alignment'].pop('inactive_denoiser',None)
   elif mode=='legacy_route':dn.physical_route=lambda model,x,routes:routes
   elif mode=='union_route':q.meta['source_denoising']['version']=2
   else:
    q.meta['source_denoising']['version']=2;dn.physical_route=lambda model,x,routes:orig(model,x,np.full(len(x),-1,dtype=int))
   p=q.predict(x);row['metrics'][mode]=metrics(y,p);row['metrics'][mode+'_short']=metrics(y[short],p[short]);dn.physical_route=orig
 out.append(row);print(json.dumps(row),flush=True)
(OUT/f'diagnosis-{key}.json').write_text(json.dumps(out,indent=2))
