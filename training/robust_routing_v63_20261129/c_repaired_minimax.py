from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
from scipy.optimize import minimize
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];means=np.asarray(g['condition']['sensor_mean']);scales=np.asarray(g['condition']['sensor_scale']);precision=np.asarray(g['precision']);diag=np.diagonal(precision,axis1=1,axis2=2);constant=np.asarray(ref.meta['source_baseline_recovery']['constant_mask']);labs,zz,*_=analyze(ref,tr['x']);threshold=np.stack([np.maximum(np.quantile(abs(zz[labs==k]@precision[k])/np.sqrt(diag[k]),.975,axis=0),.1) for k in range(6)])
def repaired(q,p):
 labels,z,_,_,strong=analyze(ref,q);residual=np.einsum('ni,nij->nj',z,precision[labels]);normal=np.where(constant[labels],0.,abs(residual)/np.sqrt(diag[labels])/threshold[labels]);col=normal.argmax(1);use=(~strong)&(normal[np.arange(len(q)),col]>1.)&(sr.route_indices(m,q)<0);ix=np.flatnonzero(use);u=z.copy();u[ix,col[ix]]-=residual[ix,col[ix]]/diag[labels[ix],col[ix]];fixed=q.copy();fixed[:,vi]=u*scales[labels]+means[labels];out=p.copy()
 if len(ix):out[ix]+=.75*(ref.predict(fixed[ix])-p[ix])
 return out

bins=np.array([30.,60.,100.,150.,225.]);n=72;rng=np.random.default_rng(630211);ids=rng.choice(len(tr['y']),4096,replace=False);x=tr['x'][ids];y=tr['y'][ids];clean=metrics(y,m.predict(x))['rmse'];cache=OUT/'C-repaired-minimax-data.npz'
if cache.exists():
 z=np.load(cache);A=z['A'];B=z['B'];base=z['base'];anchor=z['anchor'];gaps=z['gaps']
else:
 aa=[];bb=[];bases=[];anchors=[];gaps=[]
 for seed in (630213,630219,630223,630229,630233,630241,630251,630263):
  for mag in (.005,.01,.03,.08,.3,.9):
   for kind in ('gain','offset','noise','sparse','student','drop'):
    q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=repaired(q,m.predict(q));raw=b.predict(q);labels,_,_,_,strong=analyze(ref,q);strong&=sr.route_indices(m,q)<0;delta=np.where(strong,p-raw,0.);start=np.where(strong,raw,p);ix=2*(6*labels+np.digitize(raw,bins))+(delta<0);br=metrics(y,raw)['rmse']
    if br-clean<=1e-3 or not np.any(strong):continue
    aa.append(np.bincount(ix,weights=delta*delta,minlength=n)/len(y));bb.append(np.bincount(ix,weights=2*(start-y)*delta,minlength=n)/len(y));anchors.append(np.mean((start-y)**2));bases.append(br);gaps.append(br-clean)
  print('SOURCE',seed,flush=True)
 A=np.asarray(aa);B=np.asarray(bb);base=np.asarray(bases);anchor=np.asarray(anchors);gaps=np.asarray(gaps);np.savez(cache,A=A,B=B,base=base,anchor=anchor,gaps=gaps)
def calc(w):
 rmse=np.sqrt(np.maximum(1e-9,anchor+A@(w*w)+B@w));g=(base-rmse)/gaps;jac=-(A*(2*w)+B)/(2*rmse[:,None]*gaps[:,None]);return g,jac
fits=[]
for floor in (0.,.02,.05):
 def obj(z):
  g,j=calc(z[:n]);return -5*g.mean()-5/3*z[-1]+1e-3*np.mean((z[:n]-1)**2),np.r_[-5*j.mean(0)+2e-3*(z[:n]-1)/n,-5/3]
 def con(z):
  g,j=calc(z[:n]);return g-z[-1],np.c_[j,-np.ones(len(g))]
 start=np.r_[np.ones(n)*.5,floor];fit=minimize(lambda z:obj(z)[0],start,jac=lambda z:obj(z)[1],bounds=[(-.1,1.5)]*n+[(floor,1)],constraints=[dict(type='ineq',fun=lambda z:con(z)[0],jac=lambda z:con(z)[1])],method='SLSQP',options=dict(maxiter=500,ftol=1e-10));w=fit.x[:n];result=dict(floor=floor,success=bool(fit.success),minimum_gain=float(calc(w)[0].min()),mean_gain=float(calc(w)[0].mean()),weights=w.tolist(),training_rows=len(y),source_rows=len(tr['y']),source_only=True,source_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest());print('FIT',floor,result['success'],result['minimum_gain'],result['mean_gain'],flush=True);fits.append(result)
if any(f['success'] for f in fits):
 ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));records=[[] for _ in fits]
 for seed,mag,kind in specs((621101,623301,627301,627307)):
  q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=repaired(q,m.predict(q));raw=b.predict(q);labels,_,_,_,strong=analyze(ref,q);ix=2*(6*labels+np.digitize(raw,bins))+((p-raw)<0)
  for fit,rows in zip(fits,records):
   pred=np.where(strong,raw+np.asarray(fit['weights'])[ix]*(p-raw),p);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pred)]}))
 result=[dict(fit=f,summary=summarize(r),cases=r) for f,r in zip(fits,records)]
else:result=fits
(OUT/'C-repaired-minimax.json').write_text(json.dumps(result,indent=2))
for r in result:print(r.get('fit',{}).get('floor'),r.get('summary',r),flush=True)
