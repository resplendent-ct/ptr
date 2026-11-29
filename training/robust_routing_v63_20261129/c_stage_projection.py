from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);g=ref.meta['source_support_guard'];s=ref.meta['source_baseline_recovery'];vi=g['condition']['sensor_indices'];means=np.asarray(g['condition']['sensor_mean']);scale=np.maximum(tr['x'][:,vi].std(0),1e-6);local=np.asarray(g['condition']['sensor_scale']);cov=np.linalg.inv(np.asarray(g['precision']))-1e-4*np.eye(21);cov*=local[:,:,None]*local[:,None,:]/scale[:,None]/scale[None,:];eig=[];vec=[]
for k in range(6):
 e,u=np.linalg.eigh(cov[k]);eig.append(np.maximum(e,1e-12));vec.append(u)
eig=np.asarray(eig);vec=np.asarray(vec);constant=np.asarray(s['constant_mask']);ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));configs=[dict(rank=r,tau=t,amount=a) for r in (0,1,2,3,5) for t in ('adaptive',.01,.025,.08,.3,'project') for a in (.5,1.)];records=[[] for _ in configs]
for index,kind in enumerate(('clean','shift','noise','other')):
 seed=0;mag=0.;d=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-C-linux-release'/kind/'validation.jsonl').read_text().splitlines()],m);q=d['x'][ids];y=d['y'][ids];short=y<=30;p=m.predict(q);raw=b.predict(q);lab,z,dist,outside,strong=analyze(ref,q);eligible=strong&(sr.route_indices(m,q)<0);u=(q[:,vi]-means[lab])/scale;noise=np.sqrt(np.sum(u*u*constant[lab],axis=1)/np.maximum(constant[lab].sum(1),1));project=np.einsum('ni,nij->nj',u,vec[lab]);cache={}
 for rank in (0,1,2,3,5):
  for tau in ('adaptive',.01,.025,.08,.3,'project'):
   sigma=np.maximum(noise[:,None],1e-5) if tau=='adaptive' else 1e3 if tau=='project' else tau;w=eig[lab]/(eig[lab]+sigma*sigma)
   if rank:w[:,-rank:]=1.
   restored=np.einsum('ni,nji->nj',project*w,vec[lab]);fixed=q.copy();fixed[:,vi]=restored*scale+means[lab];pr=p.copy()
   if np.any(eligible):pr[eligible]=ref.predict(fixed[eligible])
   cache[(rank,tau)]=pr
 for cfg,rows in zip(configs,records):
  pred=p+cfg['amount']*(cache[(cfg['rank'],cfg['tau'])]-p);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pred)]}))
 if index%12==0:print('CASE',index,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-stage-projection-screen.json').write_text(json.dumps(result,indent=2))
for r in sorted(result,key=lambda r:next(c['candidate']['rmse'] for c in r['cases'] if c['kind']=='noise'))[:20]:print(r['config'],[(c['kind'],c['parent'],c['candidate']) for c in r['cases']],flush=True)
