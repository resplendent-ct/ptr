exec(open('training/c_baseline_floor_v75_20261130/gate_probe.py').read().split('configs=')[0])
# Central source-target ranges, no case identifiers or validation-fit geometry.
quantiles={q:float(np.quantile(data['train']['y'],q)) for q in (.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)}
results=[]
for lo in (.05,.1,.2,.3):
 for hi in (.5,.6,.7,.8,.9,.95):
  for amount in (0.,.1,.2,.3,.4):
   values=[];gains=[]
   for c,(p,raw,use,e) in zip(cases,arrays):
    gate=use&(raw>=quantiles[lo])&(raw<=quantiles[hi]);q=np.where(gate,raw+amount*(p-raw),p);rmse=float(np.sqrt(np.mean((q-y)**2)));base=float(np.sqrt(np.mean((raw-y)**2)));values.append(dict(rmse=rmse,baseline=base,gain=base-rmse));gains.append((base-rmse)/max(base-46.0175908,1e-6))
   results.append(dict(config=dict(lower_quantile=lo,upper_quantile=hi,amount=amount),min_improvement=min(v['gain'] for v in values),min_gain=min(gains),mean=float(np.mean([v['rmse'] for v in values])),worst=max(v['rmse'] for v in values),cases=values))
results.sort(key=lambda r:r['min_gain'],reverse=True)
(ROOT/'output/c_baseline_floor_v75_20261130/central-probe.json').write_text(json.dumps(dict(quantiles=quantiles,results=results),indent=2)+'\n')
for r in results[:10]:print({k:v for k,v in r.items() if k!='cases'})
