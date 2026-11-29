exec(open(__file__.replace('correction_diagnosis.py','all_sensor_broad_check.py')).read().split('cases=[]')[0])
import c_noise_adapter as a
state=candidate.meta['input_alignment']['inactive_adapter']
xs={'gain_problem':expert.perturb('C',x0,data['train']['x'],parent,648301,.01,'gain'),'clean':x0}
f0=R/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-C-linux-speed'
xs['noise']=app.rows_data((json.loads(l) for l in (f0/'noise/validation.jsonl').read_text().splitlines()),parent)['x']
for name,x in xs.items():
 p=parent.predict(x);q=candidate.predict(x);d=q-p;print(name,'parent',metric(p),'current',metric(q),'changed',np.mean(d!=0),flush=True)
 for kind,v in [('positive',p+np.maximum(d,0)),('negative',p+np.minimum(d,0))]+[(f'bounded_{bound}',p+np.where(p>=bound,d,0)) for bound in (30,60,90,120,150,180)]:print(kind,metric(v),flush=True)
 for lo,hi in [(0,30),(30,60),(60,90),(90,120),(120,150),(150,1000)]:
  use=(p>=lo)&(p<hi);print(lo,hi,int(use.sum()),'avgpred',float(p[use].mean()),'avgy',float(y[use].mean()),'avgdelta',float(d[use].mean()),flush=True)
