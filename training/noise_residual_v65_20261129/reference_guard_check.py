exec(open(__file__.replace('reference_guard_check.py','all_sensor_broad_check.py')).read().split('cases=[]')[0])
import c_noise_adapter as a
state=candidate.meta['input_alignment']['inactive_adapter']
xs={'gain_problem':expert.perturb('C',x0,data['train']['x'],parent,648301,.01,'gain'),'clean':x0}
f0=R/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-C-linux-speed'
xs['noise']=app.rows_data((json.loads(l) for l in (f0/'noise/validation.jsonl').read_text().splitlines()),parent)['x']

for name,x in xs.items():
 p=parent.predict(x);q=candidate.predict(x);delta=q-p;raw=expert.reference('C',parent,x)
 print(name,'raw',metric(raw),'parent',metric(p),flush=True)
 for factor in (.5,.75,1.,1.25):
  guard=np.maximum(delta,-np.maximum(p-factor*raw,0.));q=p+guard;print('reference_floor',factor,metric(q),flush=True)
