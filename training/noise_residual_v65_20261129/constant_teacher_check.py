exec(open(__file__.replace('constant_teacher_check.py','all_sensor_broad_check.py')).read().split('cases=[]')[0])
import c_noise_adapter as a
state=candidate.meta['input_alignment']['inactive_adapter']
xs={'gain_problem':expert.perturb('C',x0,data['train']['x'],parent,648301,.01,'gain'),'clean':x0}
f0=R/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-C-linux-speed'
xs['noise']=app.rows_data((json.loads(l) for l in (f0/'noise/validation.jsonl').read_text().splitlines()),parent)['x']

for name,x in xs.items():
 p=parent.predict(x);q=candidate.predict(x);delta=q-p
 from source_baseline_recovery import analyze
 from numeric_runtime import array
 labels=analyze(parent,x)[0];g=parent.meta['source_support_guard']['condition'];vi=g['sensor_indices'];constant=array(parent.meta['source_baseline_recovery']['constant_mask'],dtype=bool)[labels];fixed=x.copy();fixed[:,vi]=np.where(constant,array(g['sensor_mean'])[labels],x[:,vi]);raw=__import__('stage_recovery').reference_model(parent,parent.meta['input_alignment']['identity_model'])._predict_without_sensor_repair(fixed)
 print(name,'raw',metric(raw),'parent',metric(p),flush=True)
 for factor in (.5,.75,1.,1.25):
  guard=np.maximum(delta,-np.maximum(p-factor*raw,0.));q=p+guard;print('reference_floor',factor,metric(q),flush=True)
