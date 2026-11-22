from common import *

selected={
 'A':read(OUT/'A-bank-continuation/comparison.json'),
 'B':read(OUT/'B-spectral-continuation/comparison.json'),
 'C':read(ROOT/'output/compensation_v25_20261122/C-conservative/comparison.json')}
assert all(s['accepted'] and len(s['confirmation'])==3 for s in selected.values())
result={}
for key,s in selected.items():
 cp=ROOT/s['selected_checkpoint'];m=app.backend(key).load(cp)
 result[key]=dict(selected_checkpoint=s['selected_checkpoint'],sha256=sha(cp),parameters=m.meta['parameter_count'],three_seed_confirmed=True,reference=s['confirmation'][0]['training']['selected'],
                  report=s['confirmation'][0]['scores'] if key=='A' else s['confirmation'][0]['metrics'],parent_sha256=s['confirmation'][0]['training']['parent_sha256'])
record=dict(version='v26',date='2026-11-22',selected=result,platform_trials_started=0,formal_evaluations_started=0,new_paid_model_calls=0,
 authorization='User changed the condition and authorized one trial with current results; subsequently requested stopping CUA, then explicitly resumed CUA and Chrome control. Exactly one trial remains authorized.',
 browser_control='resumed_by_user',targets_achieved=False,hidden_verified=False,
 excluded=['B physical/spline/support probes have not passed inherited training and three-seed confirmation.', 'C grouped prototype model depends on unavailable training membership.', 'C anonymous prototype variants failed the original metric guards in at least one seed.'])
save(OUT/'submission-selection.json',record)
knowledge={}
for key,row in result.items():
 knowledge[key]=dict(scope='Repeated local development, not a fresh holdout or a platform hidden score.',platform_port_scope='Source code and SDK only. Fit current host source projection; no historical datasets, fitted research checkpoints, identities, or query history.',
  local_reference=row['reference'],three_seed_confirmation=True,parameter_count=row['parameters'],hidden_target_verified=False)
knowledge['A'].update(current_trial_routes='Core expansion/pair/margin stages; conditional drift after enough source rows; source PCA-domain cross-fitted five-pair gas bank from 2800 rows with at least24 examples per class. New bank uses zero-effect migration and8 inherited epochs; original accuracy/F1 guards.',batch10_development=result['A']['report']['batch10'])
knowledge['B'].update(current_trial_routes='Preserve the controlled first4 probes, then prediction-gated quantile trees, then source kernel/spectral-energy mixture in8 inherited epochs. Inherited tree strength frozen while the new mixture ramps. Original pooled and short-life guards.')
knowledge['C'].update(current_trial_routes='Confirmed v25 source residual/quantile compensation only,8 inherited epochs at1e-9. New prototype experiments are not activated. Original RMSE/MAE/NASA guards.')
save(PKG/'route_knowledge.json',knowledge)
print({k:dict(reference=v['reference'],parameters=v['parameters']) for k,v in result.items()})
