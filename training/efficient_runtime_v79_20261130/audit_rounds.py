from common import *
import tempfile
import source_score_expert as expert
rows=[];summaries={}
for key,suffix,oldpath in [('B','locked','output/bc_risk_control_v77_20261130/sdk-bc-risk-control-v77-B-main/report.json'),('C','runtime','output/c_baseline_floor_v75_20261130/sdk-c-baseline-floor-v75-C-main/report.json')]:
 run=json.loads((OUT/f'sdk-efficient-runtime-v79-{key}-{suffix}/report.json').read_text());old=json.loads((ROOT/oldpath).read_text());assert len(run['rounds'])==10
 pack={'B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key]
 for a,b in zip(old['rounds'],run['rounds']):
  m=app.backend(key).load(ROOT/b['checkpoint']);m.validate();count=expert.parameter_footprint(m,m.meta.get('input_alignment',{}));size=(ROOT/b['checkpoint']).stat().st_size
  assert count<=100000 and size<=16*1024*1024
  assert a['sha256']==b['sha256'],(key,b['round'],'checkpoint changed')
  assert a['after']==b['after'],(key,b['round'],'metric changed')
  data=app.rows_data([json.loads(l) for l in (ROOT/pack/'public/validation.jsonl').read_text().splitlines()[::300]],m)['x'];p=m.predict(data)
  np.testing.assert_allclose(p,[m.predict(q[None])[0] for q in data],rtol=1e-10,atol=1e-8);np.testing.assert_allclose(m.predict(data[::-1]),p[::-1],rtol=1e-10,atol=1e-8)
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'m.npz';m.save(path);loaded=app.backend(key).load(path);np.testing.assert_array_equal(loaded.predict(data),p)
  rows.append(dict(key=key,round=b['round'],parameters=count,bytes=size,same_checkpoint_sha256=True,metrics_equal=True,save_reload_single_batch_order=True))
 summaries[key]=dict(stage_mean_rmse=float(np.mean([r['after']['rmse'] for r in run['rounds'] if r['stage_end']])),old_cpu_seconds=sum(r['training_process_cpu_seconds'] for r in old['rounds']),new_cpu_seconds=sum(r['training_process_cpu_seconds'] for r in run['rounds']),historical_max_rmse_regression=max((h['current']['rmse']-h['anchor']['rmse'] for r in run['rounds'] for h in r['historical'].values()),default=0.))
save('round-audit.json',dict(passed=True,rounds=rows,summary=summaries));print(summaries,flush=True)
