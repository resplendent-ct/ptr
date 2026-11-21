"""Verify immutable Linux image, real SDK CLI training, isolated selected artifacts."""
from replay import *
import types,subprocess,shutil
import test_prediction_contract as contract
import test_cli_support as cli
IMAGE='ptr-harness:platform-margin-v21-sdk104'
cli.IMAGE=IMAGE;cli.OUT=OUT/'linux';cli.OUT.mkdir(exist_ok=True)
args=types.SimpleNamespace(docker=cli.DOCKER,image=IMAGE)
image=json.loads(subprocess.check_output([args.docker,'image','inspect',IMAGE],text=True))[0]
assert image['Os']=='linux' and image['Architecture']=='amd64'
result={'image':IMAGE,'image_id':image['Id'],'paid_calls':0,'official_platform_run':False,'predictions':{},'training':{}}
for key in PACK:
 rep=json.loads((OUT/f'replay-{key}.json').read_text());cp=ROOT/rep['selected_checkpoint'];m=app.backend(key).load(cp)
 folder=cli.OUT/key;folder.mkdir();candidate=folder/'candidate';desc=app.package_candidate(key,cp,candidate)
 valid=contract.rows(ROOT/PACK[key]/'public/validation.jsonl')
 samples=contract.spaced(valid,24)
 if key=='A':samples+=contract.spaced(contract.rows(ROOT/'data/local-temporal-validation-20261121/validation.jsonl'),32)
 checks={}
 for case in ['nested','outside','unset']:
  mounts,path=contract.layout(folder/case,cp,case,artifact=candidate)
  checks[case]=contract.stream(contract.command(args,mounts,path,key,desc,candidate),key,samples,m)
 mounts,path=contract.layout(folder/'missing',cp,'missing',artifact=candidate)
 checks['missing']=contract.failure(contract.command(args,mounts,path,key,desc,candidate),samples[0],m.meta['task'])
 result['predictions'][key]=checks
 # Genuine source continuation through built image CLI. Host/model are simulated.
 # A starts before the new margin route; B/C start from true official checkpoints.
 if key=='A':parent=ROOT/'output/platform_margin_v21_20261121/replay/A/round-2/candidate';family='margin_features'
 else:parent=ROOT/PACK[key];family=list(app.plans_for(key,app.backend(key).load(parent/'checkpoint.npz')))[0]
 data=ROOT/PACK[key]/'public';pdesc=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict'])
 model=app.backend(key).load(parent/'checkpoint.npz');v=app.rows_data(valid,model);work=folder/'cli-train';work.mkdir()
 frame=cli.start_frame(key,1,parent,pdesc,data);frame['wall_seconds']=660
 wire=cli.run_cli(frame,work,[],family,v,parent,data)
 record=json.loads((wire.state/f'history-{key}.json').read_text())[-1];tr=record['training']
 assert wire.calls==1 and tr and tr['epochs']>0 and tr['migration_max_delta']<=1e-12 and tr['optimizer_preserved']
 if key=='A':
  assert tr['epochs']==64 and wire.candidate
  trained=app.backend('A').load(wire.candidate/'checkpoint.npz');new=contract.rows(ROOT/'data/local-temporal-validation-20261121/validation.jsonl')
  result['linux_A_temporal']=app.measure('A',trained,app.rows_data(new,trained));assert result['linux_A_temporal']['accuracy']>=.9
 result['training'][key]=dict(route=record['family'],epochs=tr['epochs'],migration_max_delta=tr['migration_max_delta'],optimizer_preserved=tr['optimizer_preserved'],selected=tr['selected'],simulated_model_calls=wire.calls)
 app.write_json(OUT/'linux-progress.json',result);print('VERIFIED_LINUX',key,flush=True)
result['passed']=True;app.write_json(OUT/'linux-verification.json',result)
