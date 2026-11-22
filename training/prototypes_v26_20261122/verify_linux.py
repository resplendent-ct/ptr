"""Local image checks: declared-only prediction and actual SDK train entry."""
from common import *
import types,subprocess
import test_prediction_contract as contract
import test_cli_support as cli

IMAGE='ptr-harness:prototypes-v26-sdk104';cli.IMAGE=IMAGE;cli.OUT=OUT/'linux';cli.OUT.mkdir(exist_ok=True)
args=types.SimpleNamespace(docker=cli.DOCKER,image=IMAGE)
identity=json.loads(subprocess.check_output([cli.DOCKER,'image','inspect',IMAGE],text=True))[0]
assert identity['Os']=='linux' and identity['Architecture']=='amd64'
report=dict(image=IMAGE,image_id=identity['Id'],paid_calls=0,platform_trials=0,predictions={},training={})
if (cli.OUT/'progress.json').exists():
    report=read(cli.OUT/'progress.json');assert report['image_id']==identity['Id']
summaries={k:read(OUT/name/'comparison.json') for k,name in [('A','A-bank-continuation'),('B','B-spectral-continuation')]}
summaries['C']=read(ROOT/'output/compensation_v25_20261122/C-conservative/comparison.json')
for key,summary in summaries.items():
    if key in report['predictions']:continue
    assert summary['accepted'];cp=ROOT/summary['selected_checkpoint'];model=app.backend(key).load(cp);folder=cli.OUT/key;folder.mkdir();candidate=folder/'candidate';desc=app.package_candidate(key,cp,candidate)
    samples=contract.spaced(contract.rows(ROOT/cli.PACKAGES[key]/'public/validation.jsonl'),24);result={}
    for case in ['nested','outside','unset']:
        mounts,selected=contract.layout(folder/case,cp,case,artifact=candidate)
        result[case]=contract.stream(contract.command(args,mounts,selected,key,desc,candidate),key,samples,model)
    mounts,selected=contract.layout(folder/'missing',cp,'missing',artifact=candidate)
    result['missing']=contract.failure(contract.command(args,mounts,selected,key,desc,candidate),samples[0],model.meta['task'])
    report['predictions'][key]=result;save(cli.OUT/'progress.json',report);print('PREDICTION VERIFIED',key,flush=True)

from a_data import arrays
_,ad=arrays();projection=cli.OUT/'A-projection';projection.mkdir(exist_ok=True)
for split in ('train','validation'):
    classes=app.backend('A').load(ROOT/summaries['A']['selected_checkpoint']).meta['classes'];d=ad[split]
    with (projection/(split+'.jsonl')).open('w') as f:
        for i,(x,y) in enumerate(zip(d['x'],d['y'])):f.write(json.dumps(dict(id=f'{split}-{i}',inputs=dict(features=x.tolist()),answer=classes[int(y)]))+'\n')

for key,family in [('A','source_gas_pairs'),('B','source_spectral_mix'),('C','source_compensation')]:
    if key in report['training']:continue
    parent_path=(ROOT/read(ROOT/'output/compensation_v25_20261122'/('A-joint-continuation' if key=='A' else 'B-gated')/'comparison.json')['selected_checkpoint'] if key in ('A','B') else ROOT/read(ROOT/f'output/recovery_v22_20261122/replay-{key}.json')['selected_checkpoint'])
    parent=parent_path.parent;model=app.backend(key).load(parent_path);folder=cli.OUT/(key+'-cli-train-v2');folder.mkdir()
    data=projection if key=='A' else ROOT/cli.PACKAGES[key]/'public'
    with (data/'validation.jsonl').open() as stream:validation=app.rows_data((json.loads(line) for line in stream),model)
    state=ROOT/'output/recovery_v22_20261122/replay/B/round-4/saved-state' if key=='B' else None
    history=[dict(id=f'offline-history-{i}',dataset_key='B',round_index=i,summary='Offline preceding stage') for i in range(1,5)] if key=='B' else []
    desc=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict'])
    frame=cli.start_frame(key,5 if key=='B' else 1,parent,desc,data,state);frame['wall_seconds']=660
    wire=cli.run_cli(frame,folder,history,family,validation,parent,data,state)
    record=read(wire.state/f'history-{key}.json')[-1];training=record['training']
    assert record['family']==family and wire.calls==1 and training['best_epoch']>0 and training['migration_max_delta']<=1e-12 and training['optimizer_preserved'] and wire.candidate
    trained=app.backend(key).load(wire.candidate/'checkpoint.npz');score=app.measure(key,trained,validation)
    assert not np.array_equal(trained.params['w1'],model.params['w1'])
    ref=summaries[key]['confirmation'][0]['training']['selected']
    assert all(np.isclose(score[k],ref[k],rtol=1e-6,atol=1e-6) for k in score),(key,score,ref)
    report['training'][key]=dict(route=family,epochs=training['epochs'],best_epoch=training['best_epoch'],metrics=score,reference=ref,migration_max_delta=training['migration_max_delta'],optimizer_preserved=True,
        projection='Local historical training split only; simulated host, not official platform projection.' if key=='A' else 'Original public projection.',paid_model_calls=0)
    save(cli.OUT/'progress.json',report);print('TRAINING VERIFIED',key,score,flush=True)
report['passed']=True;save(OUT/'linux-verification.json',report);print('LINUX VERIFIED',flush=True)
