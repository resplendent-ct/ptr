"""Check old/new continuation against identical source rows and inherited state."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import sys
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--tag',required=True)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/fastpredict_v27_20261123'/args.tag
OUT.mkdir()
sys.path[:0]=[str(args.source),str(args.source/'official-sdk')]
import contest_submission as app


def load_rows(package,split,model,count):
    with (ROOT/package/'public'/(split+'.jsonl')).open() as handle:
        rows=[json.loads(line) for line in handle]
    selected=np.linspace(0,len(rows)-1,min(count,len(rows)),dtype=int)
    return app.rows_data([rows[i] for i in selected],model)


report={}
for key,package,route in [('A','cpu-a-guide-20261110-v1','source_gas_pairs'),
                          ('B','cpu-b-rul-20261110-v1','spectral_continue'),
                          ('C','cpu-c-guide-20261110-v1','source_compensation')]:
    parent=ROOT/'outputs/prototypes-v26-20261122'/('selected-'+key)/'checkpoint.npz'
    model=app.backend(key).load(parent);old_steps=model.meta['steps'];old_w1=model.params['w1'].copy()
    training=load_rows(package,'train',model,512);validation=load_rows(package,'validation',model,256)
    # Warm all prediction caches before training, so stale derived weights would
    # be exposed by the updated-model comparison and reload check.
    model.predict(validation['x']);model.predict(validation['x'][:1])
    folder=OUT/key;folder.mkdir()
    plan=app.plans_for(key,model,training)[route];plan=dict(plan,max_epochs=2,patience=2)
    result=app.execute(key,model,training,validation,plan,folder,600.)
    assert result['epochs']==2 and model.meta['steps']>old_steps
    assert not np.array_equal(model.params['w1'],old_w1)
    path=folder/'final.npz';model.save(path);loaded=app.backend(key).load(path)
    np.testing.assert_array_equal(model.predict(validation['x']),loaded.predict(validation['x']))
    for group in ('params','first','second'):
        for name,value in getattr(model,group).items():
            np.testing.assert_array_equal(value,getattr(loaded,group)[name])
    report[key]=dict(route=route,epochs=result['epochs'],migration_max_delta=result['migration_max_delta'],
                     optimizer_preserved=result['optimizer_preserved'],reload_equal=True,steps=model.meta['steps'],
                     metrics=app.measure(key,loaded,validation),losses=[r['loss'] for r in result['trace']])
    print(key,json.dumps(report[key]),flush=True)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
