"""Offline fault injection through the real SDK and parent-loading train entry."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import hashlib
import tempfile
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/'official-sdk')]
import numpy as np
from test_trial_offline import Wire, Round, app
from contest_harness.errors import HarnessError

PACKAGES={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def spaced(path,n):
    rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    return [rows[i] for i in np.linspace(0,len(rows)-1,min(n,len(rows)),dtype=int)]

def run(data_root,output):
    results=[];normal=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);os.environ['CONTEST_WORK']=str(root/'work')
        for key,package in PACKAGES.items():
            source=data_root/package;parent=source/'checkpoint.npz';digest=sha(parent)
            original=app.backend(key).load(parent);data=root/key;data.mkdir()
            for split in ('train','validation'):
                rows=spaced(source/'public'/f'{split}.jsonl',128)
                (data/f'{split}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            validation=app.rows_data(rows,original)
            receipt=dict(artifact_id='offline-parent',artifact=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict']),files=[dict(path='checkpoint.npz',sha256=digest)])
            frame=dict(protocol='contest.harness.workspace.v2',prompt='Offline update guard verification',prompt_version='industrial-workspace-flexible-v3',dataset_key=key,round_index=1,model_name=app.EXPECTED_MODEL,max_output_tokens=4096,wall_seconds=600,parent_checkpoint_sha256=digest,parent_artifact=receipt,artifacts=[receipt],task_contract=dict(task=original.meta['task'],public_projection=dict(train_path=str(data/'train.jsonl'),validation_path=str(data/'validation.jsonl'))),resource_limits=dict(artifact_upload_protocol='chunked-v1',artifact_bytes=2**29,state_bytes=2**29,candidate_upload_bytes_per_round=2**30,state_upload_bytes_per_round=2**29,upload_chunk_bytes=16384))
            plans=app.plans_for(key,original,app.rows_data(spaced(source/'public/train.jsonl',128),original))
            original_plans=app.plans_for
            def small_plans(k,m,training=None): return {name:dict(p,max_epochs=2) for name,p in original_plans(k,m,training).items()}
            obj,attr=(app.backend(key),'fit') if key=='A' else (importlib.import_module(app.PACKAGES[key]+'.worker'),'fit_epoch')
            real_fit=getattr(obj,attr)
            for family in plans:
                for case in ['real','noop','counters_only','moments_only','bad_steps','bad_epoch','nonfinite','late_noop','new_units_only']:
                    if case=='new_units_only' and (key,family) not in [('A','capacity64'),('A','shape_pair'),('B','log_physics'),('B','physical_residual'),('C','condition_capacity')]:continue
                    folder=data/(family+'-'+case);folder.mkdir();wire=Wire(frame,folder,[],family,validation)
                    rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=source
                    calls=0
                    def injected(m,*args,**kwargs):
                        nonlocal calls
                        calls+=1;steps=m.meta['steps'];epochs=m.meta['epochs']
                        if case in ('real','bad_steps','bad_epoch','nonfinite') or (case=='late_noop' and calls==1):
                            value=real_fit(m,*args,**kwargs)
                            if case=='bad_steps':m.meta['steps']=steps
                            if case=='bad_epoch':m.meta['epochs']=epochs
                            if case=='nonfinite':m.params['w1'].flat[0]=float('nan')
                            return value
                        if case in ('counters_only','moments_only','new_units_only'):
                            m.meta['steps']+=1;m.meta['epochs']+=1
                        if case=='moments_only':
                            m.first['w1'].flat[0]+=.1;m.second['w1'].flat[0]+=.1
                        if case=='new_units_only':
                            if family=='shape_pair':m.params['pair_theta'][0]+=.1
                            elif family=='physical_residual':m.params['residual_w'].flat[0]+=.1
                            elif m.params['w1'].shape[1]>original.params['w1'].shape[1]:m.params['w1'][0,-1]+=.1
                            else:m.params['w1'][-1,0]+=.1
                        return [0.] if key=='A' else (0.,0.)
                    error=None
                    with patch.object(app,'plans_for',small_plans),patch.object(obj,attr,injected):
                        # Force an intermediate save before the second-epoch fault.
                        with patch.object(app,'improves',return_value=True) if case=='late_noop' else patch.object(app,'improves',wraps=app.improves):
                            try:app.train(rnd)
                            except HarnessError as exc:error=exc.code
                    if case=='real':
                        assert error is None and wire.record and calls==2
                        saved=json.loads((wire.state/f'{key}-round-1.json').read_text())
                        assert saved['epochs']==2 and all(t['update']['inherited_parameter_tensors_changed'] for t in saved['trace'])
                        normal.append(key+'-'+family)
                    else:
                        expected='TRAINING_STATE_INVALID' if case=='nonfinite' else 'TRAINING_NO_UPDATE'
                        assert error==expected,(key,family,case,error)
                        assert not wire.uploads and not wire.candidate and not wire.record and not rnd._finished
                        assert calls==(2 if case=='late_noop' else 1)
                        results.append(dict(dataset=key,family=family,case=case,error=error,no_candidate_state_or_finish=True))
                    assert sha(parent)==digest
            # Retain must not enter either the training worker or update check.
            folder=data/'retain';folder.mkdir();wire=Wire(dict(frame,wall_seconds=1),folder,[],'retain_parent',validation)
            rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=source
            with patch.object(obj,attr,side_effect=AssertionError('retain trained')),patch.object(app,'require_epoch_update',side_effect=AssertionError('retain checked an epoch')):app.train(rnd)
            assert wire.record and not wire.candidate and wire.record['selected_artifact_id']=='offline-parent'
            assert wire.record['configuration']['record']['training'] is None
    report=dict(passed=True,scope='Offline host/model; real SDK and official parent checkpoints',normal_routes=normal,rejected_fault_cases=results,explicit_retain_datasets=list(PACKAGES),paid_calls=0,platform_trials=0)
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,normal_routes=len(normal),rejected_fault_cases=len(results),retain=3)))

if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
