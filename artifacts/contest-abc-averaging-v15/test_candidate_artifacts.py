"""Rebuild only declared candidate files and serve them in an isolated Linux /app.

No workspace, full participant code tree, training data, or external network is
available to prediction. Models are actual continuations of official checkpoints.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'official-sdk'))
import numpy as np
import contest_submission as app


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays_hash(model):
    result = {}
    for group in ('params', 'first', 'second'):
        result[group] = {k:hashlib.sha256(v.tobytes()).hexdigest()
                         for k,v in getattr(model,group).items()}
    for key in ('mean','scale'):
        result[key] = hashlib.sha256(getattr(model,key).tobytes()).hexdigest()
    return result


def read_rows(path, count):
    rows=[]
    with path.open() as handle:
        for line in handle:
            if line.strip(): rows.append(json.loads(line))
            if len(rows)==count: break
    return rows


def reconstruct(candidate, descriptor, destination):
    destination.mkdir()
    declared=descriptor['checkpoint_paths']+descriptor['code_paths']
    assert len(declared)==len(set(declared)) <= 64
    assert sorted(declared)==sorted(str(p.relative_to(candidate)) for p in candidate.rglob('*') if p.is_file())
    for name in declared:
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(candidate/name,target)
    assert (destination/'harness.py').is_file()
    return {name:sha(destination/name) for name in declared}


def container_command(args, folder, key, descriptor):
    task='classification' if key=='A' else 'regression'
    return [args.docker,'run','--rm','--platform','linux/amd64','--network','none','--read-only',
        '--cpus','2','--memory','4g','--tmpfs','/tmp','-i','--workdir','/tmp',
        '--mount',f'type=bind,source={folder},target=/app,readonly',
        '--mount',f'type=bind,source={folder},target=/model,readonly',
        '-e','PYTHONPATH=','-e','CONTEST_SUBMISSION=contest_submission',
        '-e','CONTEST_ARTIFACT_PATH=/model/checkpoint.npz','-e','CONTEST_DATASET_KEY='+key,
        '-e','CONTEST_TASK='+task,'--entrypoint',descriptor['predict_argv'][0],args.image,
        *descriptor['predict_argv'][1:]]


def serve(args, folder, key, descriptor, rows, model):
    task='classification' if key=='A' else 'regression'
    process=subprocess.Popen(container_command(args,folder,key,descriptor),stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    difference=0.
    try:
        with selectors.DefaultSelector() as ready:
            ready.register(process.stdout,selectors.EVENT_READ)
            for row in rows:
                process.stdin.write(json.dumps({'task':task,'inputs':row['inputs']})+'\n');process.stdin.flush()
                assert ready.select(60), 'Prediction did not flush before next request'
                line=process.stdout.readline()
                if not line:
                    raise AssertionError('Prediction exited: '+process.stderr.read())
                actual=json.loads(line)['outputs']
                _,values=app.flatten(row['inputs'])
                expected=model.predict(np.asarray([values],dtype=np.float64))[0]
                if key=='A':
                    assert [x['label'] for x in actual]==model.meta['classes']
                    pairs=zip([x['score'] for x in actual],expected)
                else:
                    pairs=[(actual['value'],expected)]
                for a,b in pairs:
                    difference=max(difference,abs(a-b))
                    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)
        process.stdin.close();assert process.wait(timeout=30)==0,process.stderr.read()
        assert process.stdout.read()==''
    finally:
        if process.poll() is None:process.kill();process.wait()
        for stream in (process.stdin,process.stdout,process.stderr):stream.close()
    return dict(passed=True,rows=len(rows),streaming=True,max_difference=difference,
                full_image_app_hidden=True,only_declared_artifact_files_mounted=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data_root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--docker',default='docker')
    parser.add_argument('--image',default='ptr-harness:averaging-abc-v15-sdk104')
    args=parser.parse_args();args.data_root=args.data_root.resolve();args.output=args.output.resolve()
    args.output.mkdir(parents=True)
    original=ROOT.parent/'contest-abc-replyfix-v5'
    report=dict(scope='Offline real official-parent continuation; model gateway not called; isolated declared-file Linux prediction',
        image=args.image,network='none',cpu=2,memory_gib=4,legacy_reproduction={},routes={},chain={})
    packages={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
    # The shared function must retain the official feature order/validation logic.
    def flatten_ast(path):
        tree=ast.parse(path.read_text())
        return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='flatten'),include_attributes=False)
    assert flatten_ast(ROOT/'input_schema.py')==flatten_ast(args.data_root/packages['A']/'baselines/data.py')
    for key,package in packages.items():
        source=args.data_root/package;parent=source/'checkpoint.npz';before_sha=sha(parent)
        base=app.backend(key).load(parent)
        train_rows=read_rows(source/'public/train.jsonl',256)
        val_rows=read_rows(source/'public/validation.jsonl',128)
        training=app.rows_data(train_rows,base);validation=app.rows_data(val_rows,base)
        spec=importlib.util.spec_from_file_location('official_'+key,source/'baselines/model.py')
        official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
        baseline=official.Model.load(parent)
        assert arrays_hash(base)==arrays_hash(baseline)
        assert np.array_equal(base.predict(validation['x']),baseline.predict(validation['x']))
        # Reproduce the reported v5 dependency failure, with its original code
        # files and the unmodified host SDK/entry supplied by the test container.
        negative=args.output/(key+'-legacy');negative.mkdir()
        names=['__init__.py','model.py'] if key=='A' else ['__init__.py','model.py','data.py','features.py','rbf.py' if key=='B' else 'residual.py']
        for name in ['contest_submission.py','model_decisions.py','harness.py']+[app.PACKAGES[key]+'/'+n for n in names]:
            target=negative/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original/name,target)
        shutil.copy2(parent,negative/'checkpoint.npz')
        desc=dict(predict_argv=['python3','/app/harness.py','predict'])
        if key in ('A','B'):
            completed=subprocess.run(container_command(args,negative,key,desc),input=json.dumps({'task':base.meta['task'],'inputs':val_rows[0]['inputs']})+'\n',text=True,capture_output=True,timeout=60)
            assert completed.returncode!=0 and "ModuleNotFoundError: No module named 'harness_c_v6'" in completed.stderr
            report['legacy_reproduction'][key]=dict(returncode=completed.returncode,error='ModuleNotFoundError: harness_c_v6',confirmed=True)
        else:
            report['legacy_reproduction'][key]=serve(args,negative,key,desc,val_rows[:3],base)
            report['legacy_reproduction'][key]['only_declared_artifact_files_mounted']=False
            report['legacy_reproduction'][key]['host_sdk_entry_added_as_control']=True
        for family,plan in app.plans_for(key,base).items():
            label=key+'-'+family;work=args.output/label;work.mkdir()
            model=app.backend(key).load(parent);parent_state=arrays_hash(model);old_steps=model.meta['steps'];old_epochs=model.meta['epochs']
            result=app.execute(key,model,training,validation,dict(plan,max_epochs=2),work,600)
            assert result['epochs']==2 and result['migration_max_delta']==0 and result['optimizer_preserved']
            assert model.meta['steps']>old_steps and model.meta['epochs']==old_epochs+2
            assert arrays_hash(model)['params']!=parent_state['params']
            # Exercise every actually trained route even when the public gate
            # would retain its parent. These test artifacts are never promoted.
            trained=work/'trained.npz';model.save(trained)
            candidate=work/'candidate';descriptor=app.package_candidate(key,trained,candidate)
            host=work/'host-declared-files';manifest=reconstruct(candidate,descriptor,host)
            assert not any((host/p).exists() for k,p in app.PACKAGES.items() if k!=key)
            check=serve(args,host,key,descriptor,val_rows[:3],model)
            report['routes'][label]=dict(parent_sha256=before_sha,parent_steps=old_steps,trained_steps=model.meta['steps'],
                parent_epochs=old_epochs,trained_epochs=model.meta['epochs'],migration_max_delta=result['migration_max_delta'],
                optimizer_preserved=True,checkpoint_changed=sha(trained)!=before_sha,declared_file_count=len(manifest),
                artifact=descriptor,manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),prediction=check)
            if family=='clean_polish':
                resumed=app.backend(key).load(host/'checkpoint.npz')
                assert arrays_hash(resumed)==arrays_hash(model) and resumed.meta==model.meta
                chained=work/'next-round';chained.mkdir()
                result2=app.execute(key,resumed,training,validation,dict(app.plans_for(key,resumed)[family],max_epochs=1),chained,600)
                assert resumed.meta['steps']>model.meta['steps'] and result2['optimizer_preserved']
                saved=chained/'trained.npz';resumed.save(saved)
                c2=chained/'candidate';d2=app.package_candidate(key,saved,c2)
                h2=chained/'host-declared-files';reconstruct(c2,d2,h2)
                report['chain'][key]=dict(first_round_checkpoint_sha256=sha(host/'checkpoint.npz'),second_round_checkpoint_sha256=sha(saved),
                    parent_state_reloaded_exactly=True,steps_before=model.meta['steps'],steps_after=resumed.meta['steps'],
                    prediction=serve(args,h2,key,d2,val_rows[:3],resumed))
            print(json.dumps({'route':label,'declared_files':len(manifest),'isolated_prediction':'passed'}),flush=True)
        assert sha(parent)==before_sha
    report['passed']=True;report['official_flatten_ast_unchanged']=True
    (ROOT/'verification-candidate-artifacts.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'all_routes':len(report['routes']),'next_round_chains':len(report['chain'])}),flush=True)


if __name__=='__main__':main()
