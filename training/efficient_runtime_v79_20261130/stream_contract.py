"""Offline before/after benchmarks and complete request/response verification."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import selectors
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/efficient_runtime_v79_20261130'
SOURCE=ROOT/'artifacts/contest-abc-efficient-runtime-v79'
DOCKER='/Applications/Docker.app/Contents/Resources/bin/docker'
OLD='ptr-harness:c-baseline-floor-v75-sdk104'
NEW='ptr-harness:efficient-runtime-v79-sdk104'
PACKAGES={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
sys.path[:0]=[str(SOURCE),str(SOURCE/'official-sdk')]
import contest_submission as app
import test_prediction_contract as contract


def save(name, value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


def mount(path,target,readonly=True):
    return ['--mount',f'type=bind,source={path},target={target}'+(',readonly' if readonly else '')]


def identity(image):
    item=json.loads(subprocess.check_output([DOCKER,'image','inspect',image],text=True))[0]
    assert item['Os']=='linux' and item['Architecture']=='amd64'
    return item['Id']


def model_benchmark(image,tag,full=False):
    command=[DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--cpus','1','--memory','4g','--tmpfs','/tmp']
    command+=mount(ROOT/'outputs/localgain-v31-20261124','/data/outputs/localgain-v31-20261124')
    for package in PACKAGES.values():
        command+=mount(ROOT/package/'public/validation.jsonl','/data/'+package+'/public/validation.jsonl')
    command+=mount(Path(__file__).parent,'/bench')+mount(OUT,'/out',False)
    command+=['--entrypoint','python',image,'/bench/benchmark.py','--root','/data','--source','/app','--output','/out','--tag',tag]
    if full:command+=['--full-stream']
    subprocess.run(command,check=True)


def stream(image,key,rows,ids,expected,checkpoint_directory=None):
    cp=checkpoint_directory or ROOT/'outputs/efficiency-v33-20261124'/('selected-'+key)
    task='classification' if key=='A' else 'regression'
    args=SimpleNamespace(docker=DOCKER,image=image)
    command=contract.command(args,mount(cp,'/model'),'/model/checkpoint.npz',key)
    command[command.index('--cpus')+1]='1'
    model=app.backend(key).load(cp/'checkpoint.npz')
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    times=[];delta=0.;actuals=[];wall=time.perf_counter()
    try:
        with selectors.DefaultSelector() as ready:
            ready.register(process.stdout,selectors.EVENT_READ)
            for index,i in enumerate(ids):
                start=time.perf_counter()
                process.stdin.write(json.dumps(dict(task=task,inputs=rows[i]['inputs']))+'\n');process.stdin.flush()
                assert ready.select(60),'No result before next request'
                line=process.stdout.readline()
                assert line,process.stderr.read()
                response=json.loads(line);assert set(response)=={'outputs'}
                if key=='A':
                    outputs=response['outputs'];assert [v['label'] for v in outputs]==model.meta['classes']
                    actual=np.array([v['score'] for v in outputs]);assert np.sum(actual==actual.max())==1
                else:
                    assert set(response['outputs'])=={'value'}
                    actual=np.array(response['outputs']['value'])
                times.append(time.perf_counter()-start)
                assert np.isfinite(actual).all() and (actual>=0).all()
                np.testing.assert_allclose(actual,expected[i],rtol=1e-10,atol=1e-10)
                delta=max(delta,float(np.max(abs(actual-expected[i]))));actuals.append(actual)
                if (index+1)%5000==0:print('STREAM',image,key,index+1,flush=True)
        process.stdin.close();assert process.wait(timeout=30)==0,process.stderr.read();assert not process.stdout.read()
    finally:
        if process.poll() is None:process.kill();process.wait()
        for handle in (process.stdin,process.stdout,process.stderr):handle.close()
    warm=np.asarray(times[1:])
    return dict(rows=len(ids),passed=True,wall_seconds=time.perf_counter()-wall,request_response_seconds=sum(times),
                first_response_seconds=times[0],warm_seconds_per_row=float(warm.mean()),warm_p95_seconds=float(np.quantile(warm,.95)),
                max_delta_from_old_batch=delta,flushed_before_next_request=True)

