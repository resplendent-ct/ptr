"""Matched real SDK line-by-line prediction latency, no platform/model calls."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import sys,json,time,subprocess,selectors,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
version=sys.argv[1];SRC=ROOT/'artifacts'/('contest-abc-'+version)
OUT=ROOT/'output/c_speed_v49_20261127'
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
report_version=sys.argv[2] if len(sys.argv)>2 else version
report=json.loads((ROOT/sys.argv[2]).read_text())
rows=[json.loads(s) for s in (ROOT/'cpu-c-guide-20261110-v1/public/validation.jsonl').read_text().splitlines()]
ids=np.random.default_rng(470038).choice(len(rows),1025,replace=False)
selected=[rows[i] for i in ids]
results=[]
for round_index in (0,9):
    cp=ROOT/report['rounds'][round_index]['checkpoint'];model=app.backend('C').load(cp)
    expected=model.predict(app.rows_data(selected,model)['x'])
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(SRC),str(SRC/'official-sdk')]),CONTEST_SUBMISSION='contest_submission',CONTEST_DATASET_KEY='C',CONTEST_TASK='regression',CONTEST_ARTIFACT_PATH=str(cp))
    argv=[sys.executable,'-S',str(SRC/'c_serve.py'),'predict'] if version=='c-speed-v49' else [sys.executable,str(SRC/'harness.py'),'predict']
    descriptor=dict(checkpoint_paths=[cp.name],code_paths=[],predict_argv=argv)
    env['CONTEST_PREDICTION_CONTEXT']=json.dumps(dict(protocol='contest.predict-context.v1',dataset_key='C',task='regression',artifact=descriptor,artifact_id='speed-C'))
    start=time.perf_counter();proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1,env=env,cwd=SRC)
    times=[];values=[]
    try:
        with selectors.DefaultSelector() as ready:
            ready.register(proc.stdout,selectors.EVENT_READ)
            for i,row in enumerate(selected):
                tick=start if i==0 else time.perf_counter()
                proc.stdin.write(json.dumps(dict(task='regression',inputs=row['inputs']))+'\n');proc.stdin.flush()
                assert ready.select(60),'Prediction timeout'
                line=proc.stdout.readline();assert line,proc.stderr.read()
                values.append(json.loads(line)['outputs']['value']);times.append(time.perf_counter()-tick)
        proc.stdin.close();assert proc.wait(timeout=30)==0,proc.stderr.read()
        np.testing.assert_allclose(values,expected,rtol=1e-10,atol=1e-10)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    warm=np.array(times[1:])*1000
    result=dict(round=round_index+1,checkpoint=str(cp.relative_to(ROOT)),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),requests=len(times),cold_first_seconds=times[0],warm_mean_ms=float(warm.mean()),warm_median_ms=float(np.median(warm)),warm_p95_ms=float(np.quantile(warm,.95)),warm_total_seconds=float(warm.sum()/1000),max_prediction_delta=float(np.max(np.abs(np.array(values)-expected))))
    results.append(result);print(version,result,flush=True)
(OUT/f'predict-{version}-{sys.argv[3]}.json').write_text(json.dumps(dict(version=version,scope='Native same-host single-thread real SDK sequential JSONL; first response includes interpreter startup and checkpoint load.',sample_seed=470038,sample_ids=ids.tolist(),results=results),indent=2)+'\n')
