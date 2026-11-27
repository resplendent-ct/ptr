import os,sys,json,time,subprocess,selectors
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'output/c_speed_v49_20261127'
reports={'recovery-qwen-v38':R/'output/robust_native_v47_20261127/sdk-recovery-qwen-v38-C-v49-paired5/report.json','c-speed-v49':R/'output/c_speed_v49_20261127/repacked/report.json'}
reports={k:json.loads(p.read_text()) for k,p in reports.items()}
row=json.loads((R/'cpu-c-guide-20261110-v1/public/validation.jsonl').open().readline());results=[]
for repeat in range(8):
 for index in (0,9):
  for version in (list(reports) if repeat%2==0 else list(reversed(reports))):
   source=R/'artifacts'/('contest-abc-'+version);cp=R/reports[version]['rounds'][index]['checkpoint'];argv=[sys.executable,'-S',str(source/'c_serve.py'),'predict'] if version=='c-speed-v49' else [sys.executable,str(source/'harness.py'),'predict']
   env=dict(os.environ,PYTHONPATH=str(source)+':'+str(source/'official-sdk'),CONTEST_SUBMISSION='contest_submission',CONTEST_DATASET_KEY='C',CONTEST_TASK='regression',CONTEST_ARTIFACT_PATH=str(cp),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',BASELINE_CPU_THREADS='1')
   env['CONTEST_PREDICTION_CONTEXT']=json.dumps(dict(protocol='contest.predict-context.v1',dataset_key='C',task='regression',artifact=dict(checkpoint_paths=[cp.name],code_paths=[],predict_argv=argv),artifact_id='cold-paired'))
   tick=time.perf_counter();p=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,cwd=source);p.stdin.write(json.dumps(dict(task='regression',inputs=row['inputs']))+'\n');p.stdin.flush();response=json.loads(p.stdout.readline());elapsed=time.perf_counter()-tick;p.stdin.close();assert p.wait(timeout=20)==0,p.stderr.read();results.append(dict(repeat=repeat,round=index+1,version=version,seconds=elapsed,value=response['outputs']['value']))
summary={version:{str(index):dict(mean=float(np.mean([r['seconds'] for r in results if r['version']==version and r['round']==index])),median=float(np.median([r['seconds'] for r in results if r['version']==version and r['round']==index]))) for index in (1,10)} for version in reports}
(O/'cold-paired-entry.json').write_text(json.dumps(dict(results=results,summary=summary),indent=2));print(json.dumps(summary,indent=2))
