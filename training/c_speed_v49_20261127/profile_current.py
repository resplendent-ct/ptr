import os,sys,json,subprocess,pstats,io
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/c_speed_v49_20261127'
row=json.loads((R/'cpu-c-guide-20261110-v1/public/validation.jsonl').open().readline())
for version,tag in [('recovery-qwen-v38','v49-paired5'),('c-speed-v49','final11')]:
 s=R/'artifacts'/('contest-abc-'+version);report=json.loads((R/f'output/robust_native_v47_20261127/sdk-{version}-C-{tag}/report.json').read_text());cp=R/report['rounds'][0]['checkpoint']
 env=dict(os.environ,PYTHONPATH=str(s)+':'+str(s/'official-sdk'),CONTEST_SUBMISSION='contest_submission',CONTEST_DATASET_KEY='C',CONTEST_TASK='regression',CONTEST_ARTIFACT_PATH=str(cp),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',BASELINE_CPU_THREADS='1')
 env['CONTEST_PREDICTION_CONTEXT']=json.dumps(dict(protocol='contest.predict-context.v1',dataset_key='C',task='regression',artifact=dict(checkpoint_paths=[cp.name],code_paths=[],predict_argv=[sys.executable,str(s/'harness.py'),'predict']),artifact_id='profile'))
 p=O/('serve-'+version+'.prof');subprocess.run([sys.executable,'-m','cProfile','-o',str(p),str(s/('c_serve.py' if version=='c-speed-v49' else 'harness.py')),'predict'],input=json.dumps(dict(task='regression',inputs=row['inputs']))+'\n',text=True,cwd=s,env=env,check=True,capture_output=True)
 text=io.StringIO();pstats.Stats(str(p),stream=text).sort_stats('cumtime').print_stats(50);(O/('serve-'+version+'.txt')).write_text(text.getvalue())
