from common import *
import subprocess,tempfile,selectors,time
reports={}
for key in ('C',):
 if key=='A':cp=ROOT/'cpu-a-guide-20261110-v1/checkpoint.npz';folder=ROOT/'cpu-a-guide-20261110-v1/public'
 else:
  run=OUT/f'sdk-{version}-{key}-main';report=json.loads((run/'report.json').read_text());assert len(report['rounds'])==10;cp=ROOT/report['rounds'][-1]['checkpoint'];folder=run/'clean'
 model=app.backend(key).load(cp);lines=(folder/'validation.jsonl').read_text().splitlines();samples=[json.loads(lines[i]) for i in np.linspace(0,len(lines)-1,24,dtype=int)];data=app.rows_data(samples,model);expected=model.predict(data['x'])
 with tempfile.TemporaryDirectory() as td:
  target=Path(td)/'candidate';descriptor=app.package_candidate(key,cp,target)
  env=dict(os.environ,CONTEST_ARTIFACT_PATH=str(target/'checkpoint.npz'),CONTEST_DATASET_KEY=key,CONTEST_TASK='classification' if key=='A' else 'regression',PYTHONPATH=str(target),CONTEST_SUBMISSION='contest_submission')
  env['CONTEST_PREDICTION_CONTEXT']=json.dumps(dict(protocol='contest.predict-context.v1',dataset_key=key,task=env['CONTEST_TASK'],artifact=descriptor,artifact_id='local-upload-check'))
  command=[s.replace('/app/',str(target)+'/') for s in descriptor['predict_argv']]
  proc=subprocess.Popen(command,cwd=target,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);start=time.monotonic();count=0
  try:
   with selectors.DefaultSelector() as ready:
    ready.register(proc.stdout,selectors.EVENT_READ)
    for i in list(range(len(samples)))+list(reversed(range(len(samples)))):
     proc.stdin.write(json.dumps(dict(task=env['CONTEST_TASK'],inputs=samples[i]['inputs']))+'\n');proc.stdin.flush();assert ready.select(30),'No flushed response';line=proc.stdout.readline();assert line,proc.stderr.read();result=json.loads(line);assert set(result)=={'outputs'}
     value=np.array([x['score'] for x in result['outputs']]) if key=='A' else result['outputs']['value']
     np.testing.assert_allclose(value,expected[i],rtol=1e-10,atol=1e-8);count+=1
   proc.stdin.close();assert proc.wait(timeout=30)==0,proc.stderr.read();assert not proc.stdout.read()
  finally:
   if proc.poll() is None:proc.kill();proc.wait()
  reports[key]=dict(passed=True,requests=count,flushed_each_request=True,reverse_order_parity=True,wall_seconds=time.monotonic()-start)
  print(version,key,reports[key],flush=True)
save(version+'-serve.json',reports)
