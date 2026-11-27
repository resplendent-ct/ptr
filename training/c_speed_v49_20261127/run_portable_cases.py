"""Additional offline checks after the Linux replay completes."""
import os,subprocess,json,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/c_speed_v49_20261127';D='/Applications/Docker.app/Contents/Resources/bin/docker';I='ptr-harness:c-speed-v49-sdk104'
base=[D,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--cpus','2','--memory','4g','--tmpfs','/tmp:exec','--mount',f'type=bind,source={R},target=/workspace,readonly','--mount',f'type=bind,source={R}/output,target=/workspace/output','-e','PTR_C_SOURCE=/app','--entrypoint','python']
while not (O/'fresh-results.json').exists() or 'aggregate_noregression' not in (O/'fresh-results.json').read_text():
 p=O/'pipeline-status.json'
 if p.exists() and json.loads(p.read_text())['status']=='failed':raise RuntimeError('Preceding checks failed')
 time.sleep(2)
cp='/workspace/output/robust_native_v47_20261127/sdk-c-speed-v49-C-linux/1/candidate/checkpoint.npz'
for label,argv in [('linux-fresh',base[:-2]+['-e','FRESH_PORTABLE=1']+base[-2:]+[I,'/workspace/training/c_speed_v49_20261127/fresh_check.py',cp]),('linux-739',base+[I,'/workspace/training/c_speed_v49_20261127/evaluate_candidate.py',cp,'linux'])]:
 print('START',label,flush=True)
 with (O/(label+'.log')).open('w') as log:subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('DONE',label,flush=True)
