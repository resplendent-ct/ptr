"""Sequential local qualification; never contacts a model or competition API."""
import json, os, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/c_speed_v49_20261127'
HERE=Path(__file__).resolve().parent
PY=str(ROOT/'.venv/bin/python')
DOCKER='/Applications/Docker.app/Contents/Resources/bin/docker'
IMAGE='ptr-harness:c-speed-v49-sdk104'
env=dict(os.environ,LOCAL_STRESS_SEEDS='233093,239099')

def run(label,command,**kwargs):
    (OUT/'pipeline-status.json').write_text(json.dumps(dict(stage=label,status='running'),indent=2))
    print('START',label,flush=True)
    with (OUT/(label+'.log')).open('w') as f:
        p=subprocess.run(command,cwd=kwargs.pop('cwd',ROOT),env=env,stdout=f,stderr=subprocess.STDOUT,**kwargs)
    if p.returncode:
        (OUT/'pipeline-status.json').write_text(json.dumps(dict(stage=label,status='failed',returncode=p.returncode),indent=2))
        raise RuntimeError(label+' failed; inspect its log')
    print('DONE',label,flush=True)

while 'SDK COMPLETE' not in (OUT/'sdk-v38-paired5.log').read_text():
    assert 'Traceback' not in (OUT/'sdk-v38-paired5.log').read_text()
    time.sleep(2)
run('sdk-final',[PY,str(ROOT/'training/robust_native_v47_20261127/sdk_replay.py'),'c-speed-v49','C','-final'])
run('final-audit',[PY,str(HERE/'audit.py'),'sdk-c-speed-v49-C-final','sdk-recovery-qwen-v38-C-v49-paired5'])
for tag,versions in [('pair1',['recovery-qwen-v38','c-speed-v49']),('pair2',['c-speed-v49','recovery-qwen-v38'])]:
    for version in versions:
        report='sdk-recovery-qwen-v38-C-v49-paired5' if version=='recovery-qwen-v38' else 'sdk-c-speed-v49-C-final'
        run('predict-'+version+'-'+tag,[PY,str(HERE/'predict_speed.py'),version,'output/robust_native_v47_20261127/'+report+'/report.json',tag])
run('image-build-final',[DOCKER,'build','--network','none','--load','--platform','linux/amd64','-t',IMAGE,'.'],cwd=ROOT/'artifacts/contest-abc-c-speed-v49')
base=[DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--cpus','2','--memory','4g','--tmpfs','/tmp','--mount',f'type=bind,source={ROOT},target=/workspace,readonly','-e','LOCAL_STRESS_SEEDS=233093,239099']
run('linux-tests',base+['--entrypoint','python',IMAGE,'/workspace/training/c_speed_v49_20261127/linux_tests.py'])
run('linux-sdk',base+['--mount',f'type=bind,source={ROOT}/output,target=/workspace/output','--entrypoint','python',IMAGE,'/workspace/training/c_speed_v49_20261127/linux_replay.py','c-speed-v49','C','-linux'])
run('image-verification',[PY,str(HERE/'verify_image.py')])
run('fresh-validation',[PY,str(HERE/'fresh_check.py'),'output/robust_native_v47_20261127/sdk-c-speed-v49-C-runtime5/1/candidate/checkpoint.npz'])
(OUT/'pipeline-status.json').write_text(json.dumps(dict(stage='checks_finished',status='review_required'),indent=2))
print('ALL CHECKS FINISHED; REVIEW REQUIRED',flush=True)
