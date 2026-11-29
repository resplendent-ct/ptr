from pathlib import Path
import subprocess,concurrent.futures,os
R=Path(__file__).resolve().parents[2];O=R/'output/posterior_refinement_v67_20261129';D='/Applications/Docker.app/Contents/Resources/bin/docker'
def run(key,version):
    source='/app'; image='ptr-harness:'+version+'-sdk104'
    command=[D,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--cpus','1','--memory','4g','--tmpfs','/tmp',
       '--mount',f'type=bind,source={R},target=/workspace,readonly','--mount',f'type=bind,source={O},target=/workspace/output/posterior_refinement_v67_20261129',
       '-e','LOCAL_STRESS_SEEDS='+os.environ.get('LOCAL_STRESS_SEEDS','610101,610107'),'-e',f'SDK_SOURCE={source}',
       '--entrypoint','python',image,'/workspace/training/posterior_refinement_v67_20261129/stage_replay.py',version,key,os.environ.get('REPLAY_SUFFIX','-linux-confirmation')]
    with (O/f"linux-{version}-{key}{os.environ.get('REPLAY_SUFFIX','-linux-confirmation')}.log").open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('COMPLETE',version,key,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    futures=[pool.submit(run,k,v) for k in os.environ.get('REPLAY_KEYS','BC') for v in os.environ.get('REPLAY_VERSIONS','supported-adaptation-v62' if os.environ.get('FINAL_ONLY') else 'tail-guard-v60,supported-adaptation-v62').split(',')]
    for f in futures:f.result()
