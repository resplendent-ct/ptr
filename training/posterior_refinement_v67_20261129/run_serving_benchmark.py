import subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/posterior_refinement_v67_20261129';D='/Applications/Docker.app/Contents/Resources/bin/docker'
versions=('runtime-reuse-v66','posterior-v67');suffix=os.environ.get('BENCH_SUFFIX','')
for version in (versions[::-1] if os.environ.get('BENCH_REVERSE') else versions):
 command=[D,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--cpus','1','--memory','4g','--tmpfs','/tmp','--mount',f'type=bind,source={R},target=/workspace,readonly','--mount',f'type=bind,source={O},target=/workspace/output/posterior_refinement_v67_20261129','-e','BENCH_SUFFIX='+suffix,'--entrypoint','python',f'ptr-harness:{version}-sdk104','/workspace/training/posterior_refinement_v67_20261129/serving_benchmark.py',version]
 with (O/f'serving-{version}{suffix}.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('COMPLETE',version,flush=True)
