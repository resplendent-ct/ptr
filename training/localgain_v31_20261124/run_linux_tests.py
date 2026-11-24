import subprocess,json
from pathlib import Path
root=Path(__file__).resolve().parents[2];source=root/'artifacts/contest-abc-localgain-v31'
cmd=['docker','run','--rm','--platform','linux/amd64','--network','none','--read-only','--cpus','1','--memory','4g','--tmpfs','/tmp']
for name in ('artifacts/contest-abc-localgain-v31','cpu-a-guide-20261110-v1','cpu-b-rul-20261110-v1','cpu-c-guide-20261110-v1','output/continuation_ab_v11_20261120/final-rounds'):
 path=root/name;cmd+=['-v',f'{path}:{path}:ro']
cmd+=['-e','PYTHONPATH=/app:/app/official-sdk','--entrypoint','python','ptr-harness:localgain-v31-sdk104','-m','unittest','discover','-s',str(source),'-p','test_*.py']
subprocess.run(cmd,check=True)
