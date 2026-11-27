"""Final matched native benchmark, after all container workloads finish."""
import os,json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/c_speed_v49_20261127';P=str(R/'.venv/bin/python');H=Path(__file__).resolve().parent
while not (O/'pipeline-portable.log').exists() or 'DONE linux-739' not in (O/'pipeline-portable.log').read_text():
 if (O/'pipeline-portable.log').exists() and 'Traceback' in (O/'pipeline-portable.log').read_text():raise RuntimeError('Portable checks failed')
 time.sleep(2)
env=dict(os.environ,LOCAL_STRESS_SEEDS='233093,239099')
def run(label,argv,cwd=R):
 print('START',label,flush=True)
 with (O/(label+'.log')).open('w') as f:subprocess.run(argv,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',label,flush=True)
run('final-native-tests',[P,'-m','unittest','discover','-p','test_*.py'],R/'artifacts/contest-abc-c-speed-v49')
run('sdk-final12',[P,str(R/'training/robust_native_v47_20261127/sdk_replay.py'),'c-speed-v49','C','-final12'])
run('final12-audit',[P,str(H/'audit.py'),'sdk-c-speed-v49-C-final12','sdk-recovery-qwen-v38-C-v49-paired11'])
for tag,versions in [('finalpair1',['recovery-qwen-v38','c-speed-v49']),('finalpair2',['c-speed-v49','recovery-qwen-v38'])]:
 for version in versions:
  report='sdk-recovery-qwen-v38-C-v49-paired11' if version=='recovery-qwen-v38' else 'sdk-c-speed-v49-C-final12'
  run('predict-'+version+'-'+tag,[P,str(H/'predict_speed.py'),version,'output/robust_native_v47_20261127/'+report+'/report.json',tag])
run('cold-final',[P,str(H/'cold_paired_entry.py')])
print('COMPLETE',flush=True)
