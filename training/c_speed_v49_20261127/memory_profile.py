import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
os.environ.update(SDK_ROUND_LIMIT='1',LOCAL_STRESS_SEEDS='233093,239099')
import sys,resource,functools,runpy
from pathlib import Path
R=Path(__file__).resolve().parents[2];version=sys.argv[1];S=R/'artifacts'/('contest-abc-'+version);sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app
from harness_c_v6 import model,worker
import source_robust_native,source_baseline_recovery,source_support_guard,validation_workspace
last=0
try:
 import psutil
 process=psutil.Process()
except ImportError:process=None

def snap(label):
 global last
 peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
 if peak-last>=5:
  current=process.memory_info().rss/1e6 if process else None
  print('MEMORY',label,'peak',round(peak,1),'rss',round(current,1) if current else None,flush=True);last=peak

def wrap(module,name):
 original=getattr(module,name)
 @functools.wraps(original)
 def run(*a,**kw):
  snap(name+' enter');result=original(*a,**kw);snap(name+' exit');return result
 setattr(module,name,run)
for module,names in [(app,['train','rows_data','_execute_base','measure','package_candidate']),(worker,['migrate','prepare_training']),(source_robust_native,['initialize','features','forecast']),(source_baseline_recovery,['initialize','features']),(source_support_guard,['initialize','reference']),(model.Model,['forward','predict','save'])]:
 for name in names:wrap(module,name)
if version=='c-speed-v49':
 import c_source_refinement
 for name in ('prepare','refine'):wrap(c_source_refinement,name)
sys.argv=['sdk_replay.py',version,'C','-memory-profile']
runpy.run_path(str(R/'training/robust_native_v47_20261127/sdk_replay.py'),run_name='__main__')
