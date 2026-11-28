from pathlib import Path
import os,subprocess,sys
root=Path('/workspace');folder=root/'training/a_prototypes_v56_20261128'
for label,source,suffix in [('baseline','contest-abc-conditional-recovery-v55','-linux'),('candidate','contest-abc-a-residual-v56','-bounded-linux')]:
 env=dict(os.environ,A_RESEARCH_SOURCE=str(root/'artifacts'/source),A_OUTPUT_SUFFIX=suffix)
 subprocess.run([sys.executable,str(folder/'sdk_late.py'),label],env=env,check=True)
 print('COMPLETE',label,flush=True)
