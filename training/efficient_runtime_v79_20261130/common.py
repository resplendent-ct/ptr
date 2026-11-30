import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,shutil,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/efficient_runtime_v79_20261130';version=sys.argv.pop(1);SOURCE=Path('/tmp/upload-source')
if not SOURCE.exists():
 shutil.copytree(ROOT/'artifacts'/('contest-abc-'+version),SOURCE,ignore=shutil.ignore_patterns('__pycache__','_c_fast_native.so'))
assert '_c_fast_native.so' in (ROOT/'artifacts'/('contest-abc-'+version)/'.dockerignore').read_text().splitlines()
# The archive's macOS development library is excluded by its Docker build;
# use the pinned base image's Linux library, as the supplied Dockerfile does.
if not (SOURCE/'_c_fast_native.so').exists():(SOURCE/'_c_fast_native.so').symlink_to('/app/_c_fast_native.so')
sys.path[:0]=[str(SOURCE),str(SOURCE/'official-sdk')]
import contest_submission as app

def save(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
